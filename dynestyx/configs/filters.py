"""Filter configurations shared by dispatchers and integration backends."""

import abc
import dataclasses
import math
from collections.abc import Callable
from functools import cache, partial
from typing import (
    Any,
    ClassVar,
    Literal,
    Protocol,
    get_args,
    get_origin,
    get_type_hints,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from cuthbert.inference import Filter as CuthbertFilter
from cuthbertlib.types import ScalarArrayLike
from jaxtyping import Array, ArrayLike, PRNGKeyArray

from dynestyx.inference.filter_types import (
    FilterInputs,
    FilterOutputs,
    PredictUpdateFilter,
    PredictUpdateSteps,
    PrepareCombineSteps,
)
from dynestyx.models import DynamicalModel
from dynestyx.utils.validation import _validate_nonnegative_float

ResamplingBaseMethod = Literal["systematic", "multinomial", "stratified"]
ResamplingDifferentiableMethod = Literal["stop_gradient", "straight_through", "soft"]
FilterEmissionOrder = Literal["zeroth", "first", "second"]
FilterStateOrder = Literal["zeroth", "first", "second"]

CuthbertOnlyFilterSource = Literal["cuthbert"]
CDDynamaxOnlyFilterSource = Literal["cd_dynamax"]
DynestyxOnlyFilterSource = Literal["dynestyx"]
FilterSource = (
    CuthbertOnlyFilterSource | CDDynamaxOnlyFilterSource | DynestyxOnlyFilterSource
)
CuthbertOrCDDynamaxFilterSource = CuthbertOnlyFilterSource | CDDynamaxOnlyFilterSource

TaperCovarianceFn = Callable[[Array], Array]


class ModifyCrossCovariance(Protocol):
    """Modify an empirical state-observation cross-covariance."""

    def __call__(
        self,
        cross_covariance: Array,
        model_inputs: Any,
    ) -> Array:
        """Return a cross-covariance with the same shape as the input."""
        ...


class ConstructCholInnovationCovariance(Protocol):
    """Construct a generalized factor of an EnKF innovation covariance."""

    def __call__(
        self,
        normalized_observation_deviations: Array,
        chol_observation_covariance: Array,
        model_inputs: Any,
    ) -> Array:
        """Return an observation-by-observation innovation factor."""
        ...


class ModifyPredictedObservationCovariance(Protocol):
    """Modify an empirical covariance used for predictive scoring."""

    def __call__(
        self,
        predicted_observation_covariance: Array,
        model_inputs: Any,
    ) -> Array:
        """Return a predictive covariance with the same shape as the input."""
        ...


@dataclasses.dataclass(frozen=True)
class EnKFLocalizationConfig:
    r"""Distance-based covariance localization for a discrete-time EnKF.

    The state-observation taper modifies the empirical cross-covariance used
    in every EnKF update. Supplying ``observation_distances`` additionally
    localizes the empirical observation covariance in the innovation matrix
    and in Dynestyx predictive-observation scores.

    Built-in ``"gaspari_cohn"`` and ``"gaussian"`` tapers require a positive
    scalar ``taper_scale``. A custom callable receives a distance matrix and
    must close over any hyperparameters itself, so ``taper_scale`` must then be
    ``None``. Custom callables may close over JAX tracers and remain
    differentiable.

    Attributes:
        state_observation_distances: Matrix with shape
            ``(state_dim, observation_dim)``.
        taper_scale: Full support radius for Gaspari-Cohn or length scale for
            the Gaussian taper. Must be ``None`` for a custom taper callable.
        taper: Built-in taper name or a callable mapping distances to taper
            values with the same shape.
        observation_distances: Optional symmetric observation-by-observation
            distance matrix with a zero diagonal. When omitted, only the
            state-observation cross-covariance is localized.
    """

    state_observation_distances: ArrayLike
    taper_scale: ScalarArrayLike | None = None
    taper: Literal["gaspari_cohn", "gaussian"] | TaperCovarianceFn = "gaspari_cohn"
    observation_distances: ArrayLike | None = None

    def __post_init__(self):
        self._validate()

    def _validate(self):
        """Check configuration at construction and again before resolution."""
        if callable(self.taper):
            if self.taper_scale is not None:
                raise ValueError(
                    "EnKFLocalizationConfig with a custom taper callable requires "
                    "taper_scale=None; close over custom hyperparameters in the callable."
                )
            return

        if not isinstance(self.taper, str) or self.taper not in {
            "gaspari_cohn",
            "gaussian",
        }:
            raise ValueError(
                "Unsupported EnKF localization taper "
                f"{self.taper!r}; expected 'gaspari_cohn', 'gaussian', or a callable."
            )
        if self.taper_scale is None:
            raise ValueError(
                f"EnKFLocalizationConfig(taper={self.taper!r}) requires a positive "
                "scalar taper_scale."
            )
        if jnp.asarray(self.taper_scale).shape != ():
            raise ValueError("EnKF localization taper_scale must be a scalar.")


@dataclasses.dataclass(frozen=True)
class EnKFLocalizationFunctions:
    """Advanced callback-based localization for a discrete-time EnKF.

    The first two callbacks follow Cuthbert's high-level EnKF callback
    signatures. The predictive covariance callback receives the raw empirical
    observation covariance and the same per-time model inputs. An innovation
    constructor and predictive covariance modifier must be supplied together
    so filtering likelihoods and Dynestyx predictive scores use consistent
    covariance localization.
    """

    modify_cross_covariance: ModifyCrossCovariance | None = None
    construct_chol_innovation_covariance: ConstructCholInnovationCovariance | None = (
        None
    )
    modify_predicted_observation_covariance: (
        ModifyPredictedObservationCovariance | None
    ) = None

    def __post_init__(self):
        self._validate()

    def _validate(self):
        """Check configuration at construction and again before resolution."""
        callbacks = (
            self.modify_cross_covariance,
            self.construct_chol_innovation_covariance,
            self.modify_predicted_observation_covariance,
        )
        if all(callback is None for callback in callbacks):
            raise ValueError(
                "EnKFLocalizationFunctions requires at least one localization callback."
            )
        for callback in callbacks:
            if callback is not None and not callable(callback):
                raise TypeError("EnKF localization callbacks must be callable or None.")
        if (self.construct_chol_innovation_covariance is None) != (
            self.modify_predicted_observation_covariance is None
        ):
            raise ValueError(
                "construct_chol_innovation_covariance and "
                "modify_predicted_observation_covariance must be supplied together."
            )


@cache
def _filter_sources(config_type: type) -> tuple[FilterSource | None, ...]:
    """Resolve the concrete config's Literal or union of Literal backend names."""
    annotation = get_type_hints(config_type)["filter_source"]
    if get_origin(annotation) is Literal:
        return get_args(annotation)
    return tuple(
        source
        for member in get_args(annotation)
        for source in ((None,) if member is type(None) else get_args(member))
    )


@dataclasses.dataclass(frozen=True)
class BaseFilterConfig(abc.ABC):
    r"""Shared configuration options for dataclass-based filter configs.

    You do not instantiate this class directly; use one of the concrete
    subclasses (e.g. `KFConfig`, `PFConfig`).

    Config fields are immutable after construction. Use `dataclasses.replace`
    to create an updated config; nested objects such as dictionaries are not
    recursively frozen.

    The `record_*` fields let you save intermediate filtering outputs into the
    NumPyro trace as `numpyro.deterministic` sites, making them accessible
    after inference (e.g. for plotting filtered trajectories).  For available fields,
    `None` applies the per-field size limit.

    Attributes:
        record_filtered_states_mean (bool | None): Save the posterior mean
            \(\mathbb{E}[x_t \mid y_{1:t}]\) at each time step.
        record_filtered_states_cov (bool | None): Save the full posterior
            covariance at each step. Can be large — prefer
            `record_filtered_states_cov_diag` for high-dimensional states.
        record_filtered_states_cov_diag (bool | None): Save only the marginal
            variances (diagonal of the covariance) at each step.
        record_filtered_states_chol_cov (bool | None): Save the Cholesky
            factor of the posterior covariance (Gaussian filters only).
        record_filtered_particles (bool | None): Save the full particle array
            at each step (particle-based filters only).
        record_filtered_log_weights (bool | None): Save the log importance
            weights at each step (particle-based filters only).
        include_predicted_observations (bool): Collect supported one-step-ahead
            predictive-observation outputs in ``ConditionedResult``. This is
            independent of whether those outputs are recorded to a NumPyro
            trace. Defaults to `True`.
        record_predicted_observations_mean (bool | None): Save the one-step-ahead
            predicted observation mean at each observation time, before
            conditioning on that observation. Defaults to the size limit.
        record_predicted_observations_cov (bool | None): Save the backend predicted
            observation covariance before observation noise is added. Defaults
            to the size limit.
        record_predicted_observations_ensemble (bool | None): Save the backend
            predicted observation ensemble before observation noise is added
            (ensemble filters only). Defaults to the size limit.
        record_marginal_loglik (bool): Return the marginal log likelihood as a
            deterministic site. The likelihood factor is always included.
        record_max_elems (int): Maximum elements per automatically recorded field
            per draw (default 100,000). For parameter-only MCMC, set this to 0.
            Returning filter outputs can rerun the filter for each retained draw.
            Explicit recording flags override the size limit. To recover outputs
            later, enable the desired fields and run NumPyro `Predictive` on
            all or a subset of the posterior parameter draws.
        cov_rescaling (float | None): Multiply all predicted covariances by
            this factor before the update. Values slightly above `1.0`
            implement covariance inflation, which can improve robustness when
            the model is misspecified. `None` disables rescaling.
        crn_seed (PRNGKeyArray | None): Fix the PRNG key for stochastic filters
            (EnKF, PF). Useful when differentiating through the filter:
            a fixed key makes the randomness a deterministic function of model
            parameters. `None` draws a fresh key each call.
        warn (bool): Whether or not to suppress warnings from filtering backends.
            Defaults to `True`.
        filter_source (FilterSource | None): Internal backend library. Set by
            each subclass; rarely needs to be changed manually.
        extra_filter_kwargs (dict): Extra keyword arguments passed directly to
            the backend. Useful for advanced backend-specific options.
    """

    extra_filter_kwargs: dict = dataclasses.field(default_factory=dict)
    warn: bool = True
    record_filtered_states_mean: bool | None = None
    record_filtered_states_cov: bool | None = None
    record_filtered_states_cov_diag: bool | None = None
    record_filtered_particles: bool | None = None
    record_filtered_log_weights: bool | None = None
    record_filtered_states_chol_cov: bool | None = None
    include_predicted_observations: bool = True
    record_predicted_observations_mean: bool | None = None
    record_predicted_observations_cov: bool | None = None
    record_predicted_observations_ensemble: bool | None = None
    record_marginal_loglik: bool = dataclasses.field(default=False, kw_only=True)
    record_max_elems: int = 100_000
    filter_source: FilterSource | None = None
    requires_key: ClassVar[bool] = False
    cov_rescaling: float | None = None
    crn_seed: PRNGKeyArray | None = None

    def __post_init__(self):
        sources = _filter_sources(type(self))
        if self.filter_source not in sources:
            raise ValueError(
                f"{type(self).__name__} does not support filter_source={self.filter_source!r}. "
                f"Expected one of {sources}."
            )

    def gather_outputs(self, *step: Any, **kwargs: Any) -> FilterOutputs:
        """Gather a native filter state and its cumulative log likelihood."""
        filtered = step[-1]
        loglik = (
            filtered.marginal_loglik
            if len(step) == 2
            else filtered.log_normalizing_constant
        )
        return FilterOutputs(loglik, states=filtered)

    def build_filter(
        self, model: DynamicalModel
    ) -> PredictUpdateSteps | PrepareCombineSteps:
        """Bind a filtering algorithm to one model before scanning observations."""
        raise ValueError(f"Invalid filter config: {type(self).__name__}")


def _require_steps(config: object, base: type, names: tuple[str, ...]) -> None:
    missing = [
        name for name in names if getattr(type(config), name) is getattr(base, name)
    ]
    if missing:
        raise TypeError(
            f"{type(config).__name__} must implement {', '.join(missing)} or override build_filter(model)."
        )


class _CustomFilterConfig(eqx.Module):
    """Common options for custom filter modules."""

    extra_filter_kwargs: dict = eqx.field(default_factory=dict, kw_only=True)
    warn: bool = eqx.field(default=True, kw_only=True, static=True)
    record_filtered_states_mean: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_filtered_states_cov: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_filtered_states_cov_diag: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_filtered_particles: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_filtered_log_weights: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_filtered_states_chol_cov: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    include_predicted_observations: bool = eqx.field(
        default=True, kw_only=True, static=True
    )
    record_predicted_observations_mean: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_predicted_observations_cov: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_predicted_observations_ensemble: bool | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    record_marginal_loglik: bool = eqx.field(default=False, kw_only=True, static=True)
    record_max_elems: int = eqx.field(default=100_000, kw_only=True, static=True)
    filter_source: FilterSource | None = eqx.field(
        default=None, kw_only=True, static=True
    )
    requires_key: ClassVar[bool] = False
    cov_rescaling: float | None = eqx.field(default=None, kw_only=True)
    crn_seed: PRNGKeyArray | None = eqx.field(default=None, kw_only=True)


class PredictUpdateFilterConfig[Prior, Filtered](_CustomFilterConfig):
    r"""Build a filter with separate prediction and update steps.

    Start with a belief $q_{k-1}$ about the previous state. `predict` uses the
    transition model to forecast $q_k^-$, the belief about $x_k$ before seeing
    $y_k$. Then `update` uses $y_k$ to give the filtered belief $q_k$.

    $$
    q_k^-(x)=\int p(x\mid z,u_{k-1})q_{k-1}(z)\,dz,\qquad
    q_k(x)=\frac{p(y_k\mid x,u_k)q_k^-(x)}{Z_k},
    $$

    where $Z_k=\int p(y_k\mid x,u_k)q_k^-(x)\,dx$ is the likelihood of the new
    observation given the earlier ones. At the first observation, Dynestyx
    passes the prior from `initialize` straight to `update`. The callbacks can
    represent beliefs however is convenient for the filter. Use
    `gather_outputs(prior, filtered)` to return the accumulated log likelihood
    and the quantities you want to keep in `FilterOutputs`.

    Examples:
        In a Kalman filter, the belief is a Gaussian, so the callbacks carry a
        mean and covariance along with the accumulated log likelihood. This
        example uses $x_k=A x_{k-1}+w_k$ and $y_k=H x_k+v_k$, with noise
        covariances $Q$ and $R$.

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from numpyro.distributions import MultivariateNormal
        >>> import dynestyx as dsx
        >>> from dynestyx.configs import KFConfig, PredictUpdateFilterConfig
        >>> from dynestyx.inference.filter_types import FilterOutputs
        >>> class KalmanFilter(PredictUpdateFilterConfig):
        ...     def initialize(self, model, inputs, *, key):
        ...         initial = model.initial_condition
        ...         return initial.mean, initial.covariance_matrix, jnp.zeros(())
        ...
        ...     def predict(self, model, filtered, inputs, *, key):
        ...         mean, cov, loglik = filtered
        ...         A, _, _, Q = model.state_evolution.params_at(
        ...             inputs.time_prev, inputs.time
        ...         )
        ...         return A @ mean, A @ cov @ A.T + Q, loglik
        ...
        ...     def update(self, model, prior, inputs, *, key):
        ...         mean, cov, loglik = prior
        ...         obs = model.observation_model.params_at(inputs.time)
        ...         H, R = obs.H, obs.R
        ...         obs_mean = H @ mean
        ...         innovation_cov = H @ cov @ H.T + R
        ...         gain = jnp.linalg.solve(innovation_cov, H @ cov).T
        ...         mean = mean + gain @ (inputs.y - obs_mean)
        ...         loglik += MultivariateNormal(obs_mean, innovation_cov).log_prob(inputs.y)
        ...         return mean, cov - gain @ H @ cov, loglik
        ...
        ...     def gather_outputs(self, prior, filtered):
        ...         mean, cov, loglik = filtered
        ...         return FilterOutputs(loglik, mean, cov)
        >>> model = dsx.LTI_discrete(
        ...     A=jnp.array([[1.0, 0.5], [0.0, 0.9]]),
        ...     Q=0.1 * jnp.eye(2),
        ...     H=jnp.array([[1.0, 0.0]]),
        ...     R=jnp.array([[0.3]]),
        ... )
        >>> data = dict(
        ...     obs_times=jnp.arange(3.0),
        ...     obs_values=jnp.array([[0.1], [0.8], [-0.3]]),
        ... )
        >>> with dsx.Filter(KalmanFilter()):
        ...     result = dsx.condition("obs", model, **data)
        >>> with dsx.Filter(KFConfig(filter_source="cuthbert", associative=False)):
        ...     reference = dsx.condition("obs", model, **data)
        >>> np.testing.assert_allclose(
        ...     result.log_normalizing_constant, reference.log_normalizing_constant, atol=1e-6
        ... )
        >>> for actual, expected in zip(result.dists, reference.dists, strict=True):
        ...     np.testing.assert_allclose(actual.mean, expected.mean, atol=1e-6)
        ...     np.testing.assert_allclose(
        ...         actual.covariance_matrix, expected.covariance_matrix, atol=1e-6
        ...     )
    """

    def initialize(
        self,
        model: DynamicalModel,
        inputs: FilterInputs,
        /,
        *,
        key: PRNGKeyArray | None,
    ) -> Prior:
        """Return the prior at the first observation time."""
        raise NotImplementedError

    def predict(
        self,
        model: DynamicalModel,
        filtered: Filtered,
        inputs: FilterInputs,
        /,
        *,
        key: PRNGKeyArray | None,
    ) -> Prior:
        """Propagate the last filtered belief to the current observation time."""
        raise NotImplementedError

    def update(
        self,
        model: DynamicalModel,
        prior: Prior,
        inputs: FilterInputs,
        /,
        *,
        key: PRNGKeyArray | None,
    ) -> Filtered:
        """Condition the prior on the current observation."""
        raise NotImplementedError

    def build_filter(
        self, model: DynamicalModel
    ) -> PredictUpdateSteps[Prior, Filtered]:
        _require_steps(
            self, PredictUpdateFilterConfig, ("initialize", "predict", "update")
        )
        return PredictUpdateFilter(
            partial(self.initialize, model),
            partial(self.predict, model),
            partial(self.update, model),
        )

    @abc.abstractmethod
    def gather_outputs(self, prior: Prior, filtered: Filtered, /) -> FilterOutputs:
        """Select the evidence, belief, and diagnostics to retain for this observation."""
        ...


class PrepareCombineFilterConfig[Prepared, Filtered](_CustomFilterConfig):
    r"""Build a filter with cuthbert's prepare/combine protocol.

    We recommend looking into cuthbert documentation and code for more
    details on the prepare/combine protocol. But in brief, you can
    think of `filter_prepare` as packing up everything you know about an
    observation before you have the previous belief. It might pack up $y_k$
    and the coefficients of the transition and observation models. If $e_k$
    is that packet and $s_k$ is the state before seeing $y_k$, then
    `filter_combine` computes $s_{k+1}=s_k\otimes e_k$, where $\otimes$ denotes
    the operation that incorporates a prepared observation into the filter state.
    The new state carries the filtered belief and the log likelihood accumulated
    so far.
    `init_prepare` supplies $s_0$, and `gather_outputs(filtered)` returns the
    parts of each filtered state you want to keep.

    A parallel filter uses the same combine operation on neighboring blocks
    of observations. Grouping those blocks differently must give the same result,
    $(a\otimes b)\otimes c=a\otimes(b\otimes c)$. If your combine operation has
    this property, set `associative = True` on the subclass and construct
    it with `parallel=True`. You can also override `build_filter(model)` to
    use an existing cuthbert filter.

    Examples:
        Here's a sequential Kalman filter for a scalar state. Preparation packs
        up the coefficients and the observation. Combining them with the
        previous state gives the next Gaussian belief.

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from numpyro.distributions import Normal
        >>> import dynestyx as dsx
        >>> from dynestyx.configs import KFConfig, PrepareCombineFilterConfig
        >>> from dynestyx.inference.filter_types import FilterOutputs
        >>> class ScalarKalmanFilter(PrepareCombineFilterConfig):
        ...     def init_prepare(self, model, *, key):
        ...         initial = model.initial_condition
        ...         return initial.mean[0], initial.covariance_matrix[0, 0], jnp.zeros(())
        ...
        ...     def filter_prepare(self, model, inputs, *, key):
        ...         A, _, _, Q = model.state_evolution.params_at(
        ...             inputs.time_prev, inputs.time
        ...         )
        ...         obs = model.observation_model.params_at(inputs.time)
        ...         # The first observation conditions the initial prior directly.
        ...         a = jnp.where(inputs.is_first_step, 1.0, A[0, 0])
        ...         q = jnp.where(inputs.is_first_step, 0.0, Q[0, 0])
        ...         return a, q, obs.H[0, 0], obs.R[0, 0], inputs.y[0]
        ...
        ...     def filter_combine(self, model, previous, prepared):
        ...         mean, var, loglik = previous
        ...         a, q, h, r, y = prepared
        ...         mean, var = a * mean, a**2 * var + q
        ...         obs_mean = h * mean
        ...         innovation_var = h**2 * var + r
        ...         gain = var * h / innovation_var
        ...         loglik += Normal(obs_mean, jnp.sqrt(innovation_var)).log_prob(y)
        ...         return mean + gain * (y - obs_mean), (1 - gain * h) * var, loglik
        ...
        ...     def gather_outputs(self, filtered):
        ...         mean, var, loglik = filtered
        ...         return FilterOutputs(loglik, mean[None], var[None, None])
        >>> model = dsx.LTI_discrete(
        ...     A=jnp.array([[0.8]]),
        ...     Q=jnp.array([[0.1]]),
        ...     H=jnp.array([[1.2]]),
        ...     R=jnp.array([[0.3]]),
        ... )
        >>> data = dict(
        ...     obs_times=jnp.arange(3.0),
        ...     obs_values=jnp.array([[0.1], [0.8], [-0.3]]),
        ... )
        >>> with dsx.Filter(ScalarKalmanFilter()):
        ...     result = dsx.condition("obs", model, **data)
        >>> with dsx.Filter(KFConfig(filter_source="cuthbert", associative=False)):
        ...     reference = dsx.condition("obs", model, **data)
        >>> np.testing.assert_allclose(
        ...     result.log_normalizing_constant, reference.log_normalizing_constant, atol=1e-6
        ... )
        >>> for actual, expected in zip(result.dists, reference.dists, strict=True):
        ...     np.testing.assert_allclose(actual.mean, expected.mean, atol=1e-6)
        ...     np.testing.assert_allclose(
        ...         actual.covariance_matrix, expected.covariance_matrix, atol=1e-6
        ...     )
    """

    parallel: bool = eqx.field(default=False, kw_only=True, static=True)
    associative: ClassVar[bool] = False

    def init_prepare(
        self, model: DynamicalModel, /, *, key: PRNGKeyArray | None
    ) -> Filtered:
        """Prepare the initial scan state."""
        raise NotImplementedError

    def filter_prepare(
        self,
        model: DynamicalModel,
        inputs: FilterInputs,
        /,
        *,
        key: PRNGKeyArray | None,
    ) -> Prepared:
        """Prepare this observation independently of the previous state."""
        raise NotImplementedError

    def filter_combine(
        self, model: DynamicalModel, previous: Filtered, prepared: Prepared, /
    ) -> Filtered:
        """Combine the previous state and the prepared observation."""
        raise NotImplementedError

    def build_filter(
        self, model: DynamicalModel
    ) -> PrepareCombineSteps[Prepared, Filtered]:
        _require_steps(
            self,
            PrepareCombineFilterConfig,
            ("init_prepare", "filter_prepare", "filter_combine"),
        )
        return CuthbertFilter(
            init_prepare=partial(self.init_prepare, model),
            filter_prepare=partial(self.filter_prepare, model),
            filter_combine=partial(self.filter_combine, model),
            associative=self.associative,
        )

    @abc.abstractmethod
    def gather_outputs(self, filtered: Filtered, /) -> FilterOutputs:
        """Select the evidence, belief, and diagnostics to retain for this observation."""
        ...


_FilterConfig = (
    BaseFilterConfig | PredictUpdateFilterConfig | PrepareCombineFilterConfig
)


@dataclasses.dataclass(frozen=True)
class EnKFBaseConfig(BaseFilterConfig):
    """Shared options for discrete- and continuous-time EnKF configs."""

    requires_key: ClassVar[bool] = True
    n_particles: int = 30
    crn_seed: PRNGKeyArray | None = dataclasses.field(
        default_factory=lambda: jr.PRNGKey(0)
    )
    perturb_measurements: bool | None = None
    inflation_delta: float | None = 0.05
    localization: EnKFLocalizationConfig | EnKFLocalizationFunctions | None = None
    recorded_filtered_states_cov_jitter: float = (
        1e-5  # this is good for float32, may want to reduce for float64
    )
    ensemble_subspace: bool | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.ensemble_subspace and (
            self.localization is not None or self.filter_source != "cuthbert"
        ):
            raise ValueError(
                "ensemble_subspace=True requires the Cuthbert backend "
                "and no localization."
            )
        if self.localization is not None and not isinstance(
            self.localization,
            EnKFLocalizationConfig | EnKFLocalizationFunctions,
        ):
            raise TypeError(
                "EnKFConfig.localization must be EnKFLocalizationConfig, "
                "EnKFLocalizationFunctions, or None."
            )
        reserved_hooks = {
            "modify_cross_covariance",
            "construct_chol_innovation_covariance",
            "modify_predicted_observation_covariance",
        }
        conflicts = sorted(reserved_hooks.intersection(self.extra_filter_kwargs))
        if conflicts:
            raise ValueError(
                "EnKF localization callback names are reserved in "
                f"extra_filter_kwargs: {', '.join(conflicts)}. Use "
                "EnKFLocalizationFunctions via EnKFConfig.localization instead."
            )

        # Check that the jitter is nonnegative float
        _validate_nonnegative_float(
            "recorded_filtered_states_cov_jitter",
            self.recorded_filtered_states_cov_jitter,
        )


@dataclasses.dataclass(frozen=True)
class EnKFConfig(EnKFBaseConfig):
    r"""Ensemble Kalman Filter (EnKF) for discrete-time models.

    The **default filter** for discrete-time models. A good general-purpose
    filter for nonlinear models with Gaussian observations. Works with any
    differentiable or non-differentiable dynamics and scales well to moderate
    state dimensions. Cheaper per-step than the particle filter, but assumes
    observations are approximately Gaussian given the ensemble.

    The observation noise covariance must be **state-independent** (it may
    still depend on time or controls). Using a state-dependent scale with the
    cuthbert backend raises a `ValueError`; if you need heteroscedastic noise,
    use `PFConfig` instead.

    The primary tuning knob is `n_particles`, with more particles providing
    more accurate results at the cost of higher compute.
    If the ensemble collapses over long trajectories, increase
    `inflation_delta`.

    Supports missing observations via NaNs.

    Attributes:
        n_particles (int): Number of ensemble members. More members give a
            better covariance estimate at higher compute cost. Defaults to
            `30`.
        crn_seed (PRNGKeyArray | None): Fixed PRNG key for the ensemble. Defaults
            to `jr.PRNGKey(0)`, i.e., common random numbers are used. This
            can reduce variance in gradient-based learning, but introduces
            further bias.
        perturb_measurements (bool | None): Add noise to observations before
            the ensemble update (stochastic EnKF). Set `False` for the
            square-root variant. `None` defers to the backend default.
        inflation_delta (float | None): Scale deviations from the ensemble mean by
            \(1 + \delta\) after propagation, before scoring and updating.
            Defaults to `0.05`. `None` disables inflation.
        localization (EnKFLocalizationConfig | EnKFLocalizationFunctions | None):
            Optional structured covariance localization. Distance-based
            localization provides built-in Gaussian and Gaspari-Cohn tapers or
            accepts a custom covariance callable. Advanced users can instead
            supply Cuthbert-compatible callbacks.
        ensemble_subspace (bool | None): Perform the update in ensemble space.
            `None` selects it when `n_particles < observation_dim` and
            localization is absent. `True` forces it and `False` disables it.
            Available only with the Cuthbert backend and without localization.
            This may be more efficient when `n_particles` < `state_dim`, and almost
            certainly more efficient if `n_particles` << `state_dim`, but may interfere
            with localization. See [the Cuthbert documentation](https://state-space-models.github.io/cuthbert/api_cuthbert/ensemble_kalman/ensemble_kalman_filter/)
            for more details.
        recorded_filtered_states_cov_jitter (float): Nonnegative \(\epsilon\) added to
            the **recorded** filtered-state covariance as \(\epsilon I\).
            This only affects the covariance when converted to a `MultivariateNormal` or `LowRankMultivariateNormal`
            distribution (notably those returned in `ConditionedResult.dists`); it never
            enters the EnKF update, the filter recursion, or the marginal
            likelihood.
            When `n_particles - 1 < state_dim`, the ensemble covariance is singular,
            this regularization is necessary to give the recorded distributions a well-defined density (sampling will work nonetheless).
            Defaults to `1e-5`. Will work for variance around 1, but may need a bigger value
            for larger magnitudes and may want to reduce when using float64. Pass `0.0` for the exact, unregularised covariance.
        filter_source (FilterSource): Backend. Defaults to `"cuthbert"`.

    ??? note "Algorithm Reference"
        The ensemble Kalman filter comprises ensemble members $x_t^{(i)}, i = 1, \ldots, N_{\text{particles}}$.
        There are many implementation tricks in the EnKF; we describe the basic version here.

        For each time step \(t\), the ensemble is propagated forward by the transition model:

        $$
            \hat{x}_t^{(i)} = f(x_t^{(i)}, u_t, t_t) + \epsilon_t^{(i)},
        $$

        where \(u_t\) is the control input at time \(t\) and \(t_t\) is the time of the transition,
        and \(\epsilon_t^{(i)} \sim \mathcal{N}(0, Q)\) is the process noise.

        Each ensemble member is then updated using observations:

        $$
            x_t^{(i)} = \hat{x}_t^{(i)} + \hat{K}_t^{(i)} \left(y_t - h(x_t^{(i)}, u_t, t_t)\right),
        $$

        where $\hat{K}_t^{(i)}$ is the Kalman gain for the \(i\)-th ensemble member, computed as

        $$
            \hat{K}_t^{(i)} = \hat{P}_t^{(i)} H^\top (H \hat{P}_t^{(i)} H^\top + R)^{-1},
        $$

        where $\hat{P}_t^{(i)}$ is the empirical covariance of the particles, and $R$ is the
        covariance of the observation model.

        The resulting estimator is known to be biased for non-linear observations, but is often rather
        robust in practice to moderate nonlinearities. It is particualrly effective for high-dimensional
        inverse problems, where other particle methods like particle filters often struggle.

        References:

            - The implementation details are due to: Sanz-Alonso, D., Stuart, A. M., & Taeb, A. (2018).
                Inverse problems and data assimilation. [arXiv:1810.06191](https://arxiv.org/abs/1810.06191).
            - For a classical reference to the ensemble Kalman filter, see: Evensen, G. (2003).
                The ensemble Kalman filter: Theoretical formulation and practical implementation. Ocean Dynamics, 53(4), 343-367.
            - The solution using automatic differentiation for nonlinear dynamics is due to: Chen, Y., Sanz-Alonso, D., & Willett, R. (2022).
                Autodifferentiable ensemble Kalman filters. SIAM Journal on Mathematics of Data Science, 4(2), 801-833.
                [Available Online](https://epubs.siam.org/doi/abs/10.1137/21M1434477).
    """

    filter_source: CuthbertOnlyFilterSource = "cuthbert"

    def build_filter(self, model: DynamicalModel) -> CuthbertFilter:
        from dynestyx.inference.integrations.cuthbert.discrete_filter import build_enkf

        return build_enkf(model, self)


@dataclasses.dataclass(frozen=True)
class PFResamplingConfig:
    """Resampling strategy for particle-based filters.

    The defaults (`"systematic"`, `"stop_gradient"`) are appropriate for most
    workflows. The resampling step includes both a non-differentiable base method,
    and a differentiable method for handling gradients.

    For most problems, especially with bootstrap particle filters, the `stop_gradient` method is preferred.
    The `soft` method can be useful when a non-bootstrap PF is used and gradients are required to flow through the resampling step.
    The `straight_through` approach is biased on the backwards pass, and is not recommended, but is okay to use for gradient-free inference.

    Attributes:
        base_method (ResamplingBaseMethod): Algorithm used to draw new
            particles from the weight distribution. `"systematic"` *(default)*
            has the lowest variance and is preferred in most cases.
            `"multinomial"` and `"stratified"` are also available.
        differential_method (ResamplingDifferentiableMethod): How gradients
            are handled across the discrete resampling step.
            `"stop_gradient"` *(default)* treats indices as constants.
            `"straight_through"` or `"soft"` allow gradients to pass through
            (needed for gradient-based training of model parameters).
        softness (float): Temperature for soft resampling. Only used when
            `differential_method="soft"`. Lower values are closer to non-differentiable resampling,
            and higher values are closer to the differentiable method. Defaults to `0.7`.
        alpha (float): Multiplier for the log-weight gradient correction in
            Cuthbert's `"stop_gradient"` resampling. Cuthbert clips it to `[0, 1]`.
            Defaults to `1.0` for the full correction. `0.0` removes the
            correction. The forward pass is independent of `alpha`.

    ??? note "Algorithm Reference"
        With `alpha=1.0`, the stop gradient method provides an unbiased score estimate for the marginal likelihood via the classical Fisher estimate.
        This is accomplished directly through automatic differentiation. For non-bootstrap filters, the proposal estimates will be biased.

        The soft resampling method provides biased score estimates, but propagates gradients through the reasmpling step. It is fast.

        References:

            - For the stop_gradient method, see: Ścibior, A., & Wood, F. (2021).
                Differentiable particle filtering without modifying the forward pass. [arXiv:2106.10314](https://arxiv.org/abs/2106.10314).
            - For the soft method, see: Karkus, P., Hsu, D., & Lee, W. S. (2018, October). Particle filter networks with application to visual localization.
                In Conference on Robot Learning (pp. 169-178). [Available Online](https://proceedings.mlr.press/v87/karkus18a.html).
            - For a recent review of differentiable particle filters, see: Brady, J. J., Cox, B., Li, Y., & Elvira, V. (2025).
                PyDPF: A Python Package for Differentiable Particle Filtering. [arXiv:2510.25693](https://arxiv.org/abs/2510.25693).
    """

    base_method: ResamplingBaseMethod = "systematic"
    differential_method: ResamplingDifferentiableMethod = "stop_gradient"
    softness: float = 0.7
    alpha: float = 1.0


@dataclasses.dataclass(frozen=True)
class PFBaseConfig(BaseFilterConfig):
    """Shared options for discrete- and continuous-time PF configs."""

    requires_key: ClassVar[bool] = True
    n_particles: int = 1_000
    resampling_method: PFResamplingConfig = dataclasses.field(
        default_factory=PFResamplingConfig
    )
    ess_threshold_ratio: float = 0.7


@dataclasses.dataclass(frozen=True)
class PFConfig(PFBaseConfig):
    r"""Bootstrap Particle Filter (PF) for discrete-time models.

    The most flexible filter: works with any model, including non-Gaussian
    observations and highly nonlinear dynamics.
    The main cost is that accuracy scales with the number of particles, so
    large state dimensions can become expensive.

    The primary tuning knob is `n_particles`. Estimates will generally get better
    and less noisy with more particles, but introduces a linear computational cost.
    `ess_threshold_ratio` controls the frequency of resampling; sampling more frequently
    can help avoid particle degeneracy, but also increases variance.

    NaN-valued `obs_values` are allowed, but they are not treated specially by
    the particle filter. Whether missing observations work correctly is up to
    the user-specified transition and observation functions to handle NaNs
    appropriately. A warning is emitted when NaNs are detected in `obs_values`.

    Attributes:
        n_particles (int): Number of particles. More particles give a lower-
            variance log-likelihood estimate at linear compute cost. Defaults
            to `1_000`.
        resampling_method (PFResamplingConfig): Controls the resampling
            algorithm and gradient behaviour. See `PFResamplingConfig`.
            Defaults to systematic resampling with stop-gradient.
        ess_threshold_ratio (float): Resampling fires when the effective
            sample size drops below `ess_threshold_ratio * n_particles`.
            `1.0` → always resample; `0.0` → never. Defaults to `0.7`.
        filter_source (FilterSource): Backend. Defaults to `"cuthbert"`, which is currently the only available implementation.

    ??? note "Algorithm Reference"
        At each step, particles are propagated through the transition and
        reweighted by the observation likelihood. The resulting empirical distribution
        is asymptotically exact to the true filtering distribution as the number of particles goes to infinity.
        The marginal log-likelihood without a resampling step is estimated as:

        \[
            \log p(y_{1:T}) \approx \sum_{t=1}^T \log \frac{1}{N}
            \sum_{i=1}^N \tilde{w}_t^{(i)}
        \]

        where $\tilde{w}_t^{(i)}$ is the are unnormalized weights of each particle.

        There are several different resampling algorithms available, which result in different
        approximations of the score function $\nabla_\theta \log p(y_{1:T} | \theta)$.
        For more information on these options, see `PFResamplingConfig`.

        References:

        - For a classical reference to particle filters, see: Doucet, A., De Freitas, N., & Gordon, N. (2001). An Introduction to Sequential Monte Carlo Methods.
            In Sequential Monte Carlo Methods in Practice (pp. 3-14). New York, NY: Springer New York.
        - For a more modern textbook, see Chapter 11.4 of: Särkkä, S., & Svensson, L. (2023).
            Bayesian Filtering and Smoothing (Vol. 17). Cambridge University Press.
            [Available Online](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf).
        - For a more recent review of differentiable particle filters, see: Brady, J. J., Cox, B., Li, Y., & Elvira, V. (2025).
            PyDPF: A Python Package for Differentiable Particle Filtering. [arXiv:2510.25693](https://arxiv.org/abs/2510.25693).
    """

    filter_source: CuthbertOnlyFilterSource = "cuthbert"

    def build_filter(self, model: DynamicalModel) -> CuthbertFilter:
        from dynestyx.inference.integrations.cuthbert.discrete_filter import build_pf

        return build_pf(model, self)


def _discrete_backend(source: CuthbertOrCDDynamaxFilterSource):
    # Import lazily because both integrations depend on these config classes.
    if source == "cd_dynamax":
        from dynestyx.inference.integrations.cd_dynamax import discrete_filter
    elif source == "cuthbert":
        from dynestyx.inference.integrations.cuthbert import discrete_filter
    else:
        raise ValueError(f"Unknown filter_source={source!r}.")
    return discrete_filter


@dataclasses.dataclass(frozen=True)
class EKFConfig(BaseFilterConfig):
    r"""Extended Kalman Filter (EKF) for discrete-time models.

    The EKF linearizes nonlinear dynamics at the current mean estimate
    via a first-order Taylor expansion. It is fast and simple, but may
    not work well for strongly nonlinear models. The Taylor series expansion
    is automatically performed via Jax autodiff.

    This is exact (but wasteful) for linear-Gaussian models.

    In the current interface with the `cd_dynamax` discrete-time backend,
    time-varying models silently ignore absolute time arguments.
    For genuinely time-varying discrete-time models, use a
    backend/configuration that preserves absolute time semantics, such as
    `dsx.configs.EnKFConfig(filter_source="cuthbert")`. Only use
    `filter_source="cd_dynamax"` for time-invariant models.

    Does not support missing observations (data cannot have NaNs).

    Attributes:
        filter_emission_order (FilterEmissionOrder): Linearisation order for
            the observation function. `"first"` *(default)* is the standard
            Jacobian-based EKF. `"second"` reduces bias for strongly curved
            observation maps at the cost of Hessian computation. `"zeroth"`
            skips observation linearisation.
        filter_source (FilterSource): Backend. Defaults to `"cuthbert"`.

    ??? note "Algorithm Reference"
        The EKF propagates a Gaussian approximation
        \(\mathcal{N}(\hat x_{t|t}, P_{t|t})\) through Jacobian
        linearizations of \(f\) and \(h\):

        \[
            \hat x_{t|t-1} = f(\hat x_{t-1|t-1}),
            \quad P_{t|t-1} = F_t P_{t-1|t-1} F_t^\top + Q_t
        \]

        where $F_t$ is the Jacobian of $f$ at $\hat x_{t|t-1}$,
        and proceeds via the typical Kalman update.

        References:

        - The `cuthbert` implementation of the EKF is based on the `taylor_kf` module therein.
            See the [cuthbert documentation](https://state-space-models.github.io/cuthbert/cuthbert_api/gaussian/taylor/) for more information.
        - For a more modern textbook reference, see Chapter 7 of: Särkkä, S., & Svensson, L. (2023).
            Bayesian Filtering and Smoothing (Vol. 17). Cambridge University Press.
            [Available Online](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf).
    """

    filter_source: CuthbertOrCDDynamaxFilterSource = "cuthbert"
    filter_emission_order: FilterEmissionOrder = "first"

    def build_filter(
        self, model: DynamicalModel
    ) -> PredictUpdateFilter | CuthbertFilter:
        return _discrete_backend(self.filter_source).build_ekf(model, self)


@dataclasses.dataclass(frozen=True)
class KFConfig(BaseFilterConfig):
    r"""Kalman Filter (KF) for discrete-time linear-Gaussian models.

    The exact Bayesian filter for linear-Gaussian state-space models; requires
    a model built with `LTI_discrete` or using
    `LinearGaussianStateEvolution` + `LinearGaussianObservation`. For
    nonlinear Gaussian models, use `EKFConfig`, `UKFConfig`, or `EnKFConfig` instead.

    Supports missing observations via NaNs when `filter_source="cuthbert"`. Does not support missing observations (data cannot have NaNs) when `filter_source="cd_dynamax"`.

    Time-varying linear-Gaussian models (callable `(t_now, t_next)` / `(t,)`
    parameters on `LinearGaussianStateEvolution` /
    `LinearGaussianObservation`) are supported only with
    `filter_source="cuthbert"`; `filter_source="cd_dynamax"` raises
    `TypeError` for callable parameters.

    Attributes:
        filter_source (FilterSource): Backend. Defaults to `"cd_dynamax"`.
        associative (bool | None): Whether to enable cuthbert's associative
            parallel-in-time scan. This is only supported when
            `filter_source="cuthbert"`. Defaults to `None`, which selects
            an associative scan if `filter_source="cuthbert"`, and a
            sequential scan otherwise.

    ??? note "Algorithm Reference"
        When the dynamics and observation process of a dynamical system are both linear-Gaussian,
        the recursive updates can be computed in closed form.

        This proceeds via a "prediction" step, where the mean and covariance are propagated forward in time,
        and an "update" step, where the mean and covariance are updated with the observation.

        The prediction step is given by:

        $$
            \hat x_{t|t-1} = A \hat x_{t-1|t-1} + b,
            \quad P_{t|t-1} = A P_{t-1|t-1} A^\top + Q
        $$

        The update step is given by:

        $$
            \hat x_{t|t} = \hat x_{t|t-1} + K_t (y_t - H \hat x_{t|t-1}),
            \quad P_{t|t} = (I - K_t H) P_{t|t-1}
        $$

        where $K_t$ is the Kalman gain.

        The Kalman gain is given by:

        $$
            K_t = P_{t|t-1} H^\top (H P_{t|t-1} H^\top + R)^{-1}
        $$

        where $H$ is the Jacobian of $h$ at $\hat x_{t|t-1}$.

        There are variants to the particular algorithm; the `cuthbert` implementation is the so-called "square root" form.
        This provides a more numerically stable implementation of the Kalman filter.

        References:

        - For the classsical reference, see: Kalman, R. E. (1960).
            A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering, 82(1), 35-45.
        - For a more modern textbook reference, see Chapter 6 of: Särkkä, S., & Svensson, L. (2023).
            Bayesian Filtering and Smoothing (Vol. 17). Cambridge University Press.
            [Available Online](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf).
        - For more details on the `cuthbert` implementation, see the [cuthbert documentation](https://state-space-models.github.io/cuthbert/cuthbert_api/gaussian/kalman/).
    """

    filter_source: CuthbertOrCDDynamaxFilterSource = "cd_dynamax"
    associative: bool | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.associative is None:
            object.__setattr__(self, "associative", self.filter_source == "cuthbert")

        if self.associative and self.filter_source != "cuthbert":
            raise ValueError(
                "KFConfig(associative=True) is only supported with "
                "filter_source='cuthbert'."
            )

    def build_filter(
        self, model: DynamicalModel
    ) -> PredictUpdateFilter | CuthbertFilter:
        return _discrete_backend(self.filter_source).build_kf(model)


@dataclasses.dataclass(frozen=True)
class UKFConfig(BaseFilterConfig):
    r"""Unscented Kalman Filter (UKF) for discrete-time models.

    A derivative-free Gaussian filter that handles stronger nonlinearities
    than the EKF by propagating a small, deterministic set of *sigma points*
    through the dynamics. No Jacobians are computed. Slightly more expensive
    than the EKF but often more accurate on curved manifolds.

    The default parameters (`alpha`, `beta`, `kappa`) work well for most
    problems; they rarely need to be changed.

    In the current interface with the `cd_dynamax` discrete-time backend,
    time-varying models silently ignore absolute time arguments.
    For genuinely time-varying discrete-time models, use a
    backend/configuration that preserves absolute time semantics, such as
    `dsx.configs.EKFConfig(filter_source="cuthbert")`. Only use
    `filter_source="cd_dynamax"` for time-invariant models.

    Does not support missing observations (data cannot have NaNs).

    Attributes:
        alpha (float): Spread of sigma points around the current mean.
            Smaller → tighter cluster; larger → sigma points reach further.
            Defaults to \(\sqrt{3}\).
        beta (int): Encodes prior knowledge about the distribution shape.
            `2` is optimal for Gaussians. Defaults to `2`.
        kappa (int): Secondary scaling parameter. Defaults to `1`.
        filter_source (FilterSource): Backend. Defaults to `"cd_dynamax"`.

    ??? note "Algorithm Reference"
        For a state of dimension \(n\), \(2n+1\) sigma points are placed as:

        $$
            \mathcal{X}_0 = \hat x, \quad
            \mathcal{X}_i = \hat x \pm \sqrt{(n + \lambda) P}_i, \quad
            \lambda = \alpha^2 (n + \kappa) - n
        $$

        Each sigma point is propagated through \(f\) and \(h\); the outputs
        are recombined with weights depending on \(\alpha, \beta, \kappa\) to
        recover the predicted mean and covariance.

        References:
        - For the original paper, see: Julier, S. J., & Uhlmann, J. K. (1997). New extension of the Kalman filter to nonlinear systems. SPIE Proceedings, 3068.
        - For a more modern textbook reference, see Section 8.8 of: Särkkä, S., & Svensson, L. (2023).
            Bayesian Filtering and Smoothing (Vol. 17). Cambridge University Press.
            [Available Online](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf).
    """

    alpha: float = math.sqrt(3)
    beta: int = 2
    kappa: int = 1
    filter_source: CDDynamaxOnlyFilterSource = "cd_dynamax"

    def build_filter(self, model: DynamicalModel) -> PredictUpdateFilter:
        from dynestyx.inference.integrations.cd_dynamax.discrete_filter import (
            build_ukf,
        )

        return build_ukf(model, self)


@dataclasses.dataclass(frozen=True)
class ContinuousTimeConfig:
    """Solver options shared by all continuous-discrete filter configs.

    Between observation times, the filter propagates a distribution (or
    ensemble/particles) forward in continuous time by solving an ODE/SDE
    numerically. These options control that solver.

    Attributes:
        filter_state_order (FilterStateOrder): Accuracy of the continuous-time
            propagation between observations. `"first"` *(default)* propagates
            both mean and covariance (sufficient for most problems). `"zeroth"`
            propagates only the mean (faster, less accurate). `"second"` adds
            a higher-order correction for strongly nonlinear drifts.
        diffeqsolve_max_steps (int): Maximum ODE solver steps between any two
            consecutive observations. Increase if the solver hits this limit
            (stiff dynamics or very long inter-observation gaps). Defaults to
            `1_000`.
        diffeqsolve_dt0 (float): Initial step-size hint for the solver.
            Adaptive solvers adjust this automatically; fixed-step solvers
            use it as the constant step. Defaults to `0.01`.
        diffeqsolve_kwargs (dict): Additional kwargs forwarded to
            `diffrax.diffeqsolve` (e.g. `solver`, `stepsize_controller`,
            `adjoint`). Defaults to `{}`.
    """

    filter_state_order: FilterStateOrder = "first"
    diffeqsolve_max_steps: int = 1_000
    diffeqsolve_dt0: float = 0.01
    diffeqsolve_kwargs: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ContinuousTimeKFConfig(BaseFilterConfig, ContinuousTimeConfig):
    r"""Continuous-discrete Kalman Filter (CD-KF).

    The exact Bayesian filter for continuous-time linear-Gaussian models.
    Use this when your model was built with `LTI_continuous`. For nonlinear
    SDEs, use `ContinuousTimeEKFConfig`, `ContinuousTimeUKFConfig`, or
    `ContinuousTimeEnKFConfig`.

    Does not support missing observations (data cannot have NaNs).

    Inherits solver options from `ContinuousTimeConfig` and recording
    options from `BaseFilterConfig`.

    Attributes:
        filter_source (FilterSource): Backend. Defaults to `"cd_dynamax"`.

    ??? note "Algorithm Reference"
        Between observations the mean and covariance evolve via the
        Kalman–Bucy ODEs:

        $$
            \dot{\hat x} = A \hat x + B u,
            \quad \dot P = A P + P A^\top + L Q L^\top
        $$

        At each observation the standard Kalman update is applied.

        References:

        - For a modern textbook reference, see Chapter 10.6 of: Särkkä, S., & Solin, A. (2019).
            Applied Stochastic Differential Equations. Cambridge University Press.
            [Available Online](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf).
    """

    filter_source: CDDynamaxOnlyFilterSource = "cd_dynamax"

    def build_filter(self, model: DynamicalModel) -> PredictUpdateFilter:
        from dynestyx.inference.integrations.cd_dynamax.continuous_filter import (
            build_kf,
        )

        return build_kf(model, self)


@dataclasses.dataclass(frozen=True)
class ContinuousTimeEnKFConfig(EnKFBaseConfig, ContinuousTimeConfig):
    r"""Continuous-discrete Ensemble Kalman Filter (CD-EnKF).

    The **default filter** for continuous-time models. Each ensemble member
    is propagated forward by solving the SDE between observations; the
    ensemble Kalman update is applied at observation times. Works with any
    SDE model without requiring gradients.

    Does not support missing observations (data cannot have NaNs).

    Localization is not available in this continuous-time backend. To localize
    a deterministic continuous-time model, wrap it in `Discretizer` and use
    the Cuthbert-backed discrete `EnKFConfig`.

    See `EnKFConfig` for particle/ensemble tuning options and
    `ContinuousTimeConfig` for solver options.

    Attributes:
        inflation_delta (float | None): Scale deviations from the ensemble mean by
            \(1 + \delta\) for the observation update, after computing the step's
            log likelihood. Defaults to `0.05`. `None` disables inflation.
        filter_source (FilterSource): Backend. Defaults to `"cd_dynamax"`.

    ??? note "Algorithm Reference"
        References:

        - The implementation details are due to: Sanz-Alonso, D., Stuart, A. M., & Taeb, A. (2018).
            Inverse problems and data assimilation. [arXiv:1810.06191](https://arxiv.org/abs/1810.06191).
        - For a classical reference to the ensemble Kalman filter, see: Evensen, G. (2003).
            The ensemble Kalman filter: Theoretical formulation and practical implementation. Ocean Dynamics, 53(4), 343-367.
        - The solution using automatic differentiation for nonlinear dynamics is due to: Chen, Y., Sanz-Alonso, D., & Willett, R. (2022).
            Autodifferentiable ensemble Kalman filters. SIAM Journal on Mathematics of Data Science, 4(2), 801-833.
            [Available Online](https://epubs.siam.org/doi/abs/10.1137/21M1434477).
    """

    filter_source: CDDynamaxOnlyFilterSource = "cd_dynamax"

    def __post_init__(self):
        super().__post_init__()
        if self.localization is not None:
            raise ValueError(
                "ContinuousTimeEnKFConfig does not support localization. Wrap the "
                "continuous model in Discretizer and use the Cuthbert-backed "
                "discrete EnKFConfig instead."
            )

    def split_keys(self, key: PRNGKeyArray, length: int):
        # CD-EnKF pairs analysis at t with the forecast from t to t+1.
        keys = jr.split(key, length + 1)
        pairs = jax.vmap(lambda k: jr.split(k, 2))(keys[1:])
        return keys[0], jnp.roll(pairs[:, 0], 1, axis=0), pairs[:, 1]

    def gather_outputs(self, prior, filtered) -> FilterOutputs:
        return super().gather_outputs(prior, filtered[1])

    def build_filter(self, model: DynamicalModel) -> PredictUpdateFilter:
        from dynestyx.inference.integrations.cd_dynamax.continuous_filter import (
            build_enkf,
        )

        return build_enkf(model, self)


@dataclasses.dataclass(frozen=True)
class ContinuousTimeDPFConfig(PFBaseConfig, ContinuousTimeConfig):
    r"""Continuous-discrete Differentiable Particle Filter (CD-DPF).

    Particle filter for continuous-time SDEs. Particles are propagated by
    solving the SDE between observations; importance weights are updated at
    each observation time. Supports non-Gaussian observations and arbitrary
    nonlinear dynamics.

    Does not support missing observations (data cannot have NaNs).

    Uses multinomial resampling by default (vs. systematic in `PFConfig`)
    for better compatibility with gradient-based training.

    See `PFConfig` for particle tuning options and `ContinuousTimeConfig`
    for solver options.

    Attributes:
        filter_source (FilterSource): Backend. Defaults to `"cd_dynamax"`.
        resampling_method (PFResamplingConfig): Defaults to
            `dsx.configs.PFResamplingConfig(base_method="multinomial")`.

    ??? note "Algorithm Reference"
        The bootstrap version of the continuous-discrete PF is the same as the discrete-time PF version.
        See `PFConfig` for more information.
    """

    filter_source: CDDynamaxOnlyFilterSource = "cd_dynamax"
    resampling_method: PFResamplingConfig = dataclasses.field(
        default_factory=lambda: PFResamplingConfig(base_method="multinomial")
    )

    def gather_outputs(self, prior, filtered) -> FilterOutputs:
        return super().gather_outputs(prior, filtered[1])

    def build_filter(self, model: DynamicalModel) -> PredictUpdateFilter:
        from dynestyx.inference.integrations.cd_dynamax.continuous_filter import (
            build_dpf,
        )

        return build_dpf(model, self)


@dataclasses.dataclass(frozen=True)
class ContinuousTimeEKFConfig(EKFConfig, ContinuousTimeConfig):
    r"""Continuous-discrete Extended Kalman Filter (CD-EKF).

    Fast Gaussian filter for mildly nonlinear SDEs. Requires differentiable
    dynamics (JAX autodiff is used). The moment equations for the Gaussian
    approximation are solved between observations and a Kalman update is
    applied at each observation.

    Does not support missing observations (data cannot have NaNs).

    See `EKFConfig` for linearisation options and `ContinuousTimeConfig`
    for solver options.

    Attributes:
        filter_source (FilterSource): Backend. Defaults to `"cd_dynamax"`.

    ??? note "Algorithm Reference"
        References:

        - For a modern textbook reference, see Chapter 10.7 of: Särkkä, S., & Solin, A. (2019).
            Applied Stochastic Differential Equations. Cambridge University Press.
            [Available Online](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf).
    """

    filter_source: CDDynamaxOnlyFilterSource = "cd_dynamax"

    def build_filter(self, model: DynamicalModel) -> PredictUpdateFilter:
        from dynestyx.inference.integrations.cd_dynamax.continuous_filter import (
            build_ekf,
        )

        return build_ekf(model, self)


@dataclasses.dataclass(frozen=True)
class ContinuousTimeUKFConfig(UKFConfig, ContinuousTimeConfig):
    """Continuous-discrete Unscented Kalman Filter (CD-UKF).

    Derivative-free Gaussian filter for nonlinear SDEs. Sigma points are
    propagated through the SDE between observations; the unscented transform
    is applied at each observation update. More accurate than CD-EKF for
    strongly nonlinear drifts without requiring Jacobians.

    Does not support missing observations (data cannot have NaNs).

    See `UKFConfig` for sigma-point tuning options and `ContinuousTimeConfig`
    for solver options.

    Attributes:
        filter_source (FilterSource): Backend. Defaults to `"cd_dynamax"`.

    ??? note "Algorithm Reference"
        References:

        - For a modern textbook reference, see Section 10.8 of: Särkkä, S., & Solin, A. (2019).
            Applied Stochastic Differential Equations. Cambridge University Press.
            [Available Online](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf).
    """

    filter_source: CDDynamaxOnlyFilterSource = "cd_dynamax"

    def build_filter(self, model: DynamicalModel) -> PredictUpdateFilter:
        from dynestyx.inference.integrations.cd_dynamax.continuous_filter import (
            build_ukf,
        )

        return build_ukf(model, self)


DiscreteTimeConfigs: tuple[type, ...] = (
    EnKFConfig,
    PFConfig,
    EKFConfig,
    KFConfig,
    UKFConfig,
)

ContinuousTimeConfigs: tuple[type, ...] = (
    ContinuousTimeKFConfig,
    ContinuousTimeEnKFConfig,
    ContinuousTimeDPFConfig,
    ContinuousTimeEKFConfig,
    ContinuousTimeUKFConfig,
)


@dataclasses.dataclass(frozen=True)
class HMMConfig(BaseFilterConfig):
    r"""Exact filter for Hidden Markov Models (finite discrete state space).

    Use this when your latent state takes values in a finite set (e.g. a
    discrete regime model). The forward algorithm computes the exact marginal
    log-likelihood and filtered belief over states at each time step.

    For continuous latent-state models, use any other filter config.

    Supports missing observations via NaNs. Fully missing rows are skipped by
    neutralizing the observation term, and partial missing rows are supported for
    exact-marginalizable observation families such as `MultivariateNormal` and
    factorizable `Independent(..., 1)` observations.

    For categorical observations, encode observed entries as zero-based integer
    labels `0..K-1` and represent missing entries with `NaN`.

    Attributes:
        record_filtered (bool | None): Save the filtered state probabilities
            \(p(z_t \mid y_{1:t})\) as a deterministic site. `None` defers to
            the backend default.
        record_log_filtered (bool | None): Save the log of the filtered state
            probabilities as a deterministic site. `None` defers to the
            backend default.
        filter_source (FilterSource): Backend. Defaults to `"dynestyx"`.

    ??? note "Algorithm Reference"
        At each step the belief vector \(\pi_t = p(z_t \mid y_{1:t})\) is
        updated exactly:

        \[
            \pi_t^{\text{pred}} = T^\top \pi_{t-1}, \quad
            \pi_t \propto \ell(y_t \mid z_t) \, \pi_t^{\text{pred}}
        \]

        The log-likelihood is the sum of the log normalisation constants.
    """

    record_filtered: bool | None = None
    record_log_filtered: bool | None = None
    filter_source: DynestyxOnlyFilterSource = "dynestyx"


HMMConfigs: tuple[type, ...] = (HMMConfig,)


def _config_to_record_kwargs(config: _FilterConfig) -> dict:
    """Build record_kwargs dict from config. Config must have all record_* fields."""
    if isinstance(config, HMMConfig):
        return {
            "record_filtered": config.record_filtered,
            "record_log_filtered": config.record_log_filtered,
            "record_max_elems": config.record_max_elems,
        }
    else:
        return {
            "record_filtered_states_mean": config.record_filtered_states_mean,
            "record_filtered_states_cov": config.record_filtered_states_cov,
            "record_filtered_states_cov_diag": config.record_filtered_states_cov_diag,
            "record_filtered_particles": config.record_filtered_particles,
            "record_filtered_log_weights": config.record_filtered_log_weights,
            "record_filtered_states_chol_cov": config.record_filtered_states_chol_cov,
            "record_predicted_observations_mean": config.record_predicted_observations_mean,
            "record_predicted_observations_cov": config.record_predicted_observations_cov,
            "record_predicted_observations_ensemble": config.record_predicted_observations_ensemble,
            "record_max_elems": config.record_max_elems,
        }
