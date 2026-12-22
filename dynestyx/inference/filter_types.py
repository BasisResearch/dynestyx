"""The records and callbacks used by custom filters.

`FilterInputs` describes what a step knows about the current observation.
The filter can represent its internal belief however it likes. It returns the
parts Dynestyx should keep in `FilterOutputs`.
"""

from collections.abc import Callable
from typing import NamedTuple, NotRequired, Protocol, TypedDict, runtime_checkable

import equinox as eqx
from cd_dynamax.dynamax.linear_gaussian_ssm.inference import PosteriorGSSMFiltered
from cd_dynamax.src.continuous_discrete_nonlinear_ssm.models import (
    PosteriorCDNLSSMFiltered,
)
from cuthbert.ensemble_kalman.ensemble_kalman_filter import EnKFState
from cuthbert.gaussian.kalman import KalmanFilterState
from cuthbert.gaussian.taylor import LinearizedKalmanFilterState
from cuthbert.smc.particle_filter import ParticleFilterState
from jaxtyping import Array, Bool, Float, PRNGKeyArray, Real, Shaped


class FilterObservations(TypedDict):
    """Observation and control arrays for one unbatched forward pass."""

    obs_times: Real[Array, " obs_time"]
    obs_values: Shaped[Array, "obs_time observation_dim"]
    ctrl_times: NotRequired[Real[Array, " control_time"] | None]
    ctrl_values: NotRequired[Real[Array, "control_time control_dim"] | None]


class FilterInputs(NamedTuple):
    """The observation, time, and controls for a filter step.

    Callbacks get one row at a time. The runner also uses this record for a
    whole sequence, with time as the leading axis after any plate dimensions.

    Attributes:
        y: Observation at the current time.
        u: Control at the current time, for the observation model.
        u_prev: Control at the previous time, for the transition into this step.
        time: Time of the current observation.
        time_prev: Time of the previous observation. At the first observation,
            `step_inputs` fills this with `time` and fills `u_prev` with `u`.
        is_first_step: True at the first observation. A prepare/combine filter
            can use this to update its initial prior directly.
    """

    y: Shaped[Array, "*batch_time observation_dim"]
    u: Real[Array, "*batch_time control_dim"]
    u_prev: Real[Array, "*batch_time control_dim"]
    time: Real[Array, "*batch_time"]
    time_prev: Real[Array, "*batch_time"]
    is_first_step: Bool[Array, "*batch_time"]


@runtime_checkable
class Initialize[Prior](Protocol):
    """Return the prior at the first observation time."""

    def __call__(
        self, inputs: FilterInputs, /, *, key: PRNGKeyArray | None
    ) -> Prior: ...


@runtime_checkable
class Predict[Prior, State](Protocol):
    """Forecast the current state from the previous filtered state."""

    def __call__(
        self, filtered: State, inputs: FilterInputs, /, *, key: PRNGKeyArray | None
    ) -> Prior: ...


@runtime_checkable
class Update[Prior, State](Protocol):
    """Condition the prior on `inputs.y` and return the filtered state."""

    def __call__(
        self, prior: Prior, inputs: FilterInputs, /, *, key: PRNGKeyArray | None
    ) -> State: ...


class PredictUpdateFilter[Prior, State](NamedTuple):
    """Bundle the three callbacks for a predict/update filter.

    Return this from `build_filter(model)` when defining the callbacks yourself.
    `initialize` and `predict` return a prior. `update` returns the state that
    the next prediction will use. Those two representations can differ.
    """

    initialize: Initialize[Prior]
    predict: Predict[Prior, State]
    update: Update[Prior, State]


@runtime_checkable
class PredictUpdateSteps[Prior, State](Protocol):
    """The methods the runner needs from a predict/update algorithm.

    A `PredictUpdateFilter` satisfies this protocol. An object with the same methods
    can also be returned from `build_filter(model)`.
    """

    def initialize(
        self, inputs: FilterInputs, /, *, key: PRNGKeyArray | None
    ) -> Prior: ...
    def predict(
        self, filtered: State, inputs: FilterInputs, /, *, key: PRNGKeyArray | None
    ) -> Prior: ...
    def update(
        self, prior: Prior, inputs: FilterInputs, /, *, key: PRNGKeyArray | None
    ) -> State: ...


@runtime_checkable
class PrepareCombineSteps[Prepared, State](Protocol):
    """The methods the runner needs from a prepare/combine algorithm.

    `init_prepare` sets up the initial state. `filter_prepare` uses the current
    inputs alone, then `filter_combine` incorporates the prepared observation
    into the previous state. In a sequential filter, the prepared element and
    filtered state can have different pytree structures. For parallel
    execution, the same combine operation must work on adjacent blocks of
    prepared observations and be associative.
    """

    def init_prepare(self, *, key: PRNGKeyArray | None) -> State: ...
    def filter_prepare(
        self, inputs: FilterInputs, /, *, key: PRNGKeyArray | None
    ) -> Prepared: ...
    def filter_combine(self, previous: State, prepared: Prepared, /) -> State: ...


class PredictedObservationOutputs(eqx.Module):
    """What the filter predicted before seeing the current observation.

    A filter can return the moments or ensemble members it has available.
    The runner stacks these fields over time, after any plate dimensions.

    Attributes:
        mean: Predictive mean in observation space.
        cov: Covariance of the projected state before adding observation noise.
        obs_cov: Full predictive covariance, including observation noise.
        ensemble: Projected forecast members before adding observation noise.
        obs_ensemble: Forecast observations sampled with observation noise.
        noise_cov: Covariance of the observation noise.
    """

    mean: Float[Array, "*batch_time observation_dim"] | None = None
    cov: Float[Array, "*batch_time observation_dim observation_dim"] | None = None
    obs_cov: Float[Array, "*batch_time observation_dim observation_dim"] | None = None
    ensemble: Float[Array, "*batch_time n_members observation_dim"] | None = None
    obs_ensemble: Float[Array, "*batch_time n_members observation_dim"] | None = None
    noise_cov: Float[Array, "*batch_time observation_dim observation_dim"] | None = None


class FilterOutputs(NamedTuple):
    """The part of a filter step that `gather_outputs` keeps.

        Give the filtered belief as either a mean and covariance or particles
        and log weights. A supported native state can also supply the belief.
    The arrays describe a single step when you return them.
        The runner stacks each field over time, after any plate dimensions.

        Attributes:
            log_normalizing_constant: Cumulative log likelihood through this
                observation. The last value becomes `result.marginal_loglik`.
            filtered_means: Mean of the Gaussian filtered belief.
            filtered_covariances: Covariance of the Gaussian filtered belief.
            particles: Particle locations for a weighted filtered belief.
            log_weights: Log weights corresponding to the particle locations.
            predicted_observations: Forecast made before the current update, for
                diagnostics or observation scoring.
            extra_outputs: Named diagnostic arrays exposed as `result.extra_outputs`.
                Use the same keys and shapes at every step.
            states: Optional state pytree exposed as `result.states`.
    """

    log_normalizing_constant: Real[Array, "*batch_time"]
    filtered_means: Real[Array, "*batch_time state_dim"] | None = None
    filtered_covariances: Real[Array, "*batch_time state_dim state_dim"] | None = None
    particles: (
        Real[Array, "*batch_time n_particles state_dim"]
        | Real[Array, "*batch_time n_particles"]
        | None
    ) = None
    log_weights: Real[Array, "*batch_time n_particles"] | None = None
    predicted_observations: PredictedObservationOutputs | None = None
    extra_outputs: dict[str, Array] | None = None
    states: object = None

    @property
    def belief(self) -> "FilterOutputs | CDPosterior | CuthbertState":
        """Prefer explicitly gathered belief arrays, then use a native state."""
        if isinstance(self.states, (CDPosterior, CuthbertState)) and all(
            field is None
            for field in (
                self.filtered_means,
                self.filtered_covariances,
                self.particles,
                self.log_weights,
            )
        ):
            return self.states
        return self


CDPosterior = PosteriorGSSMFiltered | PosteriorCDNLSSMFiltered
CuthbertState = (
    KalmanFilterState | LinearizedKalmanFilterState | ParticleFilterState | EnKFState
)
type SplitKeys = Callable[[PRNGKeyArray, int], tuple[Array, Array, Array]]
