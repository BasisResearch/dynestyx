"""Configuration-driven discretization of continuous-time models."""

from typing import Any

from effectful.ops.semantics import fwd
from effectful.ops.syntax import ObjectInterpretation, implements
from jaxtyping import Array, Real

from dynestyx.configs.discretizer import (
    BaseDiscretizerConfig,
    DiffraxSampleConfig,
    DiscretizerConfig,
    EMScanSampleConfig,
    EulerMaruyamaConfig,
    ExactAffineConfig,
    LocalLinearizationConfig,
    MeanTrajectoryLinearizationConfig,
    ODEFlowConfig,
)
from dynestyx.discretization.exact_affine import _ExactAffineStateEvolution
from dynestyx.discretization.gaussian import _ConfiguredGaussianStateEvolution
from dynestyx.discretization.ode_flow import ode_flow_state_evolution
from dynestyx.discretization.sampled_sde import _SampledSDEStateEvolution
from dynestyx.handlers import (
    HandlesSelf,
    _condition_intp,
    _dynestyx_stack_kind,
    _DynestyxStackKind,
)
from dynestyx.models import (
    AffineDrift,
    DeterministicContinuousTimeStateEvolution,
    DiscreteTimeStateEvolution,
    DynamicalModel,
    StochasticContinuousTimeStateEvolution,
)
from dynestyx.models.core import StateEvolutionLike


def _automatic_discretizer_config(
    cte: DeterministicContinuousTimeStateEvolution
    | StochasticContinuousTimeStateEvolution,
) -> DiscretizerConfig:
    if isinstance(cte, DeterministicContinuousTimeStateEvolution):
        return ODEFlowConfig(jitter_scale=1e-6)
    if (
        isinstance(cte.drift, AffineDrift)
        and cte.potential is None
        and not callable(cte.diffusion.coefficient)
    ):
        return ExactAffineConfig()
    return EulerMaruyamaConfig(covariance_jitter=1e-6)


def discretize_state_evolution(
    cte: StateEvolutionLike,
    config: BaseDiscretizerConfig | None = None,
) -> DiscreteTimeStateEvolution:
    """Discretize a continuous state evolution.

    Uses the same transition discretization as `discretize_dynamics`.
    """
    if not isinstance(
        cte,
        (
            DeterministicContinuousTimeStateEvolution,
            StochasticContinuousTimeStateEvolution,
        ),
    ):
        raise TypeError(
            "Discretizer configs require a continuous-time state "
            f"evolution; got {type(cte).__name__}."
        )
    resolved = _automatic_discretizer_config(cte) if config is None else config
    if isinstance(cte, DeterministicContinuousTimeStateEvolution):
        if isinstance(resolved, ODEFlowConfig):
            return ode_flow_state_evolution(cte, resolved)
        raise TypeError(
            f"{type(resolved).__name__} requires a stochastic continuous-time "
            "state evolution; got DeterministicContinuousTimeStateEvolution."
        )
    if isinstance(resolved, ODEFlowConfig):
        raise TypeError(
            "ODEFlowConfig requires a deterministic continuous-time state "
            "evolution; got StochasticContinuousTimeStateEvolution."
        )
    if isinstance(resolved, ExactAffineConfig):
        return _ExactAffineStateEvolution(
            cte,
            covariance_jitter=resolved.covariance_jitter,
        )
    if isinstance(resolved, (DiffraxSampleConfig, EMScanSampleConfig)):
        return _SampledSDEStateEvolution(cte, resolved)
    if isinstance(
        resolved,
        (
            EulerMaruyamaConfig,
            LocalLinearizationConfig,
            MeanTrajectoryLinearizationConfig,
        ),
    ):
        if isinstance(resolved, LocalLinearizationConfig) and callable(
            cte.diffusion.coefficient
        ):
            raise TypeError(
                "LocalLinearizationConfig requires structurally constant "
                "additive diffusion."
            )
        return _ConfiguredGaussianStateEvolution(cte, resolved)
    raise TypeError(
        "discretizer_config must be a concrete BaseDiscretizerConfig; "
        f"got {type(resolved).__name__}."
    )


def discretize_dynamics(
    dynamics: DynamicalModel,
    discretizer_config: BaseDiscretizerConfig | None = None,
) -> DynamicalModel:
    """Build a discrete-time model from continuous-time dynamics.

    Preserves the initial condition, observation model, control metadata,
    observation-control alignment, and initial time. The state evolution uses
    the transition selected by `discretizer_config`.

    When no config is provided, deterministic ODEs use their numerical flow
    with a transition jitter scale of `1e-6`,
    affine SDEs with constant diffusion and no potential use an exact Gaussian
    transition, and other SDEs use Euler--Maruyama.

    Args:
        dynamics: Continuous-time model to discretize.
        discretizer_config: Explicit discretization config, or `None` for
            automatic routing.

    Returns:
        DynamicalModel: A discrete-time model with the selected interval
            transition.

    Raises:
        TypeError: If `dynamics` is already discrete-time or the config is not
            compatible with its continuous state evolution.
    """
    if not dynamics.continuous_time:
        raise TypeError(
            "discretize_dynamics requires a continuous-time DynamicalModel; "
            "got a discrete-time model."
        )
    return DynamicalModel(
        initial_condition=dynamics.initial_condition,
        state_evolution=discretize_state_evolution(
            dynamics.state_evolution,
            discretizer_config,
        ),
        observation_model=dynamics.observation_model,
        control_model=dynamics.control_model,
        control_dim=dynamics.control_dim,
        t0=dynamics.t0,
        observation_control_alignment=dynamics.observation_control_alignment,
    )


class Discretizer(ObjectInterpretation, HandlesSelf):
    r"""Performs discretization of a continuous-time state evolution, converting it to a discrete-time state evolution.

    A `Discretizer` interpretation should be used inside an inference or simulation context. The outside inference/simulation
    context may then use the resulting `DiscreteTimeStateEvolution`:

    ```python
    from dynestyx import Discretizer, Filter
    from dynestyx.configs import EnKFConfig, MeanTrajectoryLinearizationConfig

    with Filter(EnKFConfig()):
        with Discretizer(MeanTrajectoryLinearizationConfig()):
            model(...)
    ```

    When no config is provided, ODE models use their numerical flow with a
    transition jitter scale of `1e-6`. Affine SDEs with constant diffusion and
    no potential use an exact Gaussian transition, and other SDEs use
    Euler--Maruyama.

    Attributes:
        discretizer_config: Explicit discretization config, or `None` for
            automatic routing.
    """

    def __init__(
        self,
        discretizer_config: BaseDiscretizerConfig | None = None,
    ):
        super().__init__()
        if discretizer_config is not None and not isinstance(
            discretizer_config, BaseDiscretizerConfig
        ):
            raise TypeError(
                "discretizer_config must be a BaseDiscretizerConfig or None, "
                f"got {type(discretizer_config).__name__}."
            )
        self.discretizer_config = discretizer_config

    @implements(_dynestyx_stack_kind)
    def _stack_kind(self, **kwargs):
        return [_DynestyxStackKind.DISCRETIZER, *fwd()]

    @implements(_condition_intp)
    def _sample_ds(
        self,
        name: str,
        dynamics: DynamicalModel,
        *,
        plate_shapes=(),
        obs_times: Real[Array, "*obs_time_plate obs_time"] | None = None,
        obs_values: Real[Array, "*obs_value_plate obs_time observation_dim"]
        | Real[Array, "*obs_value_plate obs_time"]
        | None = None,
        ctrl_times: Real[Array, "*ctrl_time_plate ctrl_time"] | None = None,
        ctrl_values: Real[Array, "*ctrl_value_plate ctrl_time control_dim"]
        | Real[Array, "*ctrl_value_plate ctrl_time"]
        | None = None,
        **kwargs,
    ) -> Any:
        if isinstance(
            dynamics.state_evolution,
            (
                DeterministicContinuousTimeStateEvolution,
                StochasticContinuousTimeStateEvolution,
            ),
        ):
            dynamics = discretize_dynamics(
                dynamics,
                self.discretizer_config,
            )
        return fwd(
            name,
            dynamics,
            plate_shapes=plate_shapes,
            obs_times=obs_times,
            obs_values=obs_values,
            ctrl_times=ctrl_times,
            ctrl_values=ctrl_values,
            **kwargs,
        )


__all__ = [
    "BaseDiscretizerConfig",
    "DiffraxSampleConfig",
    "Discretizer",
    "DiscretizerConfig",
    "EMScanSampleConfig",
    "EulerMaruyamaConfig",
    "ExactAffineConfig",
    "LocalLinearizationConfig",
    "MeanTrajectoryLinearizationConfig",
    "ODEFlowConfig",
    "discretize_dynamics",
    "discretize_state_evolution",
]
