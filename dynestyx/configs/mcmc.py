import dataclasses
import math
from collections.abc import Callable
from typing import ClassVar, Literal

import jax.numpy as jnp
from jax.typing import ArrayLike
from numpyro.infer.initialization import init_to_sample

MCMCSource = Literal["numpyro", "blackjax"]


@dataclasses.dataclass
class BaseMCMCConfig:
    """Shared configuration options inherited by all MCMC configs.

    You do not instantiate this class directly; use one of the concrete
    subclasses (`NUTSConfig`, `HMCConfig`, `AdaptiveMWGConfig`, `AdaptiveMetropolisConfig`,
    `SGLDConfig`, `MALAConfig`, `AdjustedMCLMCDynamicConfig`).

    Attributes:
        num_samples (int): Number of post-warmup samples to return.
        num_warmup (int): Number of warmup/burn-in transitions.
        num_chains (int): Number of Markov chains to run in parallel.
        mcmc_source (MCMCSource): Backend library used for inference.
            Supported values are `"numpyro"` and `"blackjax"`.
        init_strategy (callable): NumPyro initialization strategy used when
            constructing unconstrained initial parameters.
        postprocess_batch_size (int): Maximum number of posterior draws
            BlackJAX postprocesses together within a chain. Must be positive.
        verbose (bool): Report phase timings and show the NumPyro progress bar.
            Defaults to True.
    """

    _requires_gradients: ClassVar[bool] = True

    num_samples: int
    num_warmup: int
    num_chains: int
    mcmc_source: MCMCSource
    init_strategy: Callable = init_to_sample
    postprocess_batch_size: int = dataclasses.field(default=128, kw_only=True)
    verbose: bool = dataclasses.field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.postprocess_batch_size, int)
            or self.postprocess_batch_size < 1
        ):
            raise ValueError("postprocess_batch_size must be a positive integer")


@dataclasses.dataclass
class _BaseHamiltonianConfig(BaseMCMCConfig):
    forward_mode_differentiation: bool = dataclasses.field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.forward_mode_differentiation and self.mcmc_source == "blackjax":
            raise ValueError(
                "forward_mode_differentiation=True requires mcmc_source='numpyro'"
            )


@dataclasses.dataclass
class HMCConfig(_BaseHamiltonianConfig):
    """Hamiltonian Monte Carlo (HMC) configuration.

    Attributes:
        step_size (float): Integrator step size used by the leapfrog solver.
            Ignored when ``adapt=True`` (step size is tuned during warmup).
        num_steps (int): Number of leapfrog steps per HMC proposal.
        adapt (bool): Whether to tune step size and mass matrix during warmup.
            Defaults to ``True``. Set to ``False`` to use a fixed ``step_size``
            and identity mass matrix (useful when warmup is expensive or the
            step size is known in advance).
        forward_mode_differentiation (bool): Use forward-mode derivatives during
            initialization and sampling, for example with dynamic JAX loops.
            Defaults to False (reverse mode). True requires the NumPyro backend.
    """

    step_size: float = 1e-2
    num_steps: int = 10
    adapt: bool = True


@dataclasses.dataclass
class NUTSConfig(_BaseHamiltonianConfig):
    """No-U-Turn Sampler (NUTS) configuration.

    Attributes:
        target_acceptance_rate (float): Target acceptance probability used
            during warmup. Must lie strictly between zero and one.
        forward_mode_differentiation (bool): Use forward-mode derivatives during
            initialization and sampling, for example with dynamic JAX loops.
            Defaults to False (reverse mode). True requires the NumPyro backend.
    """

    target_acceptance_rate: float = 0.8

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 < self.target_acceptance_rate < 1.0:
            raise ValueError("target_acceptance_rate must be between 0 and 1")


@dataclasses.dataclass
class _BaseAdaptiveRandomWalkConfig(BaseMCMCConfig):
    """Shared options and validation for adaptive random-walk samplers."""

    _requires_gradients: ClassVar[bool] = False

    mcmc_source: MCMCSource = "blackjax"
    initial_proposal_scale: ArrayLike = 1.0
    target_acceptance_rate: float = 0.44
    adaptation_rate: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mcmc_source != "blackjax":
            raise ValueError(
                f"{type(self).__name__} only supports mcmc_source='blackjax'"
            )
        if not 0.0 < self.target_acceptance_rate < 1.0:
            raise ValueError("target_acceptance_rate must be between 0 and 1")

        if self.adaptation_rate <= 0.0:
            raise ValueError("adaptation_rate must be positive")

        proposal_scale = jnp.asarray(self.initial_proposal_scale)
        if proposal_scale.ndim > 1:
            raise ValueError("initial_proposal_scale must be a scalar or 1D array")
        if proposal_scale.size == 0 or not jnp.all(jnp.isfinite(proposal_scale)):
            raise ValueError("initial_proposal_scale must contain finite values")
        if jnp.any(proposal_scale <= 0.0):
            raise ValueError("initial_proposal_scale must be positive")


@dataclasses.dataclass
class AdaptiveMWGConfig(_BaseAdaptiveRandomWalkConfig):
    """Adaptive random-walk Metropolis-within-Gibbs configuration.

    One transition updates each flattened unconstrained coordinate in order.
    Each coordinate update uses a one-dimensional Gaussian random-walk proposal
    that is accepted or rejected before the next coordinate is visited; the
    sampler does not make a single joint multivariate-normal proposal. Proposal
    scales adapt during warmup toward the requested acceptance rate and remain
    fixed while retained samples are generated.

    This sampler is currently implemented by the BlackJAX integration only.

    Attributes:
        initial_proposal_scale (ArrayLike): Positive scalar proposal scale, or
            one positive scale per flattened unconstrained coordinate.
        target_acceptance_rate (float): Shared target acceptance rate applied
            to each coordinate update.
        adaptation_rate (float): Exponent in the diminishing adaptation step
            ``n_iter ** -adaptation_rate``.
        max_adaptation (float): Maximum change to a log proposal scale in one
            warmup transition.
    """

    max_adaptation: float = 0.01

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_adaptation <= 0.0:
            raise ValueError("max_adaptation must be positive")


@dataclasses.dataclass
class AdaptiveMetropolisConfig(_BaseAdaptiveRandomWalkConfig):
    """Joint adaptive Gaussian random-walk Metropolis configuration.

    Each transition proposes the entire flattened unconstrained parameter
    vector at once. The running mean, full covariance, and global covariance
    multiplier adapt during warmup using Andrieu & Thoms (2008), Algorithm 4,
    and remain frozen during sampling. The current log-density estimate is
    cached across rejections, supporting pseudo-marginal inference when the
    likelihood estimator is nonnegative and unbiased.

    This sampler supports only BlackJAX.

    Attributes:
        initial_proposal_scale (ArrayLike): Positive finite scalar or vector
            of initial scales for the flattened unconstrained coordinates.
            The initial covariance is ``diag(scale ** 2)`` and the initial
            global multiplier is ``2.38 ** 2 / d`` for dimension ``d``.
        target_acceptance_rate (float): Target joint acceptance probability.
        adaptation_rate (float): Exponent in the Robbins-Monro gain
            ``initial_gain * (iteration + 1) ** -adaptation_rate``,
            in ``(0.5, 1]``.
        initial_gain (float): First warmup gain, finite and in ``(0, 1]``.
            Defaults to ``2 ** -0.6``, retaining some initial covariance.
    """

    initial_proposal_scale: ArrayLike = 0.02
    target_acceptance_rate: float = 0.234
    adaptation_rate: float = 0.6
    initial_gain: float = 2**-0.6

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.adaptation_rate) or not (
            0.5 < self.adaptation_rate <= 1.0
        ):
            raise ValueError("adaptation_rate must be finite and in (0.5, 1]")
        if not math.isfinite(self.initial_gain) or not (0.0 < self.initial_gain <= 1.0):
            raise ValueError("initial_gain must be finite and in (0, 1]")


@dataclasses.dataclass
class SGLDConfig(BaseMCMCConfig):
    r"""Stochastic Gradient Langevin Dynamics (SGLD) configuration.

    SGLD performs first-order Langevin updates using noisy gradients and
    injected Gaussian noise. In this implementation, gradients are computed
    on the full dataset (no minibatching), so the method behaves as
    full-batch Langevin dynamics with an annealed step schedule.

    Attributes:
        step_size (float): Base learning rate used in the SGLD schedule.
            This should generally be small.
        schedule_power (float): Power in the polynomial decay schedule
            \(\epsilon_t = \text{step_size} \cdot t^{-\text{schedule_power}}\).
            Values in `(0.5, 1.0]` are common for asymptotic convergence.
    """

    step_size: float = 1e-4
    schedule_power: float = 0.55


@dataclasses.dataclass
class MALAConfig(BaseMCMCConfig):
    """Metropolis-Adjusted Langevin Algorithm (MALA) configuration.

    Attributes:
        step_size (float): Proposal step size used by `blackjax.mala`.
    """

    step_size: float = 1e-2


@dataclasses.dataclass
class AdjustedMCLMCDynamicConfig(BaseMCMCConfig):
    """Dynamic adjusted MCLMC (MHMCHMC) configuration.

    This maps to `blackjax.adjusted_mclmc_dynamic(...)` and uses its
    top-level API arguments.

    Attributes:
        step_size (float): Integrator step size.
        L_proposal_factor (float): Proposal length scaling factor.
        divergence_threshold (float): Energy-difference threshold used to flag
            divergences.
        integration_steps_min (int): Minimum random integration steps per
            proposal.
        integration_steps_max (int): Exclusive upper bound for random
            integration steps per proposal.
    """

    step_size: float = 1e-2
    L_proposal_factor: float = float("inf")
    divergence_threshold: float = 1000.0
    integration_steps_min: int = 1
    integration_steps_max: int = 10
