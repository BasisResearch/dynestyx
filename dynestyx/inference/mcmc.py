from collections.abc import Callable
from time import perf_counter

import jax
import jax.numpy as jnp
from numpyro.infer import HMC, MCMC, NUTS

from dynestyx.configs.mcmc import (
    AdaptiveMetropolisConfig,
    AdaptiveMWGConfig,
    BaseMCMCConfig,
    HMCConfig,
    MALAConfig,
    NUTSConfig,
    SGLDConfig,
)
from dynestyx.inference.integrations.blackjax import (
    run_blackjax_mcmc_with_diagnostics,
)


class MCMCInference:
    """Provides a high-level interface for MCMC inference, consistent between NumPyro and BlackJAX backends.

    Supply arguments to `run` according to your model's signature.

    Attributes:
        mcmc_config: Sampler configuration dataclass (`NUTSConfig`,
            `HMCConfig`, `AdaptiveMetropolisConfig`, `AdaptiveMWGConfig`, `SGLDConfig`, or
            `MALAConfig`).
        model: Callable probabilistic model.
    """

    def __init__(self, mcmc_config: BaseMCMCConfig, model: Callable):
        self.mcmc_config = mcmc_config
        self.model = model
        self._diagnostics: dict[str, jax.Array] | None = None

    def get_diagnostics(self) -> dict[str, jax.Array]:
        """Return compact diagnostics from the most recent successful run.

        NUTS reports ``mean_acceptance_rate`` and ``num_divergences`` per
        chain. Adaptive MWG reports ``mean_acceptance_rate`` and
        ``final_proposal_scale`` per chain and unconstrained coordinate.
        Joint Adaptive Metropolis reports observed ``mean_acceptance_rate``
        and ``final_global_scale`` per chain, plus ``final_proposal_covariance``
        with shape ``(num_chains, d, d)`` in unconstrained coordinates. Adaptive
        sampler acceptance rates exclude warmup; the joint covariance includes
        the global multiplier and numerical diagonal regularization.

        Raises:
            RuntimeError: If inference has not completed successfully.
        """
        if self._diagnostics is None:
            raise RuntimeError("No MCMC diagnostics are available; call run() first")
        return self._diagnostics.copy()

    def run(
        self,
        /,
        rng_key: jnp.ndarray,
        *model_args,
        **model_kwargs,
    ) -> dict:
        """Run inference and return posterior samples.

        Args:
            rng_key: JAX PRNG key.
            *model_args: Positional arguments passed to `model`.
            **model_kwargs: Keyword arguments passed to `model` by name.
                With the NumPyro backend, `MCMC.run` options such as
                `init_params` and `extra_fields` configure the sampler.

        Returns:
            Dict-like pytree of posterior samples.
        """

        self._diagnostics = None
        if self.mcmc_config.mcmc_source == "numpyro":
            samples, diagnostics = _numpyro_mcmc(
                self.mcmc_config, rng_key, self.model, *model_args, **model_kwargs
            )
        elif self.mcmc_config.mcmc_source == "blackjax":
            samples, diagnostics = _blackjax_mcmc(
                self.mcmc_config, rng_key, self.model, *model_args, **model_kwargs
            )
        else:
            raise ValueError(f"Invalid MCMC source: {self.mcmc_config.mcmc_source}")
        self._diagnostics = diagnostics
        return samples


def _numpyro_mcmc(
    mcmc_config: BaseMCMCConfig,
    rng_key: jnp.ndarray,
    model: Callable,
    /,
    *model_args,
    **model_kwargs,
) -> tuple[dict, dict[str, jax.Array]]:
    """Run NumPyro MCMC and return samples plus compact diagnostics."""
    if isinstance(mcmc_config, NUTSConfig):
        mcmc = MCMC(
            NUTS(
                model,
                init_strategy=mcmc_config.init_strategy,
                target_accept_prob=mcmc_config.target_acceptance_rate,
                forward_mode_differentiation=mcmc_config.forward_mode_differentiation,
            ),
            num_warmup=mcmc_config.num_warmup,
            num_samples=mcmc_config.num_samples,
            num_chains=mcmc_config.num_chains,
            progress_bar=mcmc_config.verbose,
        )
        model_kwargs["extra_fields"] = (
            *model_kwargs.get("extra_fields", ()),
            "accept_prob",
            "diverging",
        )
    elif isinstance(mcmc_config, HMCConfig):
        mcmc = MCMC(
            HMC(
                model,
                step_size=mcmc_config.step_size,
                num_steps=mcmc_config.num_steps,
                adapt_step_size=mcmc_config.adapt,
                adapt_mass_matrix=mcmc_config.adapt,
                forward_mode_differentiation=mcmc_config.forward_mode_differentiation,
                init_strategy=mcmc_config.init_strategy,
            ),
            num_warmup=mcmc_config.num_warmup,
            num_samples=mcmc_config.num_samples,
            num_chains=mcmc_config.num_chains,
            progress_bar=mcmc_config.verbose,
        )
    else:
        raise ValueError(f"Invalid MCMC config: {mcmc_config}")
    if mcmc_config.verbose:
        print(
            "NumPyro: sampling and collecting results (including warmup).",
            flush=True,
        )
        started_at = perf_counter()
    else:
        started_at = None
    try:
        mcmc.run(rng_key, *model_args, **model_kwargs)
    except (TypeError, ValueError) as error:
        _add_diffrax_adjoint_hint(error, mcmc_config.forward_mode_differentiation)
        raise
    diagnostics = {}
    if isinstance(mcmc_config, NUTSConfig):
        extra_fields = mcmc.get_extra_fields(group_by_chain=True)
        diagnostics = {
            "mean_acceptance_rate": jnp.mean(extra_fields["accept_prob"], axis=1),
            "num_divergences": jnp.sum(extra_fields["diverging"], axis=1),
        }
    samples = mcmc.get_samples()
    if started_at is not None:
        jax.block_until_ready((samples, diagnostics))
        print(
            f"NumPyro: sampling and collection took {perf_counter() - started_at:.2f} s.",
            flush=True,
        )
    return samples, diagnostics


def _add_diffrax_adjoint_hint(
    error: TypeError | ValueError, forward_mode: bool
) -> None:
    message = str(error)
    if forward_mode:
        if not (
            isinstance(error, TypeError)
            and "can't apply forward-mode autodiff (jvp) to a custom_vjp" in message
        ):
            return
    elif not (
        isinstance(error, ValueError)
        and "Reverse-mode differentiation does not work for lax.while_loop" in message
    ):
        return

    error.add_note(
        f"NumPyro MCMC is running with forward_mode_differentiation={forward_mode}. "
        "If your model differentiates through a Diffrax solve, check the solver's "
        "adjoint setting.\n"
        "  - True selects forward mode. Use diffrax.ForwardMode().\n"
        "  - False selects reverse mode. Use diffrax.RecursiveCheckpointAdjoint() "
        "(the Diffrax default).\n"
        "  - diffrax.DirectAdjoint() supports both modes and can be substantially "
        "slower.\n"
        "For ODEFlowConfig (ODEs), set simulator_config.adjoint. "
        "For DiffraxSampleConfig (SDEs), set sde_solver.adjoint."
    )


def _blackjax_mcmc(
    mcmc_config: BaseMCMCConfig,
    rng_key: jnp.ndarray,
    model: Callable,
    /,
    *model_args,
    **model_kwargs,
) -> tuple[dict, dict[str, jax.Array]]:
    """Run BlackJAX inference via the BlackJAX integration module."""
    if not isinstance(
        mcmc_config,
        NUTSConfig
        | HMCConfig
        | AdaptiveMWGConfig
        | AdaptiveMetropolisConfig
        | SGLDConfig
        | MALAConfig,
    ):
        raise ValueError(f"Invalid MCMC config: {mcmc_config}")
    return run_blackjax_mcmc_with_diagnostics(
        mcmc_config, rng_key, model, *model_args, **model_kwargs
    )
