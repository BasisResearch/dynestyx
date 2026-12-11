import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest

from dynestyx.configs import HMCConfig, NUTSConfig
from dynestyx.inference.mcmc import MCMCInference
from tests.test_utils import assert_finite


@pytest.mark.parametrize("config_type", [HMCConfig, NUTSConfig])
def test_numpyro_forward_mode_dynamic_loop(config_type):
    def model(steps):
        rate = numpyro.sample("rate", dist.Normal(0.0, 1.0))
        total = jax.lax.fori_loop(0, steps, lambda _, value: value + rate, 0.0)
        numpyro.factor("likelihood", -0.5 * total**2)

    config = config_type(
        num_warmup=3,
        num_samples=2,
        num_chains=1,
        mcmc_source="numpyro",
        forward_mode_differentiation=True,
    )
    samples = MCMCInference(config, model).run(jr.PRNGKey(1), jnp.array(3))
    assert_finite(samples["rate"], (2,))


@pytest.mark.parametrize("config_type", [HMCConfig, NUTSConfig])
def test_blackjax_rejects_forward_mode(config_type):
    with pytest.raises(
        ValueError,
        match="forward_mode_differentiation=True requires mcmc_source='numpyro'",
    ):
        config_type(
            num_warmup=3,
            num_samples=2,
            num_chains=1,
            mcmc_source="blackjax",
            forward_mode_differentiation=True,
        )
