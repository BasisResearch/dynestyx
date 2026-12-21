import dataclasses

import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest

from dynestyx.configs.mcmc import MALAConfig, SGLDConfig
from dynestyx.inference.mcmc import MCMCInference


@pytest.mark.parametrize("config_class", [MALAConfig, SGLDConfig])
def test_postprocess_batch_size_preserves_samples(config_class):
    def model():
        scale = numpyro.sample("scale", dist.LogNormal(0.0, 1.0))
        numpyro.deterministic("scaled", scale * jnp.array([1.0, 2.0]))

    config = config_class(
        num_samples=5, num_warmup=3, num_chains=2, mcmc_source="blackjax"
    )
    key = jr.PRNGKey(0)
    expected = MCMCInference(config, model).run(key)
    batched_config = dataclasses.replace(config, postprocess_batch_size=2)
    samples = MCMCInference(batched_config, model).run(key)

    assert samples["scale"].shape == (2, 5)
    assert samples["scaled"].shape == (2, 5, 2)
    assert jnp.allclose(samples["scale"], expected["scale"])
    assert jnp.allclose(samples["scaled"], expected["scaled"])
