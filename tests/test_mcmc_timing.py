import re

import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest

from dynestyx.configs.mcmc import NUTSConfig, SGLDConfig
from dynestyx.inference.mcmc import MCMCInference


@pytest.mark.parametrize(
    ("backend", "config_class"),
    [("numpyro", NUTSConfig), ("blackjax", NUTSConfig), ("blackjax", SGLDConfig)],
)
def test_mcmc_timing_and_quiet_mode(backend, config_class, capsys):
    def model(*, multiplier):
        scale = numpyro.sample("scale", dist.LogNormal(0.0, 1.0))
        numpyro.deterministic("scaled", scale * multiplier)

    config = config_class(
        num_warmup=10, num_samples=4, num_chains=1, mcmc_source=backend
    )
    key = jr.key(0)
    inference = MCMCInference(config, model)
    samples = inference.run(key, multiplier=2.0)
    lines = capsys.readouterr().out.splitlines()

    elapsed = r"\d+\.\d{2} s\."
    if backend == "blackjax":
        sampling_start, sampling_end, postprocessing_start, postprocessing_end = lines
        phase = (
            "diagnostics and sample postprocessing"
            if config_class is NUTSConfig
            else "sample postprocessing"
        )
        assert (
            sampling_start
            == "BlackJAX: sampling (including initialization and warmup)."
        )
        assert re.fullmatch(rf"BlackJAX: sampling took {elapsed}", sampling_end)
        assert postprocessing_start == f"BlackJAX: starting {phase}."
        assert re.fullmatch(rf"BlackJAX: {phase} took {elapsed}", postprocessing_end)
    else:
        sampling_start, sampling_end = lines
        assert (
            sampling_start
            == "NumPyro: sampling and collecting results (including warmup)."
        )
        assert re.fullmatch(
            rf"NumPyro: sampling and collection took {elapsed}", sampling_end
        )

    quiet_inference = MCMCInference(config, model, verbose=False)
    quiet_samples = quiet_inference.run(key, multiplier=2.0)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert samples["scale"].size == config.num_samples
    assert jnp.allclose(samples["scaled"], 2 * samples["scale"])
    assert quiet_samples.keys() == samples.keys()
    for name in samples:
        assert jnp.allclose(quiet_samples[name], samples[name])

    diagnostics = inference.get_diagnostics()
    quiet_diagnostics = quiet_inference.get_diagnostics()
    assert quiet_diagnostics.keys() == diagnostics.keys()
    for name in diagnostics:
        assert jnp.allclose(quiet_diagnostics[name], diagnostics[name])
