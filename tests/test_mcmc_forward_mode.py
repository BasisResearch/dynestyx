import diffrax as dfx
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest

import dynestyx as dsx
from dynestyx.configs import (
    HMCConfig,
    NUTSConfig,
    ODESimulatorConfig,
    SDESimulatorConfig,
)
from dynestyx.discretizers import (
    DiffraxSampleConfig,
    ODEFlowConfig,
    discretize_state_evolution,
)
from dynestyx.inference.mcmc import MCMCInference
from tests.test_utils import assert_finite


@pytest.mark.parametrize("config_type", [HMCConfig, NUTSConfig])
@pytest.mark.parametrize("discretizer_type", [ODEFlowConfig, DiffraxSampleConfig])
@pytest.mark.parametrize(
    "adjoint_type", [dfx.RecursiveCheckpointAdjoint, dfx.ForwardMode, dfx.DirectAdjoint]
)
@pytest.mark.parametrize("forward_mode", [False, True])
def test_numpyro_mcmc_diffrax_adjoint(
    config_type, discretizer_type, adjoint_type, forward_mode
):
    adjoint = adjoint_type()
    if discretizer_type is ODEFlowConfig:
        discretizer = ODEFlowConfig(
            simulator_config=ODESimulatorConfig(adjoint=adjoint, dt0=0.05, max_steps=8)
        )
        diffusion = None
    else:
        discretizer = DiffraxSampleConfig(
            sde_solver=SDESimulatorConfig(
                source="diffrax",
                solver=dfx.Euler(),
                adjoint=adjoint,
                dt0=0.05,
                max_steps=8,
            )
        )
        diffusion = dsx.ScalarDiffusion(0.2, bm_dim=1)

    def model():
        rate = numpyro.sample("rate", dist.Normal(0.0, 1.0))
        dynamics = dsx.DynamicalModel(
            initial_condition=dist.MultivariateNormal(jnp.ones(1), 0.1 * jnp.eye(1)),
            state_evolution=dsx.ContinuousTimeStateEvolution(
                drift=lambda x, u, t: rate * x,
                diffusion=diffusion,
            ),
            observation_model=dsx.LinearGaussianObservation(
                H=jnp.eye(1), R=0.25 * jnp.eye(1)
            ),
        )
        evolution = discretize_state_evolution(dynamics.state_evolution, discretizer)
        transition = evolution(jnp.ones(1), None, 0.0, 0.1)
        # A fixed key makes the sampled SDE transition deterministic across
        # likelihood evaluations while still differentiating through the solve.
        endpoint = transition.sample(jr.PRNGKey(2))
        numpyro.sample(
            "obs", dynamics.observation_model(endpoint, None, 0.1), obs=jnp.array([0.8])
        )

    config = config_type(
        num_warmup=3,
        num_samples=2,
        num_chains=1,
        mcmc_source="numpyro",
        verbose=False,
        forward_mode_differentiation=forward_mode,
    )
    inference = MCMCInference(config, model)
    if forward_mode and adjoint_type is dfx.RecursiveCheckpointAdjoint:
        expected_error = TypeError
        expected_message = "custom_vjp"
    elif not forward_mode and adjoint_type is dfx.ForwardMode:
        expected_error = ValueError
        expected_message = "Reverse-mode differentiation"
    else:
        samples = inference.run(jr.PRNGKey(1))
        assert_finite(samples["rate"], (2,))
        return

    with pytest.raises(expected_error, match=expected_message) as raised:
        inference.run(jr.PRNGKey(1))
    (hint,) = [
        note
        for note in raised.value.__notes__
        if note.startswith("NumPyro MCMC is running with forward_mode_differentiation=")
    ]
    assert f"forward_mode_differentiation={forward_mode}" in hint
    assert "True selects forward mode. Use diffrax.ForwardMode()" in hint
    assert (
        "False selects reverse mode. Use diffrax.RecursiveCheckpointAdjoint()" in hint
    )
    assert "diffrax.DirectAdjoint() supports both modes" in hint
    assert "simulator_config.adjoint" in hint
    assert "sde_solver.adjoint" in hint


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
