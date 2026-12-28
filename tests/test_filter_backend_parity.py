"""Regression tests for backend forecast, key, and resampling conventions."""

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pytest
from cd_dynamax import ContDiscreteNonlinearGaussianSSM
from cd_dynamax.dynamax.linear_gaussian_ssm.inference import PosteriorGSSMFiltered
from cd_dynamax.src.continuous_discrete_nonlinear_ssm.models import (
    PosteriorCDNLSSMFiltered,
)

import dynestyx as dsx
from dynestyx import configs
from dynestyx.inference.filter_interface import step_inputs
from dynestyx.inference.filter_types import FilterOutputs
from dynestyx.inference.integrations.cd_dynamax import continuous, discrete
from dynestyx.inference.integrations.cd_dynamax.utils import dsx_to_cd_dynamax
from dynestyx.inference.integrations.cuthbert import discrete as cuthbert

TIMES = jnp.array([0.0, 0.1, 0.25, 0.3])
OBSERVATIONS = jnp.array([[0.1], [-0.5], [0.6], [0.3]])
CONTROLS = jnp.array([[0.2], [-0.3], [0.4], [-0.5]])
KEY = jax.random.PRNGKey(42)


def filter_states(model, config):
    with dsx.Filter(config):
        result = dsx.condition(
            "x",
            model,
            obs_times=TIMES,
            obs_values=OBSERVATIONS,
            ctrl_times=TIMES,
            ctrl_values=CONTROLS,
        )
    return result.states


class CustomUKF(configs.PredictUpdateFilterConfig):
    def build_filter(self, model):
        return configs.UKFConfig().build_filter(model)

    def gather_outputs(self, prior, filtered):
        return FilterOutputs(filtered.marginal_loglik, states=filtered)


@pytest.mark.parametrize(
    "config", [configs.EKFConfig(filter_source="cd_dynamax"), CustomUKF()]
)
def test_discrete_forecasts_include_the_terminal_step(config):
    model = dsx.LTI_discrete(
        A=0.9 * jnp.eye(1),
        Q=0.1 * jnp.eye(1),
        H=jnp.eye(1),
        R=0.2 * jnp.eye(1),
        B=jnp.eye(1),
    )
    posterior = filter_states(model, config)
    assert isinstance(posterior, PosteriorGSSMFiltered)
    assert (
        posterior.filtered_means is not None
        and posterior.filtered_covariances is not None
    )
    np.testing.assert_allclose(
        posterior.predicted_means, 0.9 * posterior.filtered_means + CONTROLS, atol=2e-6
    )
    np.testing.assert_allclose(
        posterior.predicted_covariances,
        0.9**2 * posterior.filtered_covariances + 0.1,
        atol=2e-6,
    )


def test_cd_enkf_preserves_seeded_forecast_and_analysis_schedule():
    model = dsx.LTI_continuous(
        A=-jnp.eye(1),
        L=0.2 * jnp.eye(1),
        H=jnp.eye(1),
        R=0.2 * jnp.eye(1),
        B=jnp.eye(1),
    )
    config = configs.ContinuousTimeEnKFConfig(n_particles=8, crn_seed=KEY)
    backend = ContDiscreteNonlinearGaussianSSM(1, 1, 1)
    params, _ = dsx_to_cd_dynamax(model, cd_model=backend)
    expected = backend.filter(
        params,
        emissions=OBSERVATIONS,
        t_emissions=TIMES[:, None],
        inputs=CONTROLS,
        filter_type="EnKF",
        enkf_N_particles=config.n_particles,
        enkf_inflation_delta=config.inflation_delta,
        key=KEY,
        filter_state_order=config.filter_state_order,
        diffeqsolve_dt0=config.diffeqsolve_dt0,
        diffeqsolve_max_steps=config.diffeqsolve_max_steps,
        output_fields=[
            "marginal_loglik",
            "filtered_means",
            "filtered_covariances",
            "y_pred_mean",
            "y_pred_cov",
            "y_obs_pred_mean",
            "y_obs_pred_cov",
            "y_ens_pred",
            "y_obs_ens_pred",
        ],
    )
    actual = filter_states(model, config)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-4),
        actual,
        expected,
    )


def test_cd_particle_history_retains_weights_before_resampling():
    model = dsx.LTI_continuous(
        A=-jnp.eye(1),
        L=0.2 * jnp.eye(1),
        H=jnp.eye(1),
        R=0.2 * jnp.eye(1),
    )
    config = configs.ContinuousTimeDPFConfig(
        n_particles=8, ess_threshold_ratio=1.0, crn_seed=KEY
    )
    with dsx.Filter(config):
        result = dsx.condition(
            "x", model, obs_times=TIMES[:1], obs_values=OBSERVATIONS[:1]
        )
    posterior = result.states
    assert isinstance(posterior, PosteriorCDNLSSMFiltered)
    assert posterior.particles is not None
    assert posterior.log_weights is not None
    observation_loglik = (
        -0.5 * (OBSERVATIONS[0, 0] - posterior.particles[0, :, 0]) ** 2 / 0.2
    )
    np.testing.assert_allclose(
        posterior.log_weights[0], jax.nn.log_softmax(observation_loglik), atol=2e-6
    )


@dataclass(frozen=True)
class CDOnlyKF(configs.KFConfig):
    filter_source: Literal["cd_dynamax"] = "cd_dynamax"


@pytest.mark.parametrize(
    ("config", "source"),
    [
        (configs.KFConfig, "typo"),
        (CDOnlyKF, "cuthbert"),
        (configs.EKFConfig, "dynestyx"),
        (configs.UKFConfig, "cuthbert"),
        (configs.EnKFConfig, "cd_dynamax"),
        (configs.PFConfig, "cd_dynamax"),
        (configs.ContinuousTimeEKFConfig, "cuthbert"),
        (configs.HMMConfig, "cuthbert"),
    ],
)
def test_reject_unsupported_filter_source(config, source, monkeypatch):
    # Exercise config validation without the test suite's optional type checker.
    monkeypatch.setattr(jaxtyping.config, "jaxtyping_disable", True)
    with pytest.raises(ValueError, match="filter_source"):
        config(filter_source=source)


def test_control_alignment_for_filter_and_smoother():
    model = dsx.LTI_discrete(
        A=jnp.eye(1), Q=jnp.eye(1), H=jnp.eye(1), R=jnp.eye(1), B=jnp.eye(1)
    )
    times, ys = TIMES[::2], OBSERVATIONS[::2]

    def align(controls):
        inputs = step_inputs(model, times, ys, TIMES, controls)
        _, smoother = discrete._prepare_inputs(model, ys, times, TIMES, controls)
        return inputs.u, inputs.u_prev, smoother

    grids = jnp.stack([CONTROLS, -CONTROLS])
    current, previous, smoother = jax.vmap(align)(grids)
    np.testing.assert_array_equal(current, grids[:, ::2])
    np.testing.assert_array_equal(previous, grids[:, [0, 0]])
    np.testing.assert_array_equal(smoother, current)
    with pytest.raises(ValueError, match="requires a control"):
        step_inputs(model, times, ys, TIMES[:1], CONTROLS[:1])


@pytest.mark.parametrize(
    "compute, run, config",
    [
        (
            continuous.compute_continuous_filter,
            continuous.run_continuous_filter,
            configs.ContinuousTimeKFConfig(),
        ),
        # Legacy entry points selected their own backend regardless of the config default.
        (
            cuthbert.compute_cuthbert_filter,
            cuthbert.run_discrete_filter,
            configs.KFConfig(),
        ),
        (
            discrete.compute_cd_dynamax_discrete_filter,
            discrete.run_discrete_filter,
            configs.KFConfig(filter_source="cuthbert"),
        ),
    ],
)
def test_deprecated_filter_adapters(compute, run, config):
    eye = jnp.eye(1)
    model = (
        dsx.LTI_continuous(A=-eye, L=eye, H=eye, R=eye)
        if isinstance(config, configs.ContinuousTimeKFConfig)
        else dsx.LTI_discrete(A=eye, Q=eye, H=eye, R=eye)
    )
    with pytest.warns(DeprecationWarning, match="filter_history") as caught:
        result = compute(model, config, obs_times=TIMES, obs_values=OBSERVATIONS)
        ll, states, dists = run(
            "x", model, config, obs_times=TIMES, obs_values=OBSERVATIONS
        )
    assert [str(w.message).split()[0] for w in caught] == [
        compute.__name__,
        run.__name__,
    ]
    expected_ll, expected = (
        result
        if compute is cuthbert.compute_cuthbert_filter
        else (result.marginal_loglik, result)
    )
    np.testing.assert_allclose(ll, expected_ll)
    assert jax.tree.all(jax.tree.map(jnp.allclose, states, expected))
    assert len(dists) == len(TIMES)
