"""Posterior predictions must advance from the time of the conditioning state."""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, trace

import dynestyx as dsx
from dynestyx.configs.filters import HMMConfig, KFConfig
from dynestyx.configs.smoother import KFSmootherConfig
from dynestyx.models.lti_dynamics import LTI_discrete
from tests.models import jumpy_controls_model


@pytest.mark.parametrize(
    "start",
    [
        0,
        1,
        pytest.param(
            2,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Future-only HMM rollout returns the filtered state before applying the flip.",
            ),
        ),
    ],
)
def test_alternating_hmm_forecast(start):
    transition = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    dynamics = dsx.DynamicalModel(
        control_dim=0,
        t0=0.0,
        initial_condition=dist.Categorical(probs=jnp.array([1.0, 0.0])),
        state_evolution=lambda x, u, t_now, t_next: dist.Categorical(
            probs=transition[x]
        ),
        observation_model=lambda x, u, t: dist.Normal(x, 1.0),
    )
    with (
        trace() as tr,
        seed(rng_seed=0),
        dsx.DiscreteTimeSimulator(),
        dsx.Filter(filter_config=HMMConfig()),
    ):
        dsx.sample(
            "f",
            dynamics,
            obs_times=jnp.arange(2.0),
            obs_values=jnp.array([0.0, 1.0]),
            predict_times=jnp.arange(4.0)[start:],
        )
    np.testing.assert_array_equal(
        tr["f_predicted_states"]["value"].ravel(), np.arange(start, 4) % 2
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Future-only filtering skips the transition driven by the final observed control.",
)
def test_final_observation_control_drives_first_forecast():
    def forecast(u1):
        with (
            trace() as tr,
            seed(rng_seed=0),
            dsx.DiscreteTimeSimulator(),
            dsx.Filter(filter_config=KFConfig(filter_source="cuthbert")),
        ):
            jumpy_controls_model(
                obs_times=jnp.arange(2.0),
                obs_values=jnp.array([[0.0], [100.0]]),
                predict_times=jnp.array([2.0, 3.0]),
                ctrl_times=jnp.arange(4.0),
                ctrl_values=jnp.array([[100.0], [u1], [100.0], [-100.0]]),
            )
        return tr["f_predicted_states"]["value"][0, 0, 0]

    np.testing.assert_allclose(forecast(100.0) - forecast(-100.0), 200.0, atol=1e-4)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The first forecast retains the smoothed mean and variance instead of drawing process noise.",
)
def test_smoother_first_forecast_includes_process_noise():
    # A=0 makes the first forecast exactly N(0, 4), independent of x_1 near 10.
    dynamics = LTI_discrete(
        A=jnp.zeros((1, 1)), Q=4.0 * jnp.eye(1), H=jnp.eye(1), R=0.01 * jnp.eye(1)
    )
    with (
        trace() as tr,
        seed(rng_seed=0),
        dsx.DiscreteTimeSimulator(n_simulations=512),
        dsx.Smoother(smoother_config=KFSmootherConfig(filter_source="cuthbert")),
    ):
        dsx.sample(
            "f",
            dynamics,
            obs_times=jnp.arange(2.0),
            obs_values=jnp.array([[0.0], [10.0]]),
            predict_times=jnp.array([2.0, 3.0]),
        )
    first = tr["f_predicted_states"]["value"][:, 0, 0]
    # The tolerance exceeds six standard errors under the predictive law.
    np.testing.assert_allclose([first.mean(), first.var()], [0.0, 4.0], atol=1.6)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Future-only discrete rollout repeats the terminal latent state instead of advancing it.",
)
def test_latent_path_forecast_advances_from_terminal_state():
    dynamics = dsx.DynamicalModel(
        control_dim=0,
        initial_condition=dist.Delta(jnp.zeros(1), event_dim=1),
        state_evolution=lambda x, u, t_now, t_next: dist.Delta(x + 1.0, event_dim=1),
        observation_model=lambda x, u, t: dist.Normal(x, 1.0).to_event(1),
    )
    with (
        trace() as tr,
        seed(rng_seed=0),
        dsx.DiscreteTimeSimulator(),
        dsx.LatentPathBuilder(),
    ):
        dsx.sample(
            "f",
            dynamics,
            obs_times=jnp.arange(2.0),
            obs_values=jnp.arange(2.0)[:, None],
            state_path_params=jnp.arange(2.0)[:, None],
            predict_times=jnp.array([2.0, 3.0]),
        )
    np.testing.assert_array_equal(tr["f_predicted_states"]["value"].ravel(), [2.0, 3.0])


@pytest.mark.parametrize(
    "controlled",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="ODE rollout drops the control active between the posterior and first prediction.",
            ),
        ),
    ],
)
def test_ode_integrates_from_posterior_time(controlled):
    dynamics = dsx.DynamicalModel(
        control_dim=int(controlled),
        initial_condition=dist.Normal(jnp.zeros(1), 1.0).to_event(1),
        state_evolution=dsx.ContinuousTimeStateEvolution(
            drift=lambda x, u, t: u if controlled else jnp.ones_like(x)
        ),
        observation_model=lambda x, u, t: dist.Normal(x, 1.0).to_event(1),
    )
    with trace() as tr, seed(rng_seed=0), dsx.ODESimulator(), dsx.LatentPathBuilder():
        dsx.sample(
            "f",
            dynamics,
            obs_times=jnp.arange(2.0),
            obs_values=jnp.arange(2.0)[:, None],
            state_path_params=jnp.zeros(1),
            predict_times=jnp.array([2.0, 3.0]),
            ctrl_times=jnp.arange(4.0) if controlled else None,
            ctrl_values=jnp.array([[1.0], [1.0], [0.0], [0.0]]) if controlled else None,
        )
    np.testing.assert_allclose(
        tr["f_predicted_states"]["value"].ravel(),
        [2.0, 2.0 if controlled else 3.0],
        atol=1e-3,
    )
