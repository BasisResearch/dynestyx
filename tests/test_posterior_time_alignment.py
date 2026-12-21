"""Posterior predictions must advance from the time of the conditioning state."""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, trace

import dynestyx as dsx
from dynestyx.configs.filters import HMMConfig, PFConfig
from dynestyx.configs.smoother import PFSmootherConfig

skipped_transition = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Future-only discrete simulation repeats the posterior state instead of taking the first transition.",
)
future_only = pytest.param(2, marks=skipped_transition, id="future-only")


@pytest.mark.parametrize("start", [0, 1, future_only])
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


@pytest.mark.parametrize("start", [1, future_only])
@pytest.mark.parametrize("smooth", [False, True], ids=["filter", "smoother"])
@pytest.mark.parametrize(
    "controlled", [False, True], ids=["uncontrolled", "controlled"]
)
def test_deterministic_forecast(start, smooth, controlled):
    def step(x, u, t_now, t_next):
        return dist.Delta(x + 1.0 + (u if controlled else 0.0), event_dim=1)

    dynamics = dsx.DynamicalModel(
        control_dim=int(controlled),
        initial_condition=dist.Delta(jnp.zeros(1), event_dim=1),
        state_evolution=step,
        observation_model=lambda x, u, t: dist.Normal(x, 1.0).to_event(1),
    )
    # Every particle follows the same deterministic path.
    if smooth:
        handler = dsx.Smoother(
            smoother_config=PFSmootherConfig(filter_source="cuthbert", n_particles=2)
        )
    else:
        handler = dsx.Filter(
            filter_config=PFConfig(filter_source="cuthbert", n_particles=2)
        )
    with trace() as tr, seed(rng_seed=0), dsx.DiscreteTimeSimulator(), handler:
        dsx.sample(
            "f",
            dynamics,
            obs_times=jnp.arange(2.0),
            obs_values=jnp.arange(2.0)[:, None],
            predict_times=jnp.arange(4.0)[start:],
            ctrl_times=jnp.arange(4.0) if controlled else None,
            ctrl_values=jnp.array([[0.0], [5.0], [0.0], [0.0]]) if controlled else None,
        )
    expected = [0, 1, 7, 8] if controlled else [0, 1, 2, 3]
    np.testing.assert_array_equal(
        tr["f_predicted_states"]["value"].ravel(), expected[start:]
    )


@skipped_transition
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
