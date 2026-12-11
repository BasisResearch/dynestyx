"""Tests for Euler–Maruyama discretization and Discretizer wrapping."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, trace
from numpyro.infer import Predictive

import dynestyx as dsx
from dynestyx.configs.filters import EKFConfig
from dynestyx.discretizers import (
    Discretizer,
    EulerMaruyamaConfig,
    discretize_state_evolution,
)
from dynestyx.inference.filters import Filter
from dynestyx.models import (
    ContinuousTimeStateEvolution,
    DiagonalDiffusion,
    DiracIdentityObservation,
    DiscreteTimeStateEvolution,
    DynamicalModel,
    FullDiffusion,
    LinearGaussianStateEvolution,
    ScalarDiffusion,
)
from dynestyx.models.observations import LinearGaussianObservation
from dynestyx.solvers import euler_maruyama_loc_cov
from tests.models import continuous_time_stochastic_l63_model_dirac_obs
from tests.test_utils import assert_finite


def _ctse_1d_zero_drift_unit_diffusion() -> ContinuousTimeStateEvolution:
    cte = ContinuousTimeStateEvolution(
        drift=lambda x, u, t: jnp.zeros_like(x),
        diffusion=FullDiffusion(lambda x, u, t: jnp.ones((1, 1)), bm_dim=1),
    )
    dynamics = DynamicalModel(
        initial_condition=dist.MultivariateNormal(jnp.zeros(1), jnp.eye(1)),
        state_evolution=cte,
        observation_model=LinearGaussianObservation(
            H=jnp.array([[1.0]]),
            R=jnp.array([[1.0]]),
        ),
        control_dim=0,
    )
    assert isinstance(dynamics.state_evolution, ContinuousTimeStateEvolution)
    return dynamics.state_evolution


def _ctse_2d_zero_drift(diffusion_form: str) -> ContinuousTimeStateEvolution:
    if diffusion_form == "full":
        cte = ContinuousTimeStateEvolution(
            drift=lambda x, u, t: jnp.zeros_like(x),
            diffusion=FullDiffusion(jnp.eye(2), bm_dim=2),
        )
    elif diffusion_form == "diag":
        cte = ContinuousTimeStateEvolution(
            drift=lambda x, u, t: jnp.zeros_like(x),
            diffusion=DiagonalDiffusion(jnp.ones((2,)), bm_dim=2),
        )
    elif diffusion_form == "scalar":
        cte = ContinuousTimeStateEvolution(
            drift=lambda x, u, t: jnp.zeros_like(x),
            diffusion=ScalarDiffusion(jnp.array(1.0), bm_dim=2),
        )
    elif diffusion_form == "callable_full":
        cte = ContinuousTimeStateEvolution(
            drift=lambda x, u, t: jnp.zeros_like(x),
            diffusion=FullDiffusion(lambda x, u, t: jnp.eye(2), bm_dim=2),
        )
    elif diffusion_form == "callable_diag":
        cte = ContinuousTimeStateEvolution(
            drift=lambda x, u, t: jnp.zeros((2,)),
            diffusion=DiagonalDiffusion(lambda x, u, t: jnp.ones((2,)), bm_dim=2),
        )
    elif diffusion_form == "callable_scalar":
        cte = ContinuousTimeStateEvolution(
            drift=lambda x, u, t: jnp.zeros_like(x),
            diffusion=ScalarDiffusion(lambda x, u, t: jnp.array(1.0), bm_dim=2),
        )
    else:
        raise ValueError(f"Unknown diffusion form: {diffusion_form}")

    dynamics = DynamicalModel(
        initial_condition=dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2)),
        state_evolution=cte,
        observation_model=LinearGaussianObservation(
            H=jnp.eye(2),
            R=jnp.eye(2),
        ),
        control_dim=0,
    )
    assert isinstance(dynamics.state_evolution, ContinuousTimeStateEvolution)
    return dynamics.state_evolution


def test_euler_maruyama_returns_gaussian_transition():
    cte = _ctse_1d_zero_drift_unit_diffusion()
    evo = discretize_state_evolution(cte, EulerMaruyamaConfig())
    transition = evo(jnp.zeros(1), None, jnp.array(0.0), jnp.array(1.0))

    assert isinstance(evo, DiscreteTimeStateEvolution)
    assert evo.cte is cte
    assert isinstance(transition, dist.MultivariateNormal)


def test_euler_maruyama_matches_manual_mean_and_variance():
    cte = _ctse_1d_zero_drift_unit_diffusion()
    evo = discretize_state_evolution(cte, EulerMaruyamaConfig())
    x = jnp.array([0.4])
    t0 = jnp.array(0.0)
    t1 = jnp.array(2.0)
    d = evo(x, None, t0, t1)
    dt = float(t1 - t0)
    assert jnp.allclose(d.loc, x)
    assert jnp.allclose(d.covariance_matrix, dt * jnp.ones((1, 1)))


def test_euler_maruyama_batched_time_covariance_shape():
    cte = _ctse_1d_zero_drift_unit_diffusion()
    evo = discretize_state_evolution(cte, EulerMaruyamaConfig())
    x = jnp.array([[0.0], [1.0], [2.0]])  # (3, 1) = (T, state_dim)
    t_now = jnp.array([0.0, 1.0, 2.0])
    t_next = jnp.array([0.5, 1.5, 2.5])
    d = evo(x, None, t_now, t_next)
    assert_finite(d.loc, (3, 1), where="d.loc")
    assert_finite(d.covariance_matrix, (3, 1, 1), where="d.covariance_matrix")
    assert jnp.allclose(d.covariance_matrix[:, 0, 0], jnp.array([0.5, 0.5, 0.5]))


def test_euler_maruyama_loc_cov_single_pass_consistent_with_transition():
    cte = _ctse_1d_zero_drift_unit_diffusion()
    evo = discretize_state_evolution(cte, EulerMaruyamaConfig())
    x = jnp.array([0.3])
    t0 = jnp.array(1.0)
    t1 = jnp.array(3.0)
    d_dict = euler_maruyama_loc_cov(cte, x, None, t0, t1)
    d = evo(x, None, t0, t1)
    assert jnp.allclose(d_dict["loc"], d.loc)
    assert jnp.allclose(d_dict["cov"], d.covariance_matrix)


def test_euler_maruyama_loc_cov_batched_state_accepts_scalar_times():
    cte = _ctse_1d_zero_drift_unit_diffusion()
    x = jnp.array([[0.0], [1.0], [2.0]])

    out = euler_maruyama_loc_cov(
        cte,
        x,
        None,
        jnp.array(1.0),
        jnp.array(1.5),
    )

    assert_finite(out["loc"], (3, 1), where="out['loc']")
    assert_finite(out["cov"], (3, 1, 1), where="out['cov']")
    assert jnp.allclose(out["loc"], x)
    assert jnp.allclose(out["cov"][:, 0, 0], 0.5)


def test_discretize_dynamics_preserves_model_and_transition_semantics():
    dynamics = DynamicalModel(
        initial_condition=dist.MultivariateNormal(jnp.zeros(1), jnp.eye(1)),
        state_evolution=ContinuousTimeStateEvolution(
            drift=dsx.AffineDrift(
                A=jnp.array([[-0.4]]), B=jnp.array([[0.3]]), b=jnp.array([0.2])
            ),
            diffusion=FullDiffusion(jnp.array([[0.3]])),
        ),
        observation_model=LinearGaussianObservation(H=jnp.eye(1), R=jnp.eye(1)),
        control_model=object(),
        control_dim=1,
        t0=1.5,
    )
    state = jnp.array([0.4])
    control = jnp.array([0.6])

    discrete = dsx.discretize_dynamics(dynamics, EulerMaruyamaConfig())
    transition = discrete.state_evolution(state, control, 1.5, 1.9)

    assert not discrete.continuous_time
    assert discrete.initial_condition is dynamics.initial_condition
    assert discrete.observation_model is dynamics.observation_model
    assert discrete.control_model is dynamics.control_model
    assert discrete.control_dim == 1
    assert discrete.t0 is not None
    assert float(discrete.t0) == 1.5
    assert jnp.allclose(
        transition.mean, state + 0.4 * (-0.4 * state + 0.3 * control + 0.2)
    )
    assert jnp.allclose(transition.covariance_matrix, 0.4 * 0.3**2)


def test_discretize_dynamics_rejects_discrete_model():
    dynamics = dsx.LTI_discrete(
        A=jnp.eye(1),
        Q=jnp.eye(1),
        H=jnp.eye(1),
        R=jnp.eye(1),
    )

    with pytest.raises(TypeError, match="requires a continuous-time DynamicalModel"):
        dsx.discretize_dynamics(dynamics)


@pytest.mark.parametrize(
    "diffusion_form",
    ["full", "diag", "scalar", "callable_full", "callable_diag", "callable_scalar"],
)
def test_euler_maruyama_structured_diffusions_match_dense_covariance(diffusion_form):
    cte = _ctse_2d_zero_drift(diffusion_form)
    x = jnp.array([0.3, -0.1])
    t0 = jnp.array(1.0)
    t1 = jnp.array(3.0)
    out = euler_maruyama_loc_cov(cte, x, None, t0, t1)
    expected_cov = (t1 - t0) * jnp.eye(2)
    assert jnp.allclose(out["loc"], x)
    assert jnp.allclose(out["cov"], expected_cov)


def test_discretized_dirac_observations_preserve_state_dimension():
    obs_times = jnp.arange(0.0, 0.05, 0.01)
    predictive = Predictive(
        continuous_time_stochastic_l63_model_dirac_obs,
        params={"rho": jnp.array(28.0)},
        num_samples=1,
        condition_deterministic=False,
    )

    with dsx.DiscreteTimeSimulator():
        with Discretizer():
            samples = predictive(jr.PRNGKey(0), predict_times=obs_times)

    assert samples["f_states"] is not None, "samples['f_states'] is None"
    assert samples["f_states"].shape[-1] == 3
    assert_finite(samples["f_states"], where="samples['f_states']")
    assert samples["f_observations"] is not None, "samples['f_observations'] is None"
    assert samples["f_observations"].shape[-1] == 3
    assert_finite(samples["f_observations"], where="samples['f_observations']")
    assert jnp.allclose(samples["f_states"], samples["f_observations"])


def test_dirac_identity_observation_preserves_scalar_event_shape():
    obs = DiracIdentityObservation()(jnp.array(1.23), None, jnp.array(0.0))
    assert obs.batch_shape == ()
    assert obs.event_shape == ()


def test_discretized_gaussian_transition_ekf_cuthbert_smoke():
    """Configured Gaussian transitions should run with the cuthbert EKF."""
    obs_times = jnp.arange(4.0)
    obs_values = jnp.zeros((4, 1))

    dynamics = DynamicalModel(
        initial_condition=dist.MultivariateNormal(
            loc=jnp.zeros(1), covariance_matrix=jnp.eye(1)
        ),
        state_evolution=_ctse_1d_zero_drift_unit_diffusion(),
        observation_model=LinearGaussianObservation(
            H=jnp.array([[1.0]]), R=jnp.array([[0.25]])
        ),
        control_dim=0,
    )

    def model():
        return dsx.sample("f", dynamics, obs_times=obs_times, obs_values=obs_values)

    with Filter(filter_config=EKFConfig(filter_source="cuthbert")):
        with Discretizer():
            with trace() as tr, seed(rng_seed=1):
                model()

    assert "f_marginal_log_likelihood" in tr


def test_automatic_routing():
    affine = dsx.LTI_continuous(
        A=jnp.array([[-0.7]]),
        L=jnp.array([[0.4]]),
        H=jnp.ones((1, 1)),
        R=jnp.eye(1),
    )
    assert isinstance(
        discretize_state_evolution(affine.state_evolution),
        LinearGaussianStateEvolution,
    )
    sde = dsx.StochasticContinuousTimeStateEvolution(
        drift=lambda x, u, t: -x**3,
        diffusion=FullDiffusion(jnp.array([[1.0], [0.0]])),
    )
    for config, jitter in [(None, 1e-6), (EulerMaruyamaConfig(1e-4), 1e-4)]:
        evolution = discretize_state_evolution(sde, config)
        transition = evolution(jnp.zeros(2), None, 0.0, 0.5)
        assert isinstance(transition, dist.MultivariateNormal)
        assert transition.covariance_matrix[1, 1] == pytest.approx(jitter)

    explicit = EulerMaruyamaConfig()
    assert explicit.covariance_jitter == 0.0
    with pytest.raises(eqx.EquinoxRuntimeError, match="singular or indefinite"):
        discretize_state_evolution(sde, explicit)(jnp.zeros(2), None, 0.0, 0.5)
