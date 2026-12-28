import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest
from jax.experimental import sparse as jax_sparse
from numpyro.handlers import seed, trace
from numpyro.infer import Predictive

import dynestyx as dsx
from dynestyx import DiscreteTimeSimulator
from dynestyx.configs.filters import (
    ContinuousTimeDPFConfig,
    EKFConfig,
    EnKFConfig,
    KFConfig,
    PFConfig,
    PFResamplingConfig,
)
from dynestyx.inference.filter_interface import run_filter_steps, step_inputs
from dynestyx.inference.filters import Filter
from dynestyx.inference.integrations.cuthbert.discrete import (
    compute_cuthbert_filter,
)
from dynestyx.inference.integrations.cuthbert.discrete import (
    run_discrete_filter as run_cuthbert_discrete_filter,
)
from dynestyx.inference.integrations.cuthbert.discrete_filter import (
    build_cuthbert_filter,
)
from dynestyx.models import (
    ContinuousTimeStateEvolution,
    DynamicalModel,
    FullDiffusion,
    LinearGaussianStateEvolution,
)
from dynestyx.models.observations import LinearGaussianObservation
from tests.fixtures import (
    _squeeze_sim_dims,
    data_conditioned_jumpy_controls,
    data_conditioned_jumpy_controls_ode,
    data_conditioned_jumpy_controls_sde,
)
from tests.models import discrete_time_l63_model, discrete_time_lti_simplified_model
from tests.test_utils import (
    assert_finite,
    assert_trace_sites_exist_and_field_all_finite,
)


@pytest.mark.parametrize(
    ("filter_type", "filter_source", "mean_error_tol"),
    [
        ("kf", "cuthbert", 1e-1),
        ("kf", "cd_dynamax", 1e-1),
        ("ekf", "cuthbert", 1e-1),
        ("enkf", "cuthbert", 2e-1),
        ("ekf", "cd_dynamax", 1e-1),
        ("ukf", "cd_dynamax", 1e-1),
        ("pf", "cuthbert", 1e-1),
    ],
)
def test_jumpy_controls(filter_type, filter_source, mean_error_tol):
    data_conditioned_model, synthetic = data_conditioned_jumpy_controls(
        filter_type=filter_type,
        filter_source=filter_source,
    )
    rng_key = jr.PRNGKey(0)
    with dsx.Simulator(), trace() as tr, seed(rng_seed=rng_key):
        data_conditioned_model()

    synthetic_observations = synthetic[
        "observations"
    ]  # (T, obs_dim) after _normalize_synthetic
    filtered_means = tr["f_filtered_states_mean"]["value"]
    assert_finite(
        synthetic_observations, filtered_means.shape, where="synthetic_observations"
    )
    assert jnp.allclose(synthetic_observations, filtered_means, atol=1e0)
    assert jnp.abs(jnp.mean(synthetic_observations - filtered_means)) < mean_error_tol


def test_jumpy_controls_sde():
    data_conditioned_model, synthetic = data_conditioned_jumpy_controls_sde()
    rng_key = jr.PRNGKey(0)
    with dsx.Simulator(), trace() as tr, seed(rng_seed=rng_key):
        data_conditioned_model()

    synthetic_observations = synthetic[
        "observations"
    ]  # (T, obs_dim) after _normalize_synthetic
    filtered_means = tr["f_filtered_states_mean"]["value"]
    assert_finite(
        synthetic_observations, filtered_means.shape, where="synthetic_observations"
    )
    assert jnp.allclose(synthetic_observations, filtered_means, atol=1e0)
    assert jnp.abs(jnp.mean(synthetic_observations - filtered_means)) < 3.5e-2


def test_jumpy_controls_ode():
    data_conditioned_model, synthetic = data_conditioned_jumpy_controls_ode()
    rng_key = jr.PRNGKey(0)
    with dsx.Simulator(), trace() as tr, seed(rng_seed=rng_key):
        data_conditioned_model()

    synthetic_observations = synthetic[
        "observations"
    ]  # (T, obs_dim) after _normalize_synthetic
    filtered_means = tr["f_filtered_states_mean"]["value"]
    assert_finite(
        synthetic_observations, filtered_means.shape, where="synthetic_observations"
    )
    assert jnp.allclose(synthetic_observations, filtered_means, atol=1e0)
    assert jnp.abs(jnp.mean(synthetic_observations - filtered_means)) < 0.1


def test_continuous_time_dpf_non_gaussian_observation_smoke():
    obs_times = jnp.array([0.0, 0.1, 0.2], dtype=jnp.float32)
    obs_values = jnp.array([0, 1, 0], dtype=jnp.int32)

    def model():
        bias = numpyro.sample("bias", dist.Normal(0.0, 0.5))
        dynamics = DynamicalModel(
            initial_condition=dist.LogNormal(loc=jnp.zeros(1), scale=jnp.ones(1)),
            state_evolution=ContinuousTimeStateEvolution(
                drift=lambda x, u, t: -0.3 * jnp.sin(x),
                diffusion=FullDiffusion(lambda x, u, t: 0.1 * jnp.eye(1)),
            ),
            observation_model=lambda x, u, t: dist.Poisson(rate=jnp.exp(x[0] + bias)),
        )
        dsx.sample("f", dynamics, obs_times=obs_times, obs_values=obs_values)

    with seed(rng_seed=jr.PRNGKey(0)):
        with Filter(filter_config=ContinuousTimeDPFConfig(n_particles=32)):
            model()


def _make_discrete_lti_data():
    obs_times = jnp.arange(start=0.0, stop=6.0, step=1.0)
    true_params = {"alpha": jnp.array(0.35)}
    predictive = Predictive(
        discrete_time_lti_simplified_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )
    with DiscreteTimeSimulator():
        synthetic = predictive(jr.PRNGKey(0), predict_times=obs_times)
    return obs_times, _squeeze_sim_dims(synthetic["f_observations"])


def _make_discrete_lti_dynamics(alpha=0.35):
    state_dim = 2
    return dsx.LTI_discrete(
        A=jnp.array([[alpha, 0.1], [0.1, 0.8]]),
        Q=0.1 * jnp.eye(state_dim),
        H=jnp.array([[1.0, 0.0]]),
        R=jnp.array([[0.5**2]]),
        B=jnp.array([[0.1], [0.0]]),
        D=jnp.array([[0.01]]),
    )


def _covariance_from_cholesky(chol_cov):
    return chol_cov @ jnp.swapaxes(chol_cov, -1, -2)


@pytest.mark.parametrize(
    "filter_config",
    [
        KFConfig(filter_source="cuthbert"),
        KFConfig(filter_source="cuthbert", associative=True),
        EKFConfig(filter_source="cuthbert"),
        EnKFConfig(n_particles=16, filter_source="cuthbert"),
        PFConfig(n_particles=16, filter_source="cuthbert"),
    ],
)
def test_compute_cuthbert_filter_returns_observation_aligned_states(filter_config):
    obs_times, obs_values = _make_discrete_lti_data()
    dynamics = _make_discrete_lti_dynamics()

    marginal_loglik, states = compute_cuthbert_filter(
        dynamics,
        filter_config,
        key=jr.PRNGKey(2),
        obs_times=obs_times,
        obs_values=obs_values,
    )

    assert_finite(marginal_loglik, (), where="filter marginal_loglik")
    assert states.log_normalizing_constant is not None, (
        "states.log_normalizing_constant is None"
    )
    assert states.log_normalizing_constant.shape[0] == len(obs_times)
    assert_finite(
        states.log_normalizing_constant, where="states.log_normalizing_constant"
    )
    assert states.model_inputs.y.shape[0] == len(obs_times)

    if isinstance(filter_config, PFConfig):
        assert states.particles is not None, "states.particles is None"
        assert states.particles.shape[0] == len(obs_times)
        assert_finite(states.particles, where="states.particles")
        assert states.log_weights is not None, "states.log_weights is None"
        assert states.log_weights.shape[0] == len(obs_times)
        assert_finite(states.log_weights, where="states.log_weights")
    else:
        assert states.mean is not None, "states.mean is None"
        assert states.mean.shape[0] == len(obs_times)
        assert_finite(states.mean, where="states.mean")
        assert states.chol_cov is not None, "states.chol_cov is None"
        assert states.chol_cov.shape[0] == len(obs_times)
        assert_finite(states.chol_cov, where="states.chol_cov")


def test_cuthbert_pf_resampling_alpha_and_online_overrides():
    key = jr.PRNGKey(2)
    times = jnp.arange(3.0)
    ys = jnp.array([[0.0], [0.5], [-0.25]])

    def loglik(coefficient, alpha, online=False):
        model = _make_discrete_lti_dynamics(coefficient)
        if online:
            pf, _ = build_cuthbert_filter(
                model,
                PFConfig(),
                key,
                want_parallel=False,
                extra_filter_kwargs=dict(
                    n_filter_particles=16,
                    ess_threshold=1.0,
                    resampling_base_method="multinomial",
                    resampling_alpha=alpha,
                ),
            )
            inputs = step_inputs(model, times, ys, None, None)
            # Match the first transition time recorded by the batch filter.
            inputs = inputs._replace(time_prev=times - 1)
            states = run_filter_steps(pf, inputs, key, lambda state: state)
            return states.log_normalizing_constant[-1], states
        config = PFConfig(
            n_particles=16,
            ess_threshold_ratio=1.0,
            resampling_method=PFResamplingConfig(
                base_method="multinomial", alpha=alpha
            ),
        )
        return compute_cuthbert_filter(
            model, config, key, obs_times=times, obs_values=ys
        )

    value_and_grad = jax.value_and_grad(loglik, has_aux=True)
    (full_value, _), full_grad = value_and_grad(0.35, 1.0)
    (zero_value, states), zero_grad = value_and_grad(0.35, 0.0)
    (_, online_states), online_grad = value_and_grad(0.35, 0.0, online=True)

    assert jnp.allclose(full_value, zero_value)
    assert jnp.isfinite(full_grad) & jnp.isfinite(zero_grad)
    assert not jnp.isclose(full_grad, zero_grad)
    assert jnp.allclose(online_grad, zero_grad)
    assert jax.tree.all(jax.tree.map(jnp.allclose, online_states, states))


def test_compute_cuthbert_filter_can_return_raw_cuthbert_states():
    obs_times, obs_values = _make_discrete_lti_data()
    dynamics = _make_discrete_lti_dynamics()

    _, states = compute_cuthbert_filter(
        dynamics,
        KFConfig(filter_source="cuthbert"),
        obs_times=obs_times,
        obs_values=obs_values,
        align_to_observations=False,
    )

    assert states.log_normalizing_constant is not None, (
        "states.log_normalizing_constant is None"
    )
    assert states.log_normalizing_constant.shape[0] == len(obs_times) + 1
    assert_finite(
        states.log_normalizing_constant, where="states.log_normalizing_constant"
    )
    assert states.model_inputs.y.shape[0] == len(obs_times) + 1
    assert states.mean is not None, "states.mean is None"
    assert states.mean.shape[0] == len(obs_times) + 1
    assert_finite(states.mean, where="states.mean")
    assert states.chol_cov is not None, "states.chol_cov is None"
    assert states.chol_cov.shape[0] == len(obs_times) + 1
    assert_finite(states.chol_cov, where="states.chol_cov")


def test_cuthbert_enkf_prediction_storage_follows_collection_and_explicit_override():
    obs_times, obs_values = _make_discrete_lti_data()
    dynamics = _make_discrete_lti_dynamics()
    key = jr.PRNGKey(17)

    def run_filter(
        filter_config: EnKFConfig,
        *,
        store_predicted_ensemble: bool | None = None,
    ):
        return compute_cuthbert_filter(
            dynamics,
            filter_config,
            key,
            obs_times=obs_times,
            obs_values=obs_values,
            store_predicted_ensemble=store_predicted_ensemble,
        )

    loglik_disabled, states_disabled = run_filter(
        EnKFConfig(
            n_particles=16,
            include_predicted_observations=False,
        ),
    )
    loglik_enabled, states_enabled = run_filter(
        EnKFConfig(
            n_particles=16,
            include_predicted_observations=True,
        ),
    )
    loglik_forced_disabled, states_forced_disabled = run_filter(
        EnKFConfig(
            n_particles=16,
            include_predicted_observations=True,
        ),
        store_predicted_ensemble=False,
    )
    loglik_forced_enabled, states_forced_enabled = run_filter(
        EnKFConfig(
            n_particles=16,
            include_predicted_observations=False,
        ),
        store_predicted_ensemble=True,
    )

    assert states_disabled.predicted_ensemble is None
    assert states_forced_disabled.predicted_ensemble is None
    assert_finite(
        states_enabled.predicted_ensemble,
        (len(obs_times), 16, dynamics.state_dim),
        where="states_enabled.predicted_ensemble",
    )
    assert_finite(
        states_forced_enabled.predicted_ensemble,
        (len(obs_times), 16, dynamics.state_dim),
        where="states_forced_enabled.predicted_ensemble",
    )

    for loglik in (
        loglik_enabled,
        loglik_forced_disabled,
        loglik_forced_enabled,
    ):
        assert jnp.array_equal(loglik, loglik_disabled)
    for states in (
        states_enabled,
        states_forced_disabled,
        states_forced_enabled,
    ):
        assert jnp.array_equal(states.ensemble, states_disabled.ensemble)


def test_cuthbert_enkf_predicted_ensemble_drops_only_the_leading_dummy_step():
    obs_times, obs_values = _make_discrete_lti_data()
    dynamics = _make_discrete_lti_dynamics()
    filter_config = EnKFConfig(
        n_particles=16,
        include_predicted_observations=False,
    )

    def run_filter(*, align_to_observations: bool = True):
        return compute_cuthbert_filter(
            dynamics,
            filter_config,
            jr.PRNGKey(23),
            obs_times=obs_times,
            obs_values=obs_values,
            store_predicted_ensemble=True,
            align_to_observations=align_to_observations,
        )

    _, aligned = run_filter()
    _, raw = run_filter(align_to_observations=False)

    assert_finite(
        aligned.predicted_ensemble,
        (len(obs_times), filter_config.n_particles, dynamics.state_dim),
        where="aligned.predicted_ensemble",
    )
    assert_finite(
        raw.predicted_ensemble,
        (len(obs_times) + 1, filter_config.n_particles, dynamics.state_dim),
        where="raw.predicted_ensemble",
    )
    assert jnp.array_equal(
        aligned.predicted_ensemble,
        raw.predicted_ensemble[1:],
    )
    assert jnp.array_equal(aligned.model_inputs.time, obs_times)
    assert jnp.array_equal(aligned.model_inputs.y, obs_values)
    assert not jnp.allclose(
        aligned.predicted_ensemble[0],
        aligned.ensemble[0],
    )


@pytest.mark.parametrize(
    "filter_config",
    [
        KFConfig(filter_source="cuthbert"),
        KFConfig(filter_source="cuthbert", associative=True),
        EKFConfig(filter_source="cuthbert"),
        EnKFConfig(n_particles=16, filter_source="cuthbert"),
        PFConfig(n_particles=16, filter_source="cuthbert"),
    ],
)
def test_cuthbert_filtered_distribution_shapes_match_observations(filter_config):
    obs_times, obs_values = _make_discrete_lti_data()
    dynamics = _make_discrete_lti_dynamics()

    _marginal_loglik, _states, filtered_dists = run_cuthbert_discrete_filter(
        "f",
        dynamics,
        filter_config,
        key=jr.PRNGKey(2),
        obs_times=obs_times,
        obs_values=obs_values,
    )

    assert len(filtered_dists) == len(obs_times)
    for filtered_dist in filtered_dists:
        assert filtered_dist.event_shape == (dynamics.state_dim,)

        if isinstance(filter_config, PFConfig):
            assert_finite(
                filtered_dist.particles,
                (filter_config.n_particles, dynamics.state_dim),
                where="filtered_dist.particles",
            )
            assert_finite(
                filtered_dist.log_weights,
                (filter_config.n_particles,),
                where="filtered_dist.log_weights",
            )
        else:
            assert_finite(
                filtered_dist.mean, (dynamics.state_dim,), where="filtered_dist.mean"
            )
            assert_finite(
                filtered_dist.covariance_matrix,
                (dynamics.state_dim, dynamics.state_dim),
                where="filtered_dist.covariance_matrix",
            )


def test_cuthbert_associative_kf_matches_sequential():
    obs_times, obs_values = _make_discrete_lti_data()
    dynamics = _make_discrete_lti_dynamics()

    seq_marginal_loglik, seq_states = compute_cuthbert_filter(
        dynamics,
        KFConfig(filter_source="cuthbert"),
        obs_times=obs_times,
        obs_values=obs_values,
    )
    assoc_marginal_loglik, assoc_states = compute_cuthbert_filter(
        dynamics,
        KFConfig(filter_source="cuthbert", associative=True),
        obs_times=obs_times,
        obs_values=obs_values,
    )

    assert jnp.allclose(
        seq_marginal_loglik, assoc_marginal_loglik, rtol=1e-6, atol=1e-6
    )
    assert jnp.allclose(seq_states.mean, assoc_states.mean, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(
        _covariance_from_cholesky(seq_states.chol_cov),
        _covariance_from_cholesky(assoc_states.chol_cov),
        rtol=1e-6,
        atol=1e-6,
    )
    assert jnp.allclose(
        seq_states.log_normalizing_constant,
        assoc_states.log_normalizing_constant,
        rtol=1e-6,
        atol=1e-6,
    )


def test_kf_config_rejects_associative_outside_cuthbert():
    with pytest.raises(ValueError, match="filter_source='cuthbert'"):
        KFConfig(filter_source="cd_dynamax", associative=True)


def test_cuthbert_enkf_accepts_callable_independent_normal_observation():
    obs_times = jnp.arange(start=0.0, stop=4.0, step=1.0)
    obs_values = jnp.zeros((len(obs_times), 2))
    dynamics = DynamicalModel(
        initial_condition=dist.MultivariateNormal(
            loc=jnp.zeros(2), covariance_matrix=jnp.eye(2)
        ),
        state_evolution=lambda x, u, t_now, t_next: dist.MultivariateNormal(
            loc=0.9 * x,
            covariance_matrix=0.1 * jnp.eye(2),
        ),
        observation_model=lambda x, u, t: dist.Independent(
            dist.Normal(loc=x, scale=0.2), 1
        ),
    )

    _marginal_loglik, _states, filtered_dists = run_cuthbert_discrete_filter(
        "f",
        dynamics,
        EnKFConfig(n_particles=16, filter_source="cuthbert"),
        key=jr.PRNGKey(2),
        obs_times=obs_times,
        obs_values=obs_values,
    )

    assert len(filtered_dists) == len(obs_times)
    assert all(d.event_shape == (dynamics.state_dim,) for d in filtered_dists)


def test_cuthbert_enkf_rejects_state_dependent_observation_noise():
    obs_times = jnp.arange(start=0.0, stop=4.0, step=1.0)
    obs_values = jnp.zeros((len(obs_times), 2))
    dynamics = DynamicalModel(
        initial_condition=dist.MultivariateNormal(
            loc=jnp.zeros(2), covariance_matrix=jnp.eye(2)
        ),
        state_evolution=lambda x, u, t_now, t_next: dist.MultivariateNormal(
            loc=0.9 * x, covariance_matrix=0.1 * jnp.eye(2)
        ),
        observation_model=lambda x, u, t: dist.Independent(
            dist.Normal(loc=x, scale=0.1 + 0.5 * jnp.abs(x)), 1
        ),
    )

    with pytest.raises(ValueError, match="state-independent"):
        with trace(), seed(rng_seed=jr.PRNGKey(1)):
            run_cuthbert_discrete_filter(
                "f",
                dynamics,
                EnKFConfig(n_particles=16, filter_source="cuthbert"),
                key=jr.PRNGKey(2),
                obs_times=obs_times,
                obs_values=obs_values,
            )


def test_cuthbert_enkf_records_filtered_gaussian_sites():
    obs_times, obs_values = _make_discrete_lti_data()
    substituted = numpyro.handlers.substitute(
        discrete_time_lti_simplified_model, data={"alpha": jnp.array(0.35)}
    )
    filter_config = EnKFConfig(
        n_particles=16,
        filter_source="cuthbert",
        record_marginal_loglik=True,
        record_filtered_states_mean=True,
        record_filtered_states_cov=True,
        record_filtered_states_cov_diag=True,
        record_filtered_states_chol_cov=True,
    )

    with trace() as tr, seed(rng_seed=jr.PRNGKey(1)):
        with Filter(filter_config=filter_config):
            substituted(obs_times=obs_times, obs_values=obs_values)

    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_marginal_loglik",
        "f_filtered_states_mean",
        "f_filtered_states_cov",
        "f_filtered_states_cov_diag",
        where="recorded filter trace",
        expected_shapes={
            "f_marginal_loglik": (),
            "f_filtered_states_mean": (len(obs_times), 2),
            "f_filtered_states_cov": (len(obs_times), 2, 2),
            "f_filtered_states_cov_diag": (len(obs_times), 2),
        },
    )
    assert "f_filtered_states_chol_cov" in tr
    assert "value" in tr["f_filtered_states_chol_cov"]
    assert tr["f_filtered_states_chol_cov"]["value"] is not None, (
        "tr['f_filtered_states_chol_cov']['value'] is None"
    )
    assert tr["f_filtered_states_chol_cov"]["value"].shape[:2] == (
        len(obs_times),
        2,
    )
    assert_finite(
        tr["f_filtered_states_chol_cov"]["value"],
        where="tr['f_filtered_states_chol_cov']['value']",
    )


def test_cuthbert_enkf_fixed_crn_seed_is_deterministic():
    obs_times, obs_values = _make_discrete_lti_data()
    substituted = numpyro.handlers.substitute(
        discrete_time_lti_simplified_model, data={"alpha": jnp.array(0.35)}
    )
    filter_config = EnKFConfig(
        n_particles=16, filter_source="cuthbert", crn_seed=jr.PRNGKey(123)
    )

    def _run(seed_key):
        with trace() as tr, seed(rng_seed=seed_key):
            with Filter(filter_config=filter_config):
                substituted(obs_times=obs_times, obs_values=obs_values)
        return tr["f_marginal_log_likelihood"]["fn"].log_factor

    assert jnp.isclose(_run(jr.PRNGKey(1)), _run(jr.PRNGKey(2)))


def test_cuthbert_enkf_crn_seed_none_uses_numpyro_seed():
    obs_times, obs_values = _make_discrete_lti_data()
    substituted = numpyro.handlers.substitute(
        discrete_time_lti_simplified_model, data={"alpha": jnp.array(0.35)}
    )

    with trace() as tr, seed(rng_seed=jr.PRNGKey(1)):
        with Filter(filter_config=EnKFConfig(n_particles=16, crn_seed=None)):
            substituted(obs_times=obs_times, obs_values=obs_values)

    assert jnp.isfinite(tr["f_marginal_log_likelihood"]["fn"].log_factor)


def test_default_discrete_filter_uses_cuthbert_enkf_on_nonlinear_model():
    obs_times = jnp.arange(start=0.0, stop=1.0, step=0.2)
    true_params = {"rho": jnp.array(28.0)}
    predictive = Predictive(
        discrete_time_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )
    with DiscreteTimeSimulator():
        synthetic = predictive(jr.PRNGKey(0), predict_times=obs_times)
    obs_values = _squeeze_sim_dims(synthetic["f_observations"])
    substituted = numpyro.handlers.substitute(
        discrete_time_l63_model, data={"rho": jnp.array(28.0)}
    )

    with trace() as tr, seed(rng_seed=jr.PRNGKey(2)):
        with Filter():
            substituted(obs_times=obs_times, obs_values=obs_values)

    assert jnp.isfinite(tr["f_marginal_log_likelihood"]["fn"].log_factor)


# --- sparse H (LinearGaussianObservation) ----------------------------------


def _sparse_h_test_dynamics(H) -> DynamicalModel:
    """A small 3-state, LTI model observing 2 (of 3) state components via H.

    Built directly from `LinearGaussianStateEvolution`/`LinearGaussianObservation` rather
    than the `LTI_discrete` factory, since `LTI_discrete`'s own `H` parameter is typed as a
    dense `Float[Array, ...]` and isn't part of this change's scope.
    """
    A = jnp.array([[0.9, 0.05, 0.0], [0.0, 0.85, 0.05], [0.0, 0.0, 0.8]])
    Q = 0.05 * jnp.eye(3)
    R = 0.1**2 * jnp.eye(H.shape[0])
    return DynamicalModel(
        initial_condition=dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)),
        state_evolution=LinearGaussianStateEvolution(A=A, cov=Q),
        observation_model=LinearGaussianObservation(H=H, R=R),
        control_dim=0,
    )


def test_linear_gaussian_observation_sparse_h_matches_dense_h():
    """A sparse H must give the same observation mean as its dense equivalent --
    exercises the `H @ x` fix in LinearGaussianObservation.__call__ directly."""
    H_dense = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    H_sparse = jax_sparse.BCOO.fromdense(H_dense)
    x = jnp.array([0.4, -0.2, 1.1])

    obs_dense = LinearGaussianObservation(H=H_dense, R=0.01 * jnp.eye(2))(x, None, 0.0)
    obs_sparse = LinearGaussianObservation(H=H_sparse, R=0.01 * jnp.eye(2))(
        x, None, 0.0
    )

    assert jnp.allclose(obs_dense.mean, obs_sparse.mean)


@pytest.mark.xfail(
    raises=ValueError,
    strict=True,
    reason="Sparse observation matrices are not supported inside dsx.plate.",
)
def test_sparse_h_in_plate():
    dynamics = _sparse_h_test_dynamics(jax_sparse.BCOO.fromdense(jnp.eye(2, 3)))
    with dsx.plate("members", 1):
        dsx.sample("f", dynamics, predict_times=jnp.arange(1.0))


def test_cuthbert_enkf_sparse_h_matches_dense_h():
    """EnKF with a sparse H must give the same marginal_loglik and filtered means as the
    dense H -- exercises the `_as_array_or_sparse` fix in the cuthbert EnKF backend."""
    H_dense = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    H_sparse = jax_sparse.BCOO.fromdense(H_dense)

    dynamics_dense = _sparse_h_test_dynamics(H_dense)
    dynamics_sparse = _sparse_h_test_dynamics(H_sparse)

    obs_times = jnp.arange(6.0)
    ground_truth = dsx.simulate(
        dynamics_dense, rng_key=jr.PRNGKey(0), predict_times=obs_times, n_simulations=1
    )
    obs_values = jnp.asarray(ground_truth.observations)[0]

    # Fixed crn_seed: EnKF's randomness becomes a deterministic function of its inputs, so
    # dense and sparse H should give numerically identical results, not just close ones.
    crn_seed = jr.PRNGKey(42)
    with Filter(filter_config=EnKFConfig(n_particles=32, crn_seed=crn_seed)):
        result_dense = dsx.condition(
            "f", dynamics_dense, obs_times=obs_times, obs_values=obs_values
        )
    with Filter(filter_config=EnKFConfig(n_particles=32, crn_seed=crn_seed)):
        result_sparse = dsx.condition(
            "f", dynamics_sparse, obs_times=obs_times, obs_values=obs_values
        )

    assert result_dense.marginal_loglik is not None
    assert result_sparse.marginal_loglik is not None
    assert jnp.allclose(result_dense.marginal_loglik, result_sparse.marginal_loglik)
    assert result_dense.dists is not None
    means_dense = jnp.stack([d.mean for d in result_dense.dists])
    assert result_sparse.dists is not None
    means_sparse = jnp.stack([d.mean for d in result_sparse.dists])
    assert jnp.allclose(means_dense, means_sparse)


def test_ensemble_jitter_is_off_by_default_and_enabled_only_by_config():
    """Only `EnKFConfig` carries a jitter; every other cuthbert filter reads 0.0.

    This is the exact expression the four conversion call sites use. The
    `getattr` fallback is load-bearing: `KFConfig`/`EKFConfig`/`PFConfig` do not
    declare the field at all, and they are exact filters whose reported
    covariance is compared against analytic solutions, so they must not inherit
    a perturbation from the shared code path.
    """

    def jitter_of(filter_config):
        return getattr(filter_config, "recorded_filtered_states_cov_jitter", 0.0)

    for filter_config in (
        KFConfig(filter_source="cuthbert"),
        EKFConfig(filter_source="cuthbert"),
        PFConfig(n_particles=16, filter_source="cuthbert"),
    ):
        assert jitter_of(filter_config) == 0.0

    # EnKF opts in by default, resolving "auto" to a precision-dependent value.
    assert jitter_of(EnKFConfig()) == 1e-5

    # ... and an explicit value is passed through untouched, including zero.
    assert jitter_of(EnKFConfig(recorded_filtered_states_cov_jitter=0.0)) == 0.0
    assert jitter_of(EnKFConfig(recorded_filtered_states_cov_jitter=3.14)) == 3.14


def test_cuthbert_enkf_filtered_dists_are_low_rank_and_samplable():
    """EnKF filtered distributions keep the ensemble factor and stay samplable.

    The ensemble covariance has rank at most `n_particles - 1`, so expanding it into
    a dense `MultivariateNormal` gives a singular matrix whose eager Cholesky is
    `nan` -- which silently propagated into posterior rollout, since the rollout
    grafts these distributions in as the forecast initial condition and samples
    them. `n_particles=3` against a 3-state model puts us in that rank-deficient
    regime on purpose.
    """
    dynamics = _sparse_h_test_dynamics(jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    obs_times = jnp.arange(6.0)
    ground_truth = dsx.simulate(
        dynamics, rng_key=jr.PRNGKey(0), predict_times=obs_times, n_simulations=1
    )
    obs_values = jnp.asarray(ground_truth.observations)[0]

    n_particles = 3
    with Filter(
        filter_config=EnKFConfig(n_particles=n_particles, crn_seed=jr.PRNGKey(42))
    ):
        result = dsx.condition(
            "f", dynamics, obs_times=obs_times, obs_values=obs_values
        )

    ensemble = result.ensemble
    assert result.dists is not None
    assert len(result.dists) == len(obs_times)
    for t, d in enumerate(result.dists):
        assert isinstance(d, dist.LowRankMultivariateNormal)
        assert d.event_shape == (dynamics.state_dim,)
        assert_finite(
            d.cov_factor, (dynamics.state_dim, n_particles), where="d.cov_factor"
        )
        assert jnp.allclose(d.mean, ensemble[t].mean(axis=0), atol=1e-5)
        assert jnp.isfinite(d.sample(jr.PRNGKey(t))).all()
        assert jnp.isfinite(d.log_prob(d.mean))


def test_kf_raises_on_sparse_observation_matrix_cuthbert():
    """KF's cuthbert backend does not support a sparse H: cuthbert's Kalman internals
    cannot handle it (vmap's sparse tracing breaks inside a jnp.block call), so dynestyx
    raises a clear error up front rather than letting that confusing internal failure
    surface."""
    H_sparse = jax_sparse.BCOO.fromdense(jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    dynamics_sparse = _sparse_h_test_dynamics(H_sparse)
    obs_times = jnp.arange(3.0)
    obs_values = jnp.zeros((3, 2))

    with pytest.raises(ValueError, match="not supported"):
        with Filter(filter_config=KFConfig(filter_source="cuthbert")):
            dsx.condition(
                "f", dynamics_sparse, obs_times=obs_times, obs_values=obs_values
            )


def test_compute_cuthbert_filter_raises_on_sparse_observation_matrix_direct_call():
    """The sparse-H check must live at the actual cuthbert entry point
    (_cuthbert_filter_kalman), not only in Filter: compute_cuthbert_filter is called
    directly elsewhere (this test file, test_time_varying_linear_gaussian.py, and the
    cuthbert smoother), bypassing Filter entirely. A direct call must raise the same
    clear error rather than surfacing a confusing internal AssertionError."""
    H_sparse = jax_sparse.BCOO.fromdense(jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    dynamics_sparse = _sparse_h_test_dynamics(H_sparse)
    obs_times = jnp.arange(3.0)
    obs_values = jnp.zeros((3, 2))

    with pytest.raises(ValueError, match="not supported"):
        compute_cuthbert_filter(
            dynamics_sparse,
            KFConfig(filter_source="cuthbert"),
            key=jr.PRNGKey(0),
            obs_times=obs_times,
            obs_values=obs_values,
        )


def test_kf_sparse_h_matches_dense_h_cd_dynamax():
    """Unlike the cuthbert backend, KF's cd_dynamax backend handles a sparse H fine:
    dynamax's own Kalman update only ever uses H in plain matmuls (H @ P @ H.T, etc.),
    never mixed into a jnp.block/concatenate call, so there's no sparse-tracing collision.
    marginal_loglik should match the dense H case exactly (deterministic filter, no CRN
    needed)."""
    H_dense = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    H_sparse = jax_sparse.BCOO.fromdense(H_dense)
    dynamics_dense = _sparse_h_test_dynamics(H_dense)
    dynamics_sparse = _sparse_h_test_dynamics(H_sparse)
    obs_times = jnp.arange(6.0)
    ground_truth = dsx.simulate(
        dynamics_dense, rng_key=jr.PRNGKey(0), predict_times=obs_times, n_simulations=1
    )
    obs_values = jnp.asarray(ground_truth.observations)[0]

    with Filter(filter_config=KFConfig(filter_source="cd_dynamax")):
        result_dense = dsx.condition(
            "f", dynamics_dense, obs_times=obs_times, obs_values=obs_values
        )
    with Filter(filter_config=KFConfig(filter_source="cd_dynamax")):
        result_sparse = dsx.condition(
            "f", dynamics_sparse, obs_times=obs_times, obs_values=obs_values
        )
    assert result_dense.marginal_loglik is not None
    assert result_sparse.marginal_loglik is not None
    assert jnp.allclose(result_dense.marginal_loglik, result_sparse.marginal_loglik)


def test_ekf_warns_on_sparse_observation_matrix_but_still_works():
    """EKF works correctly with a sparse H, but the warning should fire to flag that
    there's likely no efficiency gain (EKF differentiates the log-density directly rather
    than extracting H, so the underlying computation is dense-scaling regardless)."""
    H_dense = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    H_sparse = jax_sparse.BCOO.fromdense(H_dense)
    dynamics_dense = _sparse_h_test_dynamics(H_dense)
    dynamics_sparse = _sparse_h_test_dynamics(H_sparse)
    obs_times = jnp.arange(6.0)
    ground_truth = dsx.simulate(
        dynamics_dense, rng_key=jr.PRNGKey(0), predict_times=obs_times, n_simulations=1
    )
    obs_values = jnp.asarray(ground_truth.observations)[0]

    with Filter(filter_config=EKFConfig(filter_source="cuthbert")):
        result_dense = dsx.condition(
            "f", dynamics_dense, obs_times=obs_times, obs_values=obs_values
        )
    with pytest.warns(UserWarning, match="no efficiency gain"):
        with Filter(filter_config=EKFConfig(filter_source="cuthbert")):
            result_sparse = dsx.condition(
                "f", dynamics_sparse, obs_times=obs_times, obs_values=obs_values
            )
    assert result_dense.marginal_loglik is not None
    assert result_sparse.marginal_loglik is not None
    assert jnp.allclose(result_dense.marginal_loglik, result_sparse.marginal_loglik)


def test_ekf_warns_on_sparse_observation_matrix_but_still_works_cd_dynamax():
    """EKF's cd_dynamax backend also works correctly with a sparse H, and also warns of
    likely no efficiency gain: cd_dynamax's EKF computes H as
    jax.jacfwd(emission_function), which materializes a dense Jacobian at every step
    regardless of H's sparsity (same root cause as the cuthbert EKF warning, different
    mechanism)."""
    H_dense = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    H_sparse = jax_sparse.BCOO.fromdense(H_dense)
    dynamics_dense = _sparse_h_test_dynamics(H_dense)
    dynamics_sparse = _sparse_h_test_dynamics(H_sparse)
    obs_times = jnp.arange(6.0)
    ground_truth = dsx.simulate(
        dynamics_dense, rng_key=jr.PRNGKey(0), predict_times=obs_times, n_simulations=1
    )
    obs_values = jnp.asarray(ground_truth.observations)[0]

    with Filter(filter_config=EKFConfig(filter_source="cd_dynamax")):
        result_dense = dsx.condition(
            "f", dynamics_dense, obs_times=obs_times, obs_values=obs_values
        )
    with pytest.warns(UserWarning, match="no efficiency gain"):
        with Filter(filter_config=EKFConfig(filter_source="cd_dynamax")):
            result_sparse = dsx.condition(
                "f", dynamics_sparse, obs_times=obs_times, obs_values=obs_values
            )
    assert result_dense.marginal_loglik is not None
    assert result_sparse.marginal_loglik is not None
    assert jnp.allclose(result_dense.marginal_loglik, result_sparse.marginal_loglik)
