import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from numpyro.handlers import trace
from numpyro.infer import Predictive

import dynestyx as dsx
from dynestyx import DiscreteTimeSimulator, Filter, Smoother
from dynestyx.configs.filters import (
    ContinuousTimeDPFConfig,
    ContinuousTimeEKFConfig,
    ContinuousTimeEnKFConfig,
    ContinuousTimeKFConfig,
    ContinuousTimeUKFConfig,
    EKFConfig,
    EnKFConfig,
    KFConfig,
    PFConfig,
)
from dynestyx.configs.smoother import (
    ContinuousTimeEKFSmootherConfig,
    ContinuousTimeKFSmootherConfig,
    EKFSmootherConfig,
    EnRTSSmootherConfig,
    KFSmootherConfig,
)
from dynestyx.inference.checkers import _validate_missing_observation_support

_EQX_ERRORS = (
    ValueError,
    eqx.EquinoxRuntimeError,
    eqx.EquinoxTracetimeError,
)


def _identity_lti_model(obs_times=None, obs_values=None, predict_times=None):
    dynamics = dsx.LTI_discrete(
        A=jnp.array([[0.92, 0.08], [0.03, 0.88]]),
        Q=0.02 * jnp.eye(2),
        H=jnp.eye(2),
        R=0.05 * jnp.eye(2),
        initial_mean=jnp.array([0.0, 0.0]),
        initial_cov=0.2 * jnp.eye(2),
    )
    return dsx.sample(
        "f",
        dynamics,
        obs_times=obs_times,
        obs_values=obs_values,
        predict_times=predict_times,
    )


def _simulate_identity_lti_data():
    obs_times = jnp.arange(12.0)
    predictive = Predictive(
        _identity_lti_model,
        num_samples=1,
        condition_deterministic=False,
    )
    with DiscreteTimeSimulator(n_simulations=1):
        samples = predictive(jr.PRNGKey(0), predict_times=obs_times)
    return obs_times, samples["f_states"][0, 0], samples["f_observations"][0, 0]


def _partial_missing_observations(obs_values):
    missing = obs_values
    missing = missing.at[2, 0].set(jnp.nan)
    missing = missing.at[3, 1].set(jnp.nan)
    missing = missing.at[7, 0].set(jnp.nan)
    missing = missing.at[9, 1].set(jnp.nan)
    return missing


@pytest.mark.parametrize(
    ("mode", "config", "supported", "mean_site", "error_match"),
    [
        pytest.param(
            "filter",
            KFConfig(
                filter_source="cuthbert",
                record_filtered_states_mean=True,
            ),
            True,
            "f_filtered_states_mean",
            None,
            id="kf-filter",
        ),
        pytest.param(
            "filter",
            EnKFConfig(
                filter_source="cuthbert",
                n_particles=32,
                record_filtered_states_mean=True,
                crn_seed=jr.PRNGKey(1),
            ),
            True,
            "f_filtered_states_mean",
            None,
            id="enkf-filter",
        ),
        pytest.param(
            "filter",
            EKFConfig(
                filter_source="cuthbert",
                record_filtered_states_mean=True,
            ),
            False,
            None,
            "supported only for cuthbert KFConfig and EnKFConfig filters",
            id="ekf-filter",
        ),
        pytest.param(
            "filter",
            KFConfig(
                filter_source="cd_dynamax",
                record_filtered_states_mean=True,
            ),
            False,
            None,
            "CD-Dynamax filters currently support NaNs in obs_values for "
            "the discrete-time SLDS RBPFConfig path",
            id="cd-dynamax-filter",
        ),
        pytest.param(
            "smoother",
            KFSmootherConfig(
                filter_source="cuthbert",
                record_smoothed_states_mean=True,
            ),
            True,
            "f_smoothed_states_mean",
            None,
            id="kf-smoother",
        ),
        pytest.param(
            "smoother",
            EnRTSSmootherConfig(
                n_particles=32,
                record_smoothed_states_mean=True,
                crn_seed=jr.PRNGKey(2),
            ),
            True,
            "f_smoothed_states_mean",
            None,
            id="enrts-smoother",
        ),
        pytest.param(
            "smoother",
            EKFSmootherConfig(
                filter_source="cuthbert",
                record_smoothed_states_mean=True,
            ),
            False,
            None,
            "supported only for cuthbert KFSmootherConfig and EnRTSSmootherConfig smoothers",
            id="ekf-smoother",
        ),
        pytest.param(
            "smoother",
            KFSmootherConfig(
                filter_source="cd_dynamax",
                record_smoothed_states_mean=True,
            ),
            False,
            None,
            "CD-Dynamax smoothers do not support NaNs in obs_values",
            id="cd-dynamax-smoother",
        ),
    ],
)
def test_cuthbert_gaussian_discrete_time_missing_observation_support_matrix(
    mode, config, supported, mean_site, error_match
):
    obs_times, true_states, obs_values = _simulate_identity_lti_data()
    missing_obs_values = _partial_missing_observations(obs_values)

    context = (
        Filter(filter_config=config)
        if mode == "filter"
        else Smoother(smoother_config=config)
    )
    if not supported:
        with pytest.raises(_EQX_ERRORS, match=error_match):
            with context:
                _identity_lti_model(obs_times=obs_times, obs_values=missing_obs_values)
        with pytest.raises(Exception, match=error_match):
            jax.block_until_ready(
                jax.jit(
                    lambda values: _validate_missing_observation_support(
                        config,
                        obs_values=values,
                        mode=mode,
                    )
                )(missing_obs_values)
            )
        return

    with trace() as tr:
        with context:
            _identity_lti_model(obs_times=obs_times, obs_values=missing_obs_values)

    state_mean = tr[mean_site]["value"]
    assert state_mean.shape == true_states.shape
    assert not jnp.isnan(tr["f_marginal_log_likelihood"]["fn"].log_factor)
    assert not jnp.isnan(state_mean).any()


def test_pf_checker_allows_missing_observations_with_warning():
    _, _, obs_values = _simulate_identity_lti_data()
    missing_obs_values = _partial_missing_observations(obs_values)

    with pytest.warns(
        UserWarning,
        match="PFConfig does not treat NaN-valued obs_values specially",
    ):
        _validate_missing_observation_support(
            PFConfig(),
            obs_values=missing_obs_values,
            mode="filter",
        )


@pytest.mark.parametrize(
    "handler",
    [
        Filter(ContinuousTimeKFConfig()),
        Filter(ContinuousTimeEKFConfig()),
        Filter(ContinuousTimeUKFConfig()),
        Filter(ContinuousTimeEnKFConfig(perturb_measurements=False)),
        Smoother(ContinuousTimeKFSmootherConfig()),
        Smoother(ContinuousTimeEKFSmootherConfig()),
    ],
)
def test_continuous_gaussian_missing_observations(handler):
    times = jnp.array([0.0, 0.1, 0.3])
    observations = jnp.array([[0.4, jnp.nan], [jnp.nan, jnp.nan], [-0.1, jnp.nan]])
    h = jnp.array([[1.0], [0.5]])
    r = jnp.array([[0.3, 0.15], [0.15, 0.4]])

    def run(initial_mean, h, r, y):
        dynamics = dsx.LTI_continuous(
            A=jnp.array([[-0.2]]),
            L=jnp.array([[0.15]]),
            H=h,
            R=r,
            initial_mean=jnp.reshape(initial_mean, (1,)),
        )
        with handler:
            result = dsx.condition("f", dynamics, obs_times=times, obs_values=y)
        assert result.dists is not None
        assert result.marginal_loglik is not None
        means = jnp.stack([d.mean for d in result.dists])
        covariances = jnp.stack([d.covariance_matrix for d in result.dists])
        return result.marginal_loglik, (means, covariances)

    evaluate = jax.value_and_grad(run, has_aux=True)
    (actual_loglik, actual_moments), actual_grad = evaluate(0.2, h, r, observations)
    (expected_loglik, expected_moments), expected_grad = evaluate(
        0.2, h[:1], r[:1, :1], observations[:, :1]
    )
    assert jnp.allclose(actual_loglik, expected_loglik, atol=1e-5)
    assert jnp.allclose(actual_grad, expected_grad, atol=1e-5)
    for actual, expected in zip(actual_moments, expected_moments, strict=True):
        assert jnp.allclose(actual, expected, atol=1e-5)


def test_continuous_dpf_rejects_missing_observations():
    with pytest.raises(
        ValueError, match="ContinuousTimeDPFConfig does not support NaNs"
    ):
        _validate_missing_observation_support(
            ContinuousTimeDPFConfig(),
            obs_values=jnp.array([[jnp.nan]]),
            mode="filter",
        )


def test_continuous_kf_plate_handles_different_observation_masks():
    times = jnp.array([0.0, 0.1])
    observations = jnp.array(
        [[[0.4, jnp.nan], [jnp.nan, jnp.nan]], [[jnp.nan, -0.2], [0.3, 0.1]]]
    )
    dynamics = dsx.LTI_continuous(
        A=jnp.array([[-0.2]]),
        L=jnp.array([[0.15]]),
        H=jnp.array([[1.0], [0.5]]),
        R=jnp.array([[0.3, 0.15], [0.15, 0.4]]),
    )

    def condition(y):
        return dsx.condition("f", dynamics, obs_times=times, obs_values=y)

    with Filter(ContinuousTimeKFConfig()):
        expected = [condition(y).marginal_loglik for y in observations]
        with dsx.plate("members", 2):
            result = condition(observations)

    assert jnp.allclose(result.marginal_loglik, jnp.asarray(expected))
