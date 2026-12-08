"""Tests for dsx.condition (standalone, no numpyro) and dsx.sample (numpyro model)."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist
import optax
import pytest

import dynestyx as dsx
from dynestyx.configs.filters import EnKFConfig, KFConfig
from dynestyx.inference.filters import Filter
from dynestyx.types import ConditionedResult
from tests.test_utils import assert_finite


def _make_lti_dynamics(alpha):
    return dsx.LTI_discrete(
        A=jnp.array([[alpha, 0.1], [0.1, 0.8]]),
        Q=0.1 * jnp.eye(2),
        H=jnp.array([[1.0, 0.0]]),
        R=jnp.array([[0.25]]),
    )


def _make_data():
    obs_times = jnp.arange(0.0, 10.0, 1.0)
    key = jr.PRNGKey(42)
    obs_values = jr.normal(key, (len(obs_times), 1))
    return obs_times, obs_values


def _make_dirac_ode_dynamics():
    return dsx.DynamicalModel(
        control_dim=0,
        initial_condition=dist.Normal(0.0, 1.0),
        state_evolution=dsx.ContinuousTimeStateEvolution(
            drift=lambda x, u, t: -0.1 * x
        ),
        observation_model=dsx.DiracIdentityObservation(),
    )


# --- dsx.condition tests (standalone, no numpyro) ---


def test_infer_returns_infer_result():
    """dsx.condition under Filter returns a ConditionedResult."""
    obs_times, obs_values = _make_data()
    dynamics = _make_lti_dynamics(0.5)

    with Filter(filter_config=KFConfig(filter_source="cuthbert")):
        result = dsx.condition(
            "f", dynamics, obs_times=obs_times, obs_values=obs_values
        )

    assert isinstance(result, ConditionedResult)
    assert result.marginal_loglik is not None
    assert_finite(result.marginal_loglik, (), where="marginal_loglik")
    assert result.states is not None
    assert_finite(
        getattr(result.states, "mean"), (len(obs_times), 2), where="filtered mean"
    )
    assert_finite(
        getattr(result.states, "chol_cov"),
        (len(obs_times), 2, 2),
        where="filtered chol_cov",
    )
    assert result.dists is not None
    assert result.times is not None
    assert_finite(result.times, obs_times.shape, where="times")
    assert jnp.array_equal(result.times, obs_times)
    assert result.evaluation_result is None


def test_plated_condition_returns_backend_filter_states():
    obs_times, obs_values = _make_data()
    dynamics = _make_lti_dynamics(0.5)

    with Filter(filter_config=KFConfig(filter_source="cuthbert")):
        unplated_result = dsx.condition(
            "unplated",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
        )

    with Filter(filter_config=KFConfig(filter_source="cuthbert")):
        with dsx.plate("members", 2):
            result = dsx.condition(
                "f",
                dynamics,
                obs_times=obs_times,
                obs_values=jnp.stack([obs_values, obs_values]),
            )

    assert result.marginal_loglik is not None
    assert_finite(result.marginal_loglik, (2,), where="result.marginal_loglik")
    assert type(result.states) is type(unplated_result.states)
    assert_finite(
        getattr(result.states, "mean"),
        (2, len(obs_times), 2),
        where="plated filtered mean",
    )
    assert_finite(
        getattr(result.states, "chol_cov"),
        (2, len(obs_times), 2, 2),
        where="plated filtered chol_cov",
    )


def test_infer_enkf_with_crn_seed():
    """dsx.condition works with EnKF and explicit crn_seed."""
    obs_times, obs_values = _make_data()
    dynamics = _make_lti_dynamics(0.5)

    with Filter(
        filter_config=EnKFConfig(n_particles=16, crn_seed=jr.PRNGKey(0)),
    ):
        result = dsx.condition(
            "f", dynamics, obs_times=obs_times, obs_values=obs_values
        )

    assert isinstance(result, ConditionedResult)
    assert result.marginal_loglik is not None
    assert_finite(result.marginal_loglik, (), where="marginal_loglik")
    assert result.states is not None
    assert_finite(
        getattr(result.states, "mean"), (len(obs_times), 2), where="EnKF mean"
    )
    assert_finite(
        getattr(result.states, "ensemble"),
        (len(obs_times), 16, 2),
        where="EnKF ensemble",
    )


def test_filter_rejects_already_conditioned_result():
    obs_times, obs_values = _make_data()
    dynamics = _make_lti_dynamics(0.5)

    with pytest.raises(ValueError, match="already conditioned result"):
        with Filter(filter_config=KFConfig(filter_source="cuthbert")):
            with Filter(filter_config=KFConfig(filter_source="cuthbert")):
                dsx.condition(
                    "f",
                    dynamics,
                    obs_times=obs_times,
                    obs_values=obs_values,
                )


def test_infer_optax_mle():
    """Use dsx.condition + optax to do MLE without numpyro."""
    obs_times, obs_values = _make_data()

    def neg_loglik(alpha):
        dynamics = _make_lti_dynamics(alpha)
        with Filter(filter_config=KFConfig(filter_source="cuthbert")):
            result = dsx.condition(
                "f", dynamics, obs_times=obs_times, obs_values=obs_values
            )
        assert result.marginal_loglik is not None
        return -result.marginal_loglik

    optimizer = optax.adam(1e-2)
    alpha = jnp.array(0.3)
    opt_state = optimizer.init(alpha)

    initial_loss = neg_loglik(alpha)
    assert_finite(initial_loss, (), where="initial loss")
    grad_fn = jax.grad(neg_loglik)

    for _ in range(20):
        grads = grad_fn(alpha)
        assert_finite(grads, (), where="loss gradient")
        updates, opt_state = optimizer.update(grads, opt_state)
        alpha = optax.apply_updates(alpha, updates)

    final_loss = neg_loglik(alpha)
    assert_finite(alpha, (), where="fitted alpha")
    assert_finite(final_loss, (), where="final loss")
    assert final_loss < initial_loss


def test_infer_does_not_register_numpyro_sites():
    """dsx.condition does NOT register numpyro sites — that's dsx.sample's job."""
    from numpyro.handlers import seed, trace

    obs_times, obs_values = _make_data()
    dynamics = _make_lti_dynamics(0.5)

    with trace() as tr, seed(rng_seed=jr.PRNGKey(0)):
        with Filter(filter_config=KFConfig(filter_source="cuthbert")):
            result = dsx.condition(
                "f", dynamics, obs_times=obs_times, obs_values=obs_values
            )

    assert isinstance(result, ConditionedResult)
    assert result.marginal_loglik is not None
    assert_finite(result.marginal_loglik, (), where="marginal_loglik")
    assert "f_marginal_loglik" not in tr
    assert "f_marginal_log_likelihood" not in tr


def test_filter_rejects_dirac_ode_inference():
    obs_times = jnp.array([0.0, 1.0, 2.0])
    obs_values = jnp.array([[0.1], [0.2], [0.3]])

    with pytest.raises(
        ValueError,
        match="Inference/scoring .* DiracIdentityObservation",
    ):
        with Filter(filter_config=EnKFConfig(n_particles=8, crn_seed=jr.PRNGKey(0))):
            dsx.condition(
                "f",
                _make_dirac_ode_dynamics(),
                obs_times=obs_times,
                obs_values=obs_values,
            )


# --- dsx.sample tests (numpyro model) ---


@pytest.mark.parametrize("record", [False, True])
def test_sample_registers_numpyro_sites(record):
    """dsx.sample registers numpyro sites via the callback."""
    from numpyro.handlers import seed, trace

    obs_times, obs_values = _make_data()
    dynamics = _make_lti_dynamics(0.5)

    with trace() as tr, seed(rng_seed=jr.PRNGKey(0)):
        with Filter(
            filter_config=KFConfig(
                filter_source="cuthbert", record_marginal_loglik=record
            )
        ):
            dsx.sample("f", dynamics, obs_times=obs_times, obs_values=obs_values)

    loglik = tr["f_marginal_log_likelihood"]["fn"].log_factor
    assert jnp.isfinite(loglik)
    assert ("f_marginal_loglik" in tr) == record
    if record:
        assert jnp.array_equal(tr["f_marginal_loglik"]["value"], loglik)
