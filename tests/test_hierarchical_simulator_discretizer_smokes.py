"""Smoke tests for hierarchical plate-aware simulator + discretizer behavior."""

import itertools
import logging
import re

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, trace

import dynestyx as dsx
from dynestyx import (
    DiscreteTimeSimulator,
    Discretizer,
    Filter,
    LatentPathBuilder,
    ODESimulator,
    SDESimulator,
)
from dynestyx.configs.filters import (
    ContinuousTimeDPFConfig,
    ContinuousTimeEnKFConfig,
    EKFConfig,
    HMMConfig,
    KFConfig,
    PFConfig,
)
from dynestyx.configs.simulator import SDESimulatorConfig
from dynestyx.models import (
    ContinuousTimeStateEvolution,
    DiracIdentityObservation,
    DynamicalModel,
    FullDiffusion,
    GaussianStateEvolution,
    LinearGaussianObservation,
)
from dynestyx.models.drifts import AffineDrift
from dynestyx.models.lti_dynamics import LTI_continuous, LTI_discrete
from tests.test_utils import (
    assert_finite,
    assert_trace_sites_exist_and_field_all_finite,
)


def _plate_discrete_lti_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    state_dim = 2
    Q = 0.1 * jnp.eye(state_dim)
    H = jnp.array([[1.0, 0.0]])
    R = jnp.array([[0.25]])

    with dsx.plate("trajectories", M):
        alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
        A_base = jnp.array([[0.0, 0.1], [0.1, 0.8]])
        A = jnp.repeat(A_base[None], M, axis=0).at[:, 0, 0].set(alpha)
        dynamics = LTI_discrete(A=A, Q=Q, H=H, R=R)
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


def _nested_plate_discrete_lti_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    G=2,
    M=2,
):
    state_dim = 2
    # Explicit plate axes disambiguate the shared 2 x 2 covariance.
    Q = jnp.broadcast_to(0.1 * jnp.eye(state_dim), (M, G, state_dim, state_dim))
    H = jnp.array([[1.0, 0.0]])
    R = jnp.array([[0.25]])

    with dsx.plate("groups", G):
        beta = numpyro.sample("beta", dist.Normal(0.0, 0.2))
        with dsx.plate("trajectories", M):
            alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
            A_base = jnp.array([[0.0, 0.1], [0.1, 0.8]])
            A = jnp.broadcast_to(A_base, (M, G, 2, 2)).copy()
            A = A.at[:, :, 0, 0].set(alpha)
            A = A.at[:, :, 1, 1].set(0.8 + beta[None, :])
            dynamics = LTI_discrete(A=A, Q=Q, H=H, R=R)
            dsx.sample(
                "f",
                dynamics,
                obs_times=obs_times,
                obs_values=obs_values,
                predict_times=predict_times,
            )


def _plate_previous_transition_model(
    *,
    predict_times,
    ctrl_times,
    ctrl_values,
    M=2,
):
    state_dim = 2
    Q = 0.1 * jnp.eye(state_dim)
    H = jnp.array([[1.0, 0.0]])
    R = jnp.array([[0.25]])
    B = jnp.ones((state_dim, 1))

    with dsx.plate("trajectories", M):
        alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
        A_base = jnp.array([[0.0, 0.1], [0.1, 0.8]])
        A = jnp.repeat(A_base[None], M, axis=0).at[:, 0, 0].set(alpha)
        base = LTI_discrete(A=A, Q=Q, H=H, R=R, B=B)
        dynamics = DynamicalModel(
            initial_condition=base.initial_condition,
            state_evolution=base.state_evolution,
            observation_model=base.observation_model,
            control_dim=base.control_dim,
            observation_control_alignment="previous_transition",
        )
        dsx.sample(
            "f",
            dynamics,
            ctrl_times=ctrl_times,
            ctrl_values=ctrl_values,
            predict_times=predict_times,
        )


def _plate_continuous_sde_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    with dsx.plate("trajectories", M):
        alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
        A_base = jnp.array([[0.0, 0.1], [-0.05, -0.6]])
        A = jnp.repeat(A_base[None], M, axis=0).at[:, 0, 0].set(-alpha)
        L = 0.2 * jnp.eye(2)
        H = jnp.array([[1.0, 0.0]])
        R = jnp.array([[0.25]])
        dynamics = LTI_continuous(A=A, L=L, H=H, R=R)
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


def _plate_continuous_ode_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    with dsx.plate("trajectories", M):
        alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
        A_base = jnp.array([[0.0, 0.1], [-0.05, -0.6]])
        A = jnp.repeat(A_base[None], M, axis=0).at[:, 0, 0].set(-alpha)
        drift = AffineDrift(A=A)
        dynamics = DynamicalModel(
            control_dim=0,
            initial_condition=dist.MultivariateNormal(
                loc=jnp.zeros(2), covariance_matrix=jnp.eye(2)
            ),
            state_evolution=ContinuousTimeStateEvolution(drift=drift),
            observation_model=LinearGaussianObservation(
                H=jnp.array([[1.0, 0.0]]), R=jnp.array([[0.25]])
            ),
        )
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


def _plate_hmm_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    K = 2
    trans = jnp.array([[0.9, 0.1], [0.2, 0.8]])
    means = jnp.array([-1.0, 1.0])

    dynamics = DynamicalModel(
        control_dim=0,
        initial_condition=dist.Categorical(probs=jnp.ones(K) / K),
        state_evolution=lambda x, u, t_now, t_next: dist.Categorical(probs=trans[x]),
        observation_model=lambda x, u, t: dist.Normal(means[x], 0.3),
    )
    with dsx.plate("trajectories", M):
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


class _PlateNonlinearTransition(eqx.Module):
    beta: jnp.ndarray

    def __call__(self, x, u, t_now, t_next):
        return 0.75 * x + self.beta * jnp.tanh(x)


class _PlateLinearTransition(eqx.Module):
    A: jnp.ndarray

    def __call__(self, x, u, t_now, t_next):
        return x @ jnp.swapaxes(self.A, -1, -2)


def _plate_nonlinear_discrete_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    with dsx.plate("trajectories", M):
        beta_raw = numpyro.sample("beta_raw", dist.Normal(0.0, 0.4))
        beta = 0.8 * (jnp.tanh(beta_raw) / 2.0)
        dynamics = DynamicalModel(
            control_dim=0,
            initial_condition=dist.MultivariateNormal(
                loc=jnp.zeros(1), covariance_matrix=0.2 * jnp.eye(1)
            ),
            state_evolution=GaussianStateEvolution(
                F=_PlateNonlinearTransition(beta=beta),
                cov=0.05 * jnp.eye(1),
            ),
            observation_model=LinearGaussianObservation(
                H=jnp.array([[1.0]]), R=jnp.array([[0.1]])
            ),
        )
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


def _make_obs_values(shape, dtype=jnp.float32):
    return jnp.zeros(shape, dtype=dtype)


@pytest.mark.parametrize("source", ["diffrax", "em_scan"])
def test_plate_forward_discrete_ode_sde_shapes(source):
    t = jnp.arange(5.0)

    with DiscreteTimeSimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(0)):
            _plate_discrete_lti_model(predict_times=t, M=2)
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_times",
        "f_states",
        "f_observations",
        where="plate discrete forward trace",
        expected_shapes={
            "f_times": (2, 1, len(t)),
            "f_states": (2, 1, len(t), 2),
            "f_observations": (2, 1, len(t), 1),
        },
    )

    with ODESimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(1)):
            _plate_continuous_ode_model(predict_times=t, M=2)
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_times",
        "f_states",
        "f_observations",
        where="plate ODE forward trace",
        expected_shapes={
            "f_times": (2, 1, len(t)),
            "f_states": (2, 1, len(t), 2),
            "f_observations": (2, 1, len(t), 1),
        },
    )

    with SDESimulator(simulator_config=SDESimulatorConfig(source=source)):
        with trace() as tr, seed(rng_seed=jr.PRNGKey(2)):
            _plate_continuous_sde_model(predict_times=t, M=2)
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_times",
        "f_states",
        "f_observations",
        where="plate SDE forward trace",
        expected_shapes={
            "f_times": (2, 1, len(t)),
            "f_states": (2, 1, len(t), 2),
            "f_observations": (2, 1, len(t), 1),
        },
    )


def test_plate_previous_transition_slices_the_time_axis():
    predict_times = jnp.array([[0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0]])
    ctrl_times = predict_times[..., :-1]
    ctrl_values = jnp.ones((*ctrl_times.shape, 1))

    with DiscreteTimeSimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(0)):
            _plate_previous_transition_model(
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    # Shapes alone would pass on NaN-filled arrays, so check finiteness too.
    for site, shape in [
        ("f_times", (2, 1, 4)),
        ("f_states", (2, 1, 4, 2)),
        ("f_observations", (2, 1, 3, 1)),
        ("f_controls", (2, 1, 3, 1)),
        ("f_obs_times", (2, 1, 3)),
        ("f_ctrl_times", (2, 1, 3)),
    ]:
        assert_finite(tr[site]["value"], shape, where=site)


def test_plate_conditioning_discrete_single_and_nested(caplog):
    t = jnp.arange(5.0)
    obs_single = _make_obs_values((2, len(t), 1))
    obs_nested = _make_obs_values((2, 2, len(t), 1))

    with DiscreteTimeSimulator(), caplog.at_level(logging.INFO, logger="dynestyx"):
        with trace() as tr, seed(rng_seed=jr.PRNGKey(3)):
            _plate_discrete_lti_model(obs_times=t, obs_values=obs_single, M=2)
    assert re.search("KFConfig", caplog.text)
    assert_finite(tr["f_marginal_log_likelihood"]["fn"].log_factor, (2,))

    with DiscreteTimeSimulator(), caplog.at_level(logging.INFO, logger="dynestyx"):
        with trace() as tr, seed(rng_seed=jr.PRNGKey(4)):
            _nested_plate_discrete_lti_model(
                obs_times=t, obs_values=obs_nested, G=2, M=2
            )
    assert re.search("KFConfig", caplog.text)
    assert_finite(tr["f_marginal_log_likelihood"]["fn"].log_factor, (2, 2))


def test_plate_conditioning_ode_single(caplog):
    t = jnp.linspace(0.0, 0.4, 5)
    obs = _make_obs_values((2, len(t), 1))
    with ODESimulator(), caplog.at_level(logging.INFO, logger="dynestyx"):
        with trace() as tr, seed(rng_seed=jr.PRNGKey(5)):
            _plate_continuous_ode_model(obs_times=t, obs_values=obs, M=2)
    assert re.search("ODEFlowConfig", caplog.text)
    assert_finite(tr["f_marginal_log_likelihood"]["fn"].log_factor, (2,))


def test_plate_nonlinear_discrete_single_sample_under_plate():
    t = jnp.arange(6.0)

    with DiscreteTimeSimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(16)):
            _plate_nonlinear_discrete_model(predict_times=t, M=2)
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_times",
        "f_states",
        "f_observations",
        where="plate nonlinear discrete forward trace",
        expected_shapes={
            "f_times": (2, 1, len(t)),
            "f_states": (2, 1, len(t), 1),
            "f_observations": (2, 1, len(t), 1),
        },
    )

    obs = tr["f_observations"]["value"][:, 0]
    with DiscreteTimeSimulator():
        with Filter(filter_config=EKFConfig(filter_source="cd_dynamax")):
            with trace() as tr, seed(rng_seed=jr.PRNGKey(17)):
                _plate_nonlinear_discrete_model(
                    obs_times=t,
                    obs_values=obs,
                    predict_times=t,
                    M=2,
                )
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_predicted_times",
        "f_predicted_states",
        where="plate nonlinear discrete rollout trace",
        expected_shapes={
            "f_predicted_times": (2, 1, len(t)),
            "f_predicted_states": (2, 1, len(t), 1),
        },
    )


def test_plate_sde_conditioning_supplies_default_filter(caplog):
    t = jnp.linspace(0.0, 0.4, 5)
    obs = _make_obs_values((2, len(t), 1))
    with SDESimulator(), caplog.at_level(logging.INFO, logger="dynestyx"):
        with trace() as tr, seed(rng_seed=jr.PRNGKey(6)):
            _plate_continuous_sde_model(obs_times=t, obs_values=obs, M=2)
    assert re.search("KFConfig", caplog.text)
    assert_finite(tr["f_marginal_log_likelihood"]["fn"].log_factor, (2,))


def test_plate_rollout_discrete_gaussian_pf_hmm():
    obs_times = jnp.arange(4.0)
    predict_times = jnp.arange(6.0)
    obs_gaussian = _make_obs_values((2, len(obs_times), 1))
    obs_hmm = _make_obs_values((2, len(obs_times)))

    with DiscreteTimeSimulator():
        with Filter(filter_config=KFConfig(filter_source="cd_dynamax")):
            with trace() as tr, seed(rng_seed=jr.PRNGKey(7)):
                _plate_discrete_lti_model(
                    obs_times=obs_times,
                    obs_values=obs_gaussian,
                    predict_times=predict_times,
                    M=2,
                )
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_predicted_times",
        "f_predicted_states",
        where="plate Gaussian rollout trace",
        expected_shapes={
            "f_predicted_times": (2, 1, len(predict_times)),
            "f_predicted_states": (2, 1, len(predict_times), 2),
        },
    )

    with DiscreteTimeSimulator():
        with Filter(
            filter_config=PFConfig(
                n_particles=20,
                ess_threshold_ratio=0.5,
                crn_seed=jr.PRNGKey(0),
            )
        ):
            with trace() as tr, seed(rng_seed=jr.PRNGKey(8)):
                _plate_discrete_lti_model(
                    obs_times=obs_times,
                    obs_values=obs_gaussian,
                    predict_times=predict_times,
                    M=2,
                )
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_predicted_times",
        "f_predicted_states",
        where="plate PF rollout trace",
        expected_shapes={
            "f_predicted_times": (2, 1, len(predict_times)),
            "f_predicted_states": (2, 1, len(predict_times), 2),
        },
    )

    with DiscreteTimeSimulator():
        with Filter(filter_config=HMMConfig()):
            with trace() as tr, seed(rng_seed=jr.PRNGKey(9)):
                _plate_hmm_model(
                    obs_times=obs_times,
                    obs_values=obs_hmm,
                    predict_times=predict_times,
                    M=2,
                )
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_predicted_times",
        "f_predicted_states",
        where="plate HMM rollout trace",
        expected_shapes={
            "f_predicted_times": (2, 1, len(predict_times)),
            "f_predicted_states": (2, 1, len(predict_times), 1),
        },
    )


def test_plate_rollout_discrete_cuthbert_kf_keeps_filtered_time_alignment():
    obs_times = jnp.arange(4.0)
    predict_times = jnp.arange(6.0)
    obs_gaussian = _make_obs_values((2, len(obs_times), 1))

    with DiscreteTimeSimulator():
        with Filter(filter_config=KFConfig(filter_source="cuthbert")):
            with trace() as tr, seed(rng_seed=jr.PRNGKey(18)):
                _plate_discrete_lti_model(
                    obs_times=obs_times,
                    obs_values=obs_gaussian,
                    predict_times=predict_times,
                    M=2,
                )

    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_predicted_times",
        "f_predicted_states",
        where="plate cuthbert rollout trace",
        expected_shapes={
            "f_predicted_times": (2, 1, len(predict_times)),
            "f_predicted_states": (2, 1, len(predict_times), 2),
        },
    )
    assert jnp.array_equal(tr["f_predicted_times"]["value"][0, 0], predict_times)


def test_plate_rollout_continuous_gaussian_and_dpf():
    obs_times = jnp.linspace(0.0, 0.3, 4)
    predict_times = jnp.linspace(0.0, 0.5, 6)
    obs = _make_obs_values((2, len(obs_times), 1))

    with SDESimulator():
        with Filter(
            filter_config=ContinuousTimeEnKFConfig(
                n_particles=15,
                crn_seed=jr.PRNGKey(0),
            )
        ):
            with trace() as tr, seed(rng_seed=jr.PRNGKey(10)):
                _plate_continuous_sde_model(
                    obs_times=obs_times,
                    obs_values=obs,
                    predict_times=predict_times,
                    M=2,
                )
    assert_finite(
        tr["f_predicted_times"]["value"],
        (2, 1, len(predict_times)),
        where="tr['f_predicted_times']['value']",
    )
    assert_finite(
        tr["f_predicted_states"]["value"],
        (2, 1, len(predict_times), 2),
        where="tr['f_predicted_states']['value']",
    )

    with SDESimulator():
        with Filter(
            filter_config=ContinuousTimeDPFConfig(
                n_particles=20,
                crn_seed=jr.PRNGKey(0),
            )
        ):
            with trace() as tr, seed(rng_seed=jr.PRNGKey(11)):
                _plate_continuous_sde_model(
                    obs_times=obs_times,
                    obs_values=obs,
                    predict_times=predict_times,
                    M=2,
                )
    assert_finite(
        tr["f_predicted_times"]["value"],
        (2, 1, len(predict_times)),
        where="tr['f_predicted_times']['value']",
    )
    assert_finite(
        tr["f_predicted_states"]["value"],
        (2, 1, len(predict_times), 2),
        where="tr['f_predicted_states']['value']",
    )


def _plate_continuous_for_discretizer_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    with dsx.plate("trajectories", M):
        alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
        A_base = jnp.array([[0.0, 0.1], [-0.05, -0.6]])
        A = jnp.repeat(A_base[None], M, axis=0).at[:, 0, 0].set(-alpha)
        L = 0.2 * jnp.eye(2)
        H = jnp.array([[1.0, 0.0]])
        R = jnp.array([[0.25]])
        dynamics = LTI_continuous(A=A, L=L, H=H, R=R)
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


def _nested_plate_continuous_for_discretizer_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    G=2,
    M=2,
):
    with dsx.plate("groups", G):
        beta = numpyro.sample("beta", dist.Uniform(0.0, 0.3))
        with dsx.plate("trajectories", M):
            alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
            A_base = jnp.array([[0.0, 0.1], [-0.05, -0.6]])
            A = jnp.broadcast_to(A_base, (M, G, 2, 2)).copy()
            A = A.at[:, :, 0, 0].set(-alpha)
            A = A.at[:, :, 1, 1].set(-(0.6 + beta[None, :]))
            L = 0.2 * jnp.eye(2)
            H = jnp.array([[1.0, 0.0]])
            R = jnp.array([[0.25]])
            dynamics = LTI_continuous(A=A, L=L, H=H, R=R)
            dsx.sample(
                "f",
                dynamics,
                obs_times=obs_times,
                obs_values=obs_values,
                predict_times=predict_times,
            )


def _plate_discrete_dirac_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    state_dim = 2
    Q = 0.1 * jnp.eye(state_dim)

    with dsx.plate("trajectories", M):
        alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
        A_base = jnp.array([[0.0, 0.1], [0.1, 0.8]])
        A = jnp.repeat(A_base[None], M, axis=0).at[:, 0, 0].set(alpha)
        dynamics = DynamicalModel(
            control_dim=0,
            initial_condition=dist.MultivariateNormal(
                loc=jnp.zeros(state_dim), covariance_matrix=jnp.eye(state_dim)
            ),
            state_evolution=GaussianStateEvolution(
                F=_PlateLinearTransition(A=A), cov=Q
            ),
            observation_model=DiracIdentityObservation(),
        )
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


def _nested_plate_discrete_dirac_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    G=2,
    M=2,
):
    state_dim = 2
    Q = 0.1 * jnp.eye(state_dim)

    with dsx.plate("groups", G):
        beta = numpyro.sample("beta", dist.Normal(0.0, 0.2))
        with dsx.plate("trajectories", M):
            alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
            A_base = jnp.array([[0.0, 0.1], [0.1, 0.8]])
            A = jnp.broadcast_to(A_base, (M, G, 2, 2)).copy()
            A = A.at[:, :, 0, 0].set(alpha)
            A = A.at[:, :, 1, 1].set(0.8 + beta[None, :])
            dynamics = DynamicalModel(
                control_dim=0,
                initial_condition=dist.MultivariateNormal(
                    loc=jnp.zeros(state_dim), covariance_matrix=jnp.eye(state_dim)
                ),
                state_evolution=GaussianStateEvolution(
                    F=_PlateLinearTransition(A=A), cov=Q
                ),
                observation_model=DiracIdentityObservation(),
            )
            dsx.sample(
                "f",
                dynamics,
                obs_times=obs_times,
                obs_values=obs_values,
                predict_times=predict_times,
            )


def _plate_continuous_dirac_for_discretizer_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    M=2,
):
    with dsx.plate("trajectories", M):
        alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
        A_base = jnp.array([[0.0, 0.1], [-0.05, -0.6]])
        A = jnp.repeat(A_base[None], M, axis=0).at[:, 0, 0].set(-alpha)
        L = 0.2 * jnp.eye(2)
        dynamics = DynamicalModel(
            control_dim=0,
            initial_condition=dist.MultivariateNormal(
                loc=jnp.zeros(2), covariance_matrix=jnp.eye(2)
            ),
            state_evolution=ContinuousTimeStateEvolution(
                drift=AffineDrift(A=A), diffusion=FullDiffusion(lambda x, u, t: L)
            ),
            observation_model=DiracIdentityObservation(),
        )
        dsx.sample(
            "f",
            dynamics,
            obs_times=obs_times,
            obs_values=obs_values,
            predict_times=predict_times,
        )


def _nested_plate_continuous_dirac_for_discretizer_model(
    obs_times=None,
    obs_values=None,
    predict_times=None,
    G=2,
    M=2,
):
    with dsx.plate("groups", G):
        beta = numpyro.sample("beta", dist.Uniform(0.0, 0.3))
        with dsx.plate("trajectories", M):
            alpha = numpyro.sample("alpha", dist.Uniform(0.1, 0.8))
            A_base = jnp.array([[0.0, 0.1], [-0.05, -0.6]])
            A = jnp.broadcast_to(A_base, (M, G, 2, 2)).copy()
            A = A.at[:, :, 0, 0].set(-alpha)
            A = A.at[:, :, 1, 1].set(-(0.6 + beta[None, :]))
            L = 0.2 * jnp.eye(2)
            dynamics = DynamicalModel(
                control_dim=0,
                initial_condition=dist.MultivariateNormal(
                    loc=jnp.zeros(2), covariance_matrix=jnp.eye(2)
                ),
                state_evolution=ContinuousTimeStateEvolution(
                    drift=AffineDrift(A=A), diffusion=FullDiffusion(lambda x, u, t: L)
                ),
                observation_model=DiracIdentityObservation(),
            )
            dsx.sample(
                "f",
                dynamics,
                obs_times=obs_times,
                obs_values=obs_values,
                predict_times=predict_times,
            )


def _assert_hierarchical_dirac_shapes_and_finite(tr, plate_shape, t, state_dim):
    states = tr["f_states"]["value"]
    observations = tr["f_observations"]["value"]
    expected = plate_shape + (1, len(t), state_dim)
    assert_finite(states, expected, where="hierarchical Dirac states")
    assert_finite(observations, expected, where="hierarchical Dirac observations")
    assert jnp.allclose(states, observations)


def _assert_hierarchical_dirac_latent_shapes_and_finite(tr, plate_shape, t, state_dim):
    for plate_idx in itertools.product(*[range(size) for size in plate_shape]):
        member_name = f"f_p{'_'.join(str(i) for i in plate_idx)}"
        state_path = tr[f"{member_name}_state_path"]["value"]
        state_path_times = tr[f"{member_name}_state_path_times"]["value"]
        joint_log_prob = tr[f"{member_name}_joint_log_prob"]["value"]
        assert_finite(
            state_path, (len(t), state_dim), where=f"{member_name} state_path"
        )
        assert_finite(
            state_path_times, (len(t),), where=f"{member_name} state_path_times"
        )
        assert_finite(joint_log_prob, (), where=f"{member_name} joint_log_prob")


def _squeeze_n_sim_axis(observations, plate_ndim):
    return jnp.squeeze(observations, axis=plate_ndim)


def test_plate_discretizer_forward_and_rollout():
    obs_times = jnp.arange(4.0)
    predict_times = jnp.arange(6.0)

    with DiscreteTimeSimulator():
        with Discretizer():
            with trace() as tr, seed(rng_seed=jr.PRNGKey(12)):
                _plate_continuous_for_discretizer_model(predict_times=obs_times, M=2)
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_times",
        "f_states",
        "f_observations",
        where="plate discretizer forward trace",
        expected_shapes={"f_times": (2, 1, len(obs_times))},
    )
    obs = tr["f_observations"]["value"][:, 0]

    with DiscreteTimeSimulator():
        with Filter(filter_config=EKFConfig(filter_source="cuthbert")):
            with Discretizer():
                with trace() as tr, seed(rng_seed=jr.PRNGKey(13)):
                    _plate_continuous_for_discretizer_model(
                        obs_times=obs_times,
                        obs_values=obs,
                        predict_times=predict_times,
                        M=2,
                    )
    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_predicted_times",
        "f_predicted_states",
        where="plate discretizer rollout trace",
        expected_shapes={
            "f_predicted_times": (2, 1, len(predict_times)),
            "f_predicted_states": (2, 1, len(predict_times), 2),
        },
    )


def test_nested_plate_discretizer_forward_shapes():
    obs_times = jnp.arange(4.0)

    with DiscreteTimeSimulator():
        with Discretizer():
            with trace() as tr, seed(rng_seed=jr.PRNGKey(19)):
                _nested_plate_continuous_for_discretizer_model(
                    predict_times=obs_times, G=2, M=2
                )

    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_times",
        "f_states",
        "f_observations",
        where="nested plate discretizer forward trace",
        expected_shapes={
            "f_times": (2, 2, 1, len(obs_times)),
            "f_states": (2, 2, 1, len(obs_times), 2),
            "f_observations": (2, 2, 1, len(obs_times), 1),
        },
    )


def test_nested_plate_discretizer_filter_rollout_shapes():
    obs_times = jnp.arange(4.0)
    predict_times = jnp.arange(6.0)

    with DiscreteTimeSimulator():
        with Discretizer():
            with trace() as tr, seed(rng_seed=jr.PRNGKey(20)):
                _nested_plate_continuous_for_discretizer_model(
                    predict_times=obs_times, G=2, M=2
                )
    obs = tr["f_observations"]["value"][:, :, 0]

    with DiscreteTimeSimulator():
        with Filter(
            filter_config=EKFConfig(
                filter_source="cuthbert", record_marginal_loglik=True
            )
        ):
            with Discretizer():
                with trace() as tr, seed(rng_seed=jr.PRNGKey(21)):
                    _nested_plate_continuous_for_discretizer_model(
                        obs_times=obs_times,
                        obs_values=obs,
                        predict_times=predict_times,
                        G=2,
                        M=2,
                    )

    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_predicted_times",
        "f_predicted_states",
        "f_marginal_loglik",
        where="nested plate discretizer rollout trace",
        expected_shapes={
            "f_predicted_times": (2, 2, 1, len(predict_times)),
            "f_predicted_states": (2, 2, 1, len(predict_times), 2),
            "f_marginal_loglik": (2, 2),
        },
    )
    assert jnp.array_equal(tr["f_predicted_times"]["value"][0, 0, 0], predict_times)


def test_nested_plate_continuous_sde_enkf_shapes():
    # Exercises the vmap (continuous-time filter) path with the nested SHARED
    # (2, 2) diffusion coefficient whose shape collides with the (2, 2) plate
    # sizes; the coefficient must be classified as shared (not sliced/vmapped).
    obs_times = jnp.linspace(0.0, 1.5, 4)

    with SDESimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(31)):
            _nested_plate_continuous_for_discretizer_model(
                predict_times=obs_times, G=2, M=2
            )
    obs = tr["f_observations"]["value"][:, :, 0]

    with Filter(
        filter_config=ContinuousTimeEnKFConfig(
            record_marginal_loglik=True,
            n_particles=8,
            crn_seed=jr.PRNGKey(32),
        )
    ):
        with trace() as tr, seed(rng_seed=jr.PRNGKey(33)):
            _nested_plate_continuous_for_discretizer_model(
                obs_times=obs_times,
                obs_values=obs,
                G=2,
                M=2,
            )

    assert_trace_sites_exist_and_field_all_finite(
        tr,
        "f_marginal_loglik",
        where="nested plate continuous SDE EnKF trace",
        expected_shapes={"f_marginal_loglik": (2, 2)},
    )


def test_plate_discrete_dirac_forward_and_conditioning_shapes():
    t = jnp.arange(4.0)

    with DiscreteTimeSimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(22)):
            _plate_discrete_dirac_model(predict_times=t, M=2)
    _assert_hierarchical_dirac_shapes_and_finite(tr, (2,), t, state_dim=2)
    obs = _squeeze_n_sim_axis(tr["f_observations"]["value"], plate_ndim=1)

    with LatentPathBuilder():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(23)):
            _plate_discrete_dirac_model(obs_times=t, obs_values=obs, M=2)
    _assert_hierarchical_dirac_latent_shapes_and_finite(tr, (2,), t, state_dim=2)


@pytest.mark.xfail(
    strict=True,
    reason="Nested plate discrete Dirac rollout currently emits NaNs in states.",
)
def test_nested_plate_discrete_dirac_forward_and_conditioning_shapes():
    t = jnp.arange(4.0)

    with DiscreteTimeSimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(24)):
            _nested_plate_discrete_dirac_model(predict_times=t, G=2, M=2)
    _assert_hierarchical_dirac_shapes_and_finite(tr, (2, 2), t, state_dim=2)
    obs = _squeeze_n_sim_axis(tr["f_observations"]["value"], plate_ndim=2)

    with LatentPathBuilder():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(25)):
            _nested_plate_discrete_dirac_model(obs_times=t, obs_values=obs, G=2, M=2)
    _assert_hierarchical_dirac_latent_shapes_and_finite(tr, (2, 2), t, state_dim=2)


def test_plate_discretized_dirac_forward_and_conditioning_shapes():
    t = jnp.arange(0.0, 0.4, 0.1)

    with DiscreteTimeSimulator():
        with Discretizer():
            with trace() as tr, seed(rng_seed=jr.PRNGKey(26)):
                _plate_continuous_dirac_for_discretizer_model(predict_times=t, M=2)
    _assert_hierarchical_dirac_shapes_and_finite(tr, (2,), t, state_dim=2)
    obs = _squeeze_n_sim_axis(tr["f_observations"]["value"], plate_ndim=1)

    with LatentPathBuilder():
        with Discretizer():
            with trace() as tr, seed(rng_seed=jr.PRNGKey(27)):
                _plate_continuous_dirac_for_discretizer_model(
                    obs_times=t, obs_values=obs, M=2
                )
    _assert_hierarchical_dirac_latent_shapes_and_finite(tr, (2,), t, state_dim=2)


def test_nested_plate_discretized_dirac_forward_and_conditioning_shapes():
    t = jnp.arange(0.0, 0.4, 0.1)

    with DiscreteTimeSimulator():
        with Discretizer():
            with trace() as tr, seed(rng_seed=jr.PRNGKey(28)):
                _nested_plate_continuous_dirac_for_discretizer_model(
                    predict_times=t, G=2, M=2
                )
    _assert_hierarchical_dirac_shapes_and_finite(tr, (2, 2), t, state_dim=2)
    obs = _squeeze_n_sim_axis(tr["f_observations"]["value"], plate_ndim=2)

    with LatentPathBuilder():
        with Discretizer():
            with trace() as tr, seed(rng_seed=jr.PRNGKey(29)):
                _nested_plate_continuous_dirac_for_discretizer_model(
                    obs_times=t, obs_values=obs, G=2, M=2
                )
    _assert_hierarchical_dirac_latent_shapes_and_finite(tr, (2, 2), t, state_dim=2)


def _non_plate_discrete_model(predict_times=None):
    Q = 0.1 * jnp.eye(2)
    H = jnp.array([[1.0, 0.0]])
    R = jnp.array([[0.25]])
    A = jnp.array([[0.3, 0.1], [0.1, 0.8]])
    dynamics = LTI_discrete(A=A, Q=Q, H=H, R=R)
    dsx.sample("f", dynamics, predict_times=predict_times)


def test_sample_site_parity_plate_and_non_plate():
    t = jnp.arange(4.0)

    with DiscreteTimeSimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(14)):
            _non_plate_discrete_model(predict_times=t)
    assert "f_x_0" in tr
    assert "f_observations" in tr

    with DiscreteTimeSimulator():
        with trace() as tr, seed(rng_seed=jr.PRNGKey(15)):
            _plate_discrete_lti_model(predict_times=t, M=2)
    member_x0_sites = [k for k in tr if re.fullmatch(r"f_p\d+_x_0", k)]
    assert not member_x0_sites
    assert "f_x_0" in tr
    assert "f_observations" in tr
