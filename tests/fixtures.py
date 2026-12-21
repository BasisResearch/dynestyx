import os
from typing import Literal

import jax.numpy as jnp
import jax.random as jr
import pytest

# Global fixture profile switch:
# - Fast mode (default): minimize data length and particle cost for CI/dev loops.
# - Science mode: preserve longer trajectories used by science-grade tests.
_FAST_TESTS = os.environ.get("DYNESTYX_FAST_TESTS", "1").lower() not in {
    "0",
    "false",
    "no",
}


def _pick_profile_value(fast_value, science_value):
    return fast_value if _FAST_TESTS else science_value


def _profiled_arange(
    *, fast_stop: float, fast_step: float, science_stop: float, science_step: float
):
    return jnp.arange(
        start=0.0,
        stop=_pick_profile_value(fast_stop, science_stop),
        step=_pick_profile_value(fast_step, science_step),
    )


# Scale factor for particle filter particle counts.
_PF_PARTICLES_SCALE = float(os.environ.get("DYNESTYX_PF_PARTICLES_SCALE", "1.0"))
_MIN_PARTICLES = 8
_FAST_PARTICLE_CAP = int(os.environ.get("DYNESTYX_FAST_PARTICLE_CAP", "128"))


def _n_particles(base: int) -> int:
    n_particles = int(base * _PF_PARTICLES_SCALE)
    if _FAST_TESTS:
        n_particles = min(n_particles, _FAST_PARTICLE_CAP)
    return max(_MIN_PARTICLES, n_particles)


def _squeeze_sim_dims(arr):
    """Extract a single trajectory from a ``(num_samples, n_sim, T, ...)`` array.

    All fixture data is generated with ``num_samples=1`` and ``n_sim=1``, so
    ``arr[0, 0]`` is the canonical single-trajectory view.  The two leading
    singleton axes are dropped, leaving ``(T, ...)``.
    """
    return arr[0, 0]


def _normalize_synthetic(synthetic: dict) -> dict:
    """Add 'times', 'states', 'observations' aliases for deterministic sites.

    Simulators return ``(n_sim, T, ...)`` and Predictive adds a leading
    ``num_samples`` axis.  Fixtures always use ``num_samples=1, n_sim=1``, so
    we index ``[0, 0]`` to get a plain ``(T, ...)`` array for use as
    ``obs_values`` in conditioned models.
    """
    result = dict(synthetic)
    if "f_times" in result and "times" not in result:
        result["times"] = result["f_times"][0, 0]
    if "f_states" in result and "states" not in result:
        result["states"] = result["f_states"][0, 0]
    if "f_observations" in result and "observations" not in result:
        result["observations"] = result["f_observations"][0, 0]
    return result


from numpyro.infer import Predictive

from dynestyx import (
    DiscreteTimeSimulator,
    LatentPathBuilder,
    Simulator,
)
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
    UKFConfig,
)
from dynestyx.discretizers import Discretizer
from dynestyx.inference.filters import Filter
from dynestyx.inference.hmm_filters import HMMConfig
from tests.models import (
    continuous_time_deterministic_l63_model,
    continuous_time_LTI_gaussian,
    continuous_time_lti_simplified_model,
    continuous_time_potential_dynamics_model,
    continuous_time_stochastic_l63_model,
    continuous_time_stochastic_l63_model_dirac_obs,
    discrete_time_l63_model,
    discrete_time_lti_model,
    discrete_time_lti_simplified_model,
    hmm_model,
    jumpy_controls_model,
    jumpy_controls_model_ode,
    jumpy_controls_model_sde,
    stochastic_volatility,
)


@pytest.fixture(params=[False, True])
def data_conditioned_hmm(request):
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    # Set true parameters for synthetic data generation
    true_A = jnp.array([[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]])
    true_mu = jnp.array([-10.0, 0.0, 10.0])
    true_sigma = 0.5

    # ---------------------------------------------------------
    # Generate synthetic observations using Predictive
    # ---------------------------------------------------------
    # Generate observations at some times
    predict_times = _profiled_arange(
        fast_stop=4.0, fast_step=0.2, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"A": true_A, "mu": true_mu, "sigma": true_sigma}
    predictive = Predictive(
        hmm_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T,) after _normalize_synthetic

    # ---------------------------------------------------------
    # Build conditioned model
    # ---------------------------------------------------------
    def data_conditioned_model(*, record_marginal_loglik=False):
        with Filter(
            filter_config=HMMConfig(record_marginal_loglik=record_marginal_loglik)
        ):
            return hmm_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(params=[False, True])
def data_conditioned_discrete_time_l63(request):
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    # Set true parameters for synthetic data generation
    true_rho = 28.0

    # ---------------------------------------------------------
    # Generate synthetic observations using Predictive
    # ---------------------------------------------------------
    # Generate observations at some times
    predict_times = _profiled_arange(
        fast_stop=4.0, fast_step=0.2, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        discrete_time_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T, obs_dim) after _normalize_synthetic

    # ---------------------------------------------------------
    # Build conditioned model
    # ---------------------------------------------------------
    def data_conditioned_model():
        with LatentPathBuilder():
            return discrete_time_l63_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(params=[False, True])
def data_conditioned_discrete_time_l63_filter(request):
    """Discrete-time L63 model using Filter with EnKF."""
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    # Set true parameters for synthetic data generation
    true_rho = 28.0

    # Generate observations at some times
    predict_times = _profiled_arange(
        fast_stop=4.0, fast_step=0.2, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        discrete_time_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T, obs_dim) after _normalize_synthetic

    # Build conditioned model
    def data_conditioned_model(*, record_marginal_loglik=False):
        config = (
            EnKFConfig(record_marginal_loglik=True) if record_marginal_loglik else None
        )
        with Filter(filter_config=config):
            return discrete_time_l63_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(params=[False, True])
def data_conditioned_discrete_time_l63_filter_pf(request):
    """Discrete-time L63 model using Filter with bootstrap particle filter."""
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    # Set true parameters for synthetic data generation
    true_rho = 28.0

    # Generate observations at some times
    predict_times = _profiled_arange(
        fast_stop=4.0, fast_step=0.2, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        discrete_time_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T, obs_dim) after _normalize_synthetic

    # Build conditioned model
    def data_conditioned_model(*, record_marginal_loglik=False):
        with Filter(
            filter_config=PFConfig(
                n_particles=_n_particles(3_000),
                record_marginal_loglik=record_marginal_loglik,
            )
        ):
            return discrete_time_l63_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(
    params=[
        (False, "default"),
        (False, "EnKF"),
        # (False, "EKF"), EKF too bad :(
        # (False, "UKF"), UKF too bad :(
        (True, "default"),
        (True, "EnKF"),
        # (True, "EKF"), EKF too bad :(
        # (True, "UKF"), UKF too bad :(
    ]
)
def data_conditioned_continuous_time_stochastic_l63(request):
    use_controls, filter_type = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    true_rho = 28.0
    # ---------------------------------------------------------
    # Generate synthetic observations using Predictive
    # ---------------------------------------------------------
    # Generate observations at some times
    predict_times = _profiled_arange(
        fast_stop=4.0, fast_step=0.2, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_stochastic_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T, obs_dim) after _normalize_synthetic

    # ---------------------------------------------------------
    # Build conditioned model
    # ---------------------------------------------------------
    def data_conditioned_model(*, record_marginal_loglik=False):
        config = {
            "default": ContinuousTimeEnKFConfig(
                record_marginal_loglik=record_marginal_loglik
            ),
            "EnKF": ContinuousTimeEnKFConfig(
                record_marginal_loglik=record_marginal_loglik
            ),
        }[filter_type]
        with Filter(filter_config=config):
            return continuous_time_stochastic_l63_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls, filter_type


@pytest.fixture(params=[False, True])
def data_conditioned_continuous_time_l63_dpf(request):
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    true_rho = 28.0
    # ---------------------------------------------------------
    # Generate synthetic observations using Predictive
    # ---------------------------------------------------------
    # Generate observations at some times
    predict_times = _profiled_arange(
        fast_stop=4.0, fast_step=0.2, science_stop=20.0, science_step=0.1
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_stochastic_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T, obs_dim) after _normalize_synthetic

    # ---------------------------------------------------------
    # Build conditioned model
    # ---------------------------------------------------------
    def data_conditioned_model():
        with Filter(
            filter_config=ContinuousTimeDPFConfig(n_particles=_n_particles(1_000))
        ):
            return continuous_time_stochastic_l63_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(params=[False, True])
def data_conditioned_continuous_time_deterministic_l63(request):
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    true_rho = 28.0
    # ---------------------------------------------------------
    # Generate synthetic observations using Predictive
    # ---------------------------------------------------------
    # Generate observations at some times
    predict_times = _profiled_arange(
        fast_stop=0.5, fast_step=0.1, science_stop=2.0, science_step=0.001
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_deterministic_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T, obs_dim) after _normalize_synthetic

    # ---------------------------------------------------------
    # Build conditioned model (Filter + Simulator: avoids NUTS/Uniform tracer issue)
    # ---------------------------------------------------------
    def data_conditioned_model():
        with Filter(filter_config=ContinuousTimeEKFConfig()):
            return continuous_time_deterministic_l63_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(params=["drift_only", "grad_only", "both"])
def data_conditioned_continuous_time_potential_dynamics(request):
    mode = request.param
    rng_key = jr.PRNGKey(0)
    data_init_key, _solver_key, _mcmc_key, _pred_key = jr.split(rng_key, 4)

    predict_times = jnp.arange(start=0.0, stop=2.0, step=0.05)
    obs_times = predict_times

    true_params = {"alpha": jnp.array(0.8), "beta": jnp.array(0.6)}
    predictive = Predictive(
        continuous_time_potential_dynamics_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                mode=mode,
                predict_times=predict_times,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with Filter(filter_config=ContinuousTimeEKFConfig()):
            return continuous_time_potential_dynamics_model(
                mode=mode,
                obs_times=obs_times,
                obs_values=obs_values,
            )

    return data_conditioned_model, true_params, synthetic, mode


@pytest.fixture(params=[False, True])
def data_conditioned_stochastic_volatility(request):
    """Stochastic volatility with DiscreteTimeSimulator; no controls.
    params: identity_observation (False = noisily observed, True = DiracIdentityObservation)."""
    identity_observation = request.param
    rng_key = jr.PRNGKey(0)
    data_init_key, _mcmc_key, _posterior_pred_key, _ctrl_key = jr.split(rng_key, 4)

    true_phi = 0.9
    obs_times = _profiled_arange(
        fast_stop=30.0, fast_step=1.0, science_stop=100.0, science_step=1.0
    )
    ctrl_times = None
    ctrl_values = None

    def model(
        obs_times=None,
        obs_values=None,
        ctrl_times=None,
        ctrl_values=None,
        predict_times=None,
    ):
        return stochastic_volatility(
            identity_observation=identity_observation,
            obs_times=obs_times,
            obs_values=obs_values,
            ctrl_times=ctrl_times,
            ctrl_values=ctrl_values,
            predict_times=predict_times,
        )

    true_params = {"phi": jnp.array(true_phi)}
    predict_times = obs_times
    predictive = Predictive(
        model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with LatentPathBuilder():
            return stochastic_volatility(
                identity_observation=identity_observation,
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, identity_observation


@pytest.fixture(
    params=[
        (False, "default"),
        (False, "EnKF"),
        (False, "EKF"),
        (False, "UKF"),
        (True, "default"),
        (True, "EnKF"),
        (True, "EKF"),
        (True, "UKF"),
    ]
)
def data_conditioned_continuous_time_lti_gaussian(request):
    use_controls, filter_type = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    true_rho = 2.0
    predict_times = _profiled_arange(
        fast_stop=3.0, fast_step=0.2, science_stop=10.0, science_step=0.05
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_LTI_gaussian,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model(*, record_marginal_loglik=False):
        config = {
            "default": ContinuousTimeEnKFConfig(
                record_marginal_loglik=record_marginal_loglik
            ),
            "EnKF": ContinuousTimeEnKFConfig(
                record_marginal_loglik=record_marginal_loglik
            ),
            "EKF": ContinuousTimeEKFConfig(
                record_marginal_loglik=record_marginal_loglik
            ),
            "UKF": ContinuousTimeUKFConfig(
                record_marginal_loglik=record_marginal_loglik
            ),
        }[filter_type]
        with Filter(filter_config=config):
            return continuous_time_LTI_gaussian(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls, filter_type


@pytest.fixture(params=[False, True])
def data_conditioned_continuous_time_lti_gaussian_dpf(request):
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    true_rho = 2.0
    predict_times = _profiled_arange(
        fast_stop=3.0, fast_step=0.2, science_stop=10.0, science_step=0.05
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_LTI_gaussian,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with Filter(
            filter_config=ContinuousTimeDPFConfig(n_particles=_n_particles(2_500))
        ):
            return continuous_time_LTI_gaussian(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(params=[False, True])
def data_conditioned_discrete_time_l63_auto_dirac_obs(request):
    """Like data_conditioned_discrete_time_l63_auto but with Dirac full-state obs (L63)."""
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    true_rho = 28.0
    predict_times = _profiled_arange(
        fast_stop=20.0, fast_step=0.01, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_stochastic_l63_model_dirac_obs,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        with Discretizer():
            synthetic = _normalize_synthetic(
                predictive(
                    data_init_key,
                    predict_times=predict_times,
                    ctrl_times=ctrl_times,
                    ctrl_values=ctrl_values,
                )
            )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with LatentPathBuilder():
            with Discretizer():
                return continuous_time_stochastic_l63_model_dirac_obs(
                    obs_times=obs_times,
                    obs_values=obs_values,
                    ctrl_times=ctrl_times,
                    ctrl_values=ctrl_values,
                )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(params=[False, True])
def data_conditioned_discrete_time_l63_auto(request):
    """Uses continuous_time_stochastic_l63_model with Discretize(EulMar) to get
    a discrete-time transition (Euler-Maruyama over each [t_now, t_next]), then
    DiscreteTimeSimulator."""
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    true_rho = 28.0
    predict_times = _profiled_arange(
        fast_stop=20.0, fast_step=0.01, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_stochastic_l63_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        with Discretizer():
            synthetic = _normalize_synthetic(
                predictive(
                    data_init_key,
                    predict_times=predict_times,
                    ctrl_times=ctrl_times,
                    ctrl_values=ctrl_values,
                )
            )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with LatentPathBuilder():
            with Discretizer():
                return continuous_time_stochastic_l63_model(
                    obs_times=obs_times,
                    obs_values=obs_values,
                    ctrl_times=ctrl_times,
                    ctrl_values=ctrl_values,
                )

    return data_conditioned_model, true_params, synthetic, use_controls


def data_conditioned_jumpy_controls(
    filter_type: str = "ekf",
    filter_source: Literal["cuthbert", "cd_dynamax"] = "cuthbert",
):
    rng_key = jr.PRNGKey(0)
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )
    predictive = Predictive(
        jumpy_controls_model,
        num_samples=1,
        condition_deterministic=False,
    )

    predict_times = _profiled_arange(
        fast_stop=1.0, fast_step=0.1, science_stop=20.0, science_step=0.01
    )
    obs_times = predict_times
    ctrl_values = jnp.ones((len(predict_times), 1)) * 100  # control_dim=1
    for i in range(1, len(ctrl_values), 2):
        ctrl_values = ctrl_values.at[i, 0].set(-100)
    ctrl_times = predict_times

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        if filter_type == "kf":
            config = KFConfig(
                record_filtered_states_mean=True, filter_source=filter_source
            )
        elif filter_type == "ekf":
            config = EKFConfig(
                record_filtered_states_mean=True, filter_source=filter_source
            )
        elif filter_type == "enkf":
            if filter_source != "cuthbert":
                raise ValueError("EnKFConfig only supports filter_source='cuthbert'.")
            config = EnKFConfig(
                record_filtered_states_mean=True,
                n_particles=_n_particles(64),
                filter_source=filter_source,
            )
        elif filter_type == "ukf":
            if filter_source != "cd_dynamax":
                raise ValueError("UKFConfig only supports filter_source='cd_dynamax'.")
            config = UKFConfig(
                record_filtered_states_mean=True, filter_source=filter_source
            )
        elif filter_type == "pf":
            if filter_source != "cuthbert":
                raise ValueError("PFConfig only supports filter_source='cuthbert'.")
            config = PFConfig(
                record_filtered_states_mean=True,
                n_particles=_n_particles(3_000),
                filter_source=filter_source,
            )
        else:
            raise ValueError(f"Unknown filter_type: {filter_type!r}")
        with Filter(filter_config=config):
            return jumpy_controls_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
                predict_times=predict_times,
            )

    return data_conditioned_model, synthetic


def data_conditioned_jumpy_controls_sde():
    rng_key = jr.PRNGKey(0)
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )
    predictive = Predictive(
        jumpy_controls_model_sde,
        num_samples=1,
        condition_deterministic=False,
    )

    predict_times = _profiled_arange(
        fast_stop=1.0, fast_step=0.1, science_stop=1.0, science_step=0.01
    )
    obs_times = predict_times
    controls = jnp.ones((len(predict_times),)) * 100
    for i in range(1, len(controls), 2):
        controls = controls.at[i].set(-controls[i])

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=predict_times,
                ctrl_values=controls,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with Filter(
            filter_config=ContinuousTimeEKFConfig(record_filtered_states_mean=True)
        ):
            return jumpy_controls_model_sde(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=obs_times,
                ctrl_values=controls,
                predict_times=predict_times,
            )

    return data_conditioned_model, synthetic


def data_conditioned_jumpy_controls_ode():
    rng_key = jr.PRNGKey(0)
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )
    predictive = Predictive(
        jumpy_controls_model_ode,
        num_samples=1,
        condition_deterministic=False,
    )

    predict_times = _profiled_arange(
        fast_stop=1.0, fast_step=0.1, science_stop=1.0, science_step=0.01
    )
    obs_times = predict_times
    controls = jnp.ones((len(predict_times),)) * 100
    for i in range(1, len(controls), 2):
        controls = controls.at[i].set(-controls[i])

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=predict_times,
                ctrl_values=controls,
            )
        )
    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with Filter(
            filter_config=ContinuousTimeEKFConfig(record_filtered_states_mean=True)
        ):
            return jumpy_controls_model_ode(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=obs_times,
                ctrl_values=controls,
                predict_times=predict_times,
            )

    return data_conditioned_model, synthetic


@pytest.fixture(
    params=[
        (False, "kf", "cd_dynamax"),
        (False, "kf", "cuthbert"),
        (False, "ekf", "cuthbert"),
        (False, "enkf", "cuthbert"),
        (False, "ekf", "cd_dynamax"),
        (False, "ukf", "cd_dynamax"),
        (True, "kf", "cd_dynamax"),
        (True, "kf", "cuthbert"),
        (True, "ekf", "cuthbert"),
        (True, "enkf", "cuthbert"),
        (True, "ekf", "cd_dynamax"),
        (True, "ukf", "cd_dynamax"),
    ],
    ids=lambda p: f"controls={p[0]},filter={p[1]},source={p[2]}",
)
def data_conditioned_discrete_time_lti_kf(request):
    """Discrete-time LTI model using Filter (kf, taylor_kf, ekf, ukf)."""
    use_controls, filter_type, filter_source = request.param
    rng_key = jr.PRNGKey(0)

    # Always split into 5 keys to keep randomness consistent
    data_init_key, data_solver_key, mcmc_key, posterior_pred_key, ctrl_key = jr.split(
        rng_key, 5
    )

    # Set true parameters for synthetic data generation
    true_alpha = 0.4

    # Generate observations at some times
    predict_times = jnp.arange(start=0.0, stop=20.0, step=1.0)
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    # Generate synthetic data
    true_params = {"alpha": jnp.array(true_alpha)}
    predictive = Predictive(
        discrete_time_lti_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]  # (T, obs_dim) after _normalize_synthetic

    # Build conditioned model
    def data_conditioned_model(*, record_marginal_loglik=False):
        if filter_type == "kf":
            config = KFConfig(
                filter_source=filter_source,
                record_marginal_loglik=record_marginal_loglik,
            )
        elif filter_type == "ekf":
            config = EKFConfig(
                filter_source=filter_source,
                record_marginal_loglik=record_marginal_loglik,
            )
        elif filter_type == "enkf":
            config = EnKFConfig(
                n_particles=_n_particles(64),
                filter_source=filter_source,
                record_marginal_loglik=record_marginal_loglik,
            )
        elif filter_type == "ukf":
            config = UKFConfig(
                filter_source=filter_source,
                record_marginal_loglik=record_marginal_loglik,
            )
        else:
            raise ValueError(f"Unsupported filter_type={filter_type!r}")
        with Filter(filter_config=config):
            return discrete_time_lti_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls, filter_type


@pytest.fixture(params=[False, True])
def data_conditioned_discrete_time_lti_simplified(request):
    """Discrete-time LTI using LTI_discrete factory, with KF filter."""
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    data_init_key, mcmc_key, ctrl_key = jr.split(rng_key, 3)

    true_alpha = 0.4
    # Longer timeseries (~200 obs) so data inform alpha more, like continuous LTI
    predict_times = _profiled_arange(
        fast_stop=30.0, fast_step=1.0, science_stop=200.0, science_step=1.0
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"alpha": jnp.array(true_alpha)}
    predictive = Predictive(
        discrete_time_lti_simplified_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with Filter(filter_config=KFConfig()):
            return discrete_time_lti_simplified_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(
    params=[
        (False, "kf", "cd_dynamax"),
        (False, "pf", "cuthbert"),
        (True, "kf", "cd_dynamax"),
        (True, "pf", "cuthbert"),
        (False, "kf", "cuthbert"),
        (True, "kf", "cuthbert"),
    ]
)
def data_conditioned_discrete_time_lti_simplified_science(request):
    """Discrete-time LTI using LTI_discrete factory. filter_type: 'kf' or 'pf'."""
    use_controls, filter_type, filter_source = request.param
    rng_key = jr.PRNGKey(0)

    data_init_key, mcmc_key, ctrl_key = jr.split(rng_key, 3)

    true_alpha = 0.4
    # Longer timeseries (~200 obs) so data inform alpha more, like continuous LTI
    predict_times = _profiled_arange(
        fast_stop=30.0, fast_step=1.0, science_stop=200.0, science_step=1.0
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"alpha": jnp.array(true_alpha)}
    predictive = Predictive(
        discrete_time_lti_simplified_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with DiscreteTimeSimulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    config = (
        KFConfig(filter_source=filter_source)
        if filter_type == "kf"
        else PFConfig(n_particles=2_000, filter_source=filter_source)
    )

    def data_conditioned_model():
        with Filter(filter_config=config):
            return discrete_time_lti_simplified_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls, filter_type


@pytest.fixture(params=[False, True])
def data_conditioned_continuous_time_lti_simplified(request):
    """Continuous-time LTI using LTI_continuous factory, with exact KF filter."""
    use_controls = request.param
    rng_key = jr.PRNGKey(0)

    data_init_key, data_solver_key, ctrl_key = jr.split(rng_key, 3)

    true_rho = 2.0
    predict_times = _profiled_arange(
        fast_stop=3.0, fast_step=0.2, science_stop=10.0, science_step=0.05
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_lti_simplified_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    def data_conditioned_model():
        with Filter(filter_config=ContinuousTimeKFConfig()):
            return continuous_time_lti_simplified_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls


@pytest.fixture(
    params=[
        (False, "kf"),
        (False, "pf"),
        (True, "kf"),
        (True, "pf"),
    ]
)
def data_conditioned_continuous_time_lti_simplified_science(request):
    """Continuous-time LTI using LTI_continuous factory. filter_type: 'kf' or 'pf'."""
    use_controls, filter_type = request.param
    rng_key = jr.PRNGKey(0)

    data_init_key, data_solver_key, ctrl_key = jr.split(rng_key, 3)

    true_rho = 2.0
    predict_times = _profiled_arange(
        fast_stop=3.0, fast_step=0.2, science_stop=10.0, science_step=0.05
    )
    obs_times = predict_times

    ctrl_times = None
    ctrl_values = None
    if use_controls:
        control_dim = 1
        ctrl_values = jr.normal(ctrl_key, shape=(len(predict_times), control_dim))
        ctrl_times = predict_times

    true_params = {"rho": jnp.array(true_rho)}
    predictive = Predictive(
        continuous_time_lti_simplified_model,
        params=true_params,
        num_samples=1,
        condition_deterministic=False,
    )

    with Simulator():
        synthetic = _normalize_synthetic(
            predictive(
                data_init_key,
                predict_times=predict_times,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )
        )

    obs_values = synthetic["observations"]

    config = (
        ContinuousTimeKFConfig()
        if filter_type == "kf"
        else ContinuousTimeDPFConfig(
            n_particles=2_000,
        )
    )

    def data_conditioned_model():
        with Filter(filter_config=config):
            return continuous_time_lti_simplified_model(
                obs_times=obs_times,
                obs_values=obs_values,
                ctrl_times=ctrl_times,
                ctrl_values=ctrl_values,
            )

    return data_conditioned_model, true_params, synthetic, use_controls, filter_type
