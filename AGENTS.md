# AGENTS.md

This file provides guidance to coding agents working in this repository.

## What is Dynestyx

Dynestyx is a Bayesian modeling and inference library for dynamical systems built on NumPyro.
It decouples **model code** from **inference code** by treating dynamical systems as first-class objects.

Core idea:

- Define dynamics once using `DynamicalModel`.
- Reuse that same model under different handlers:
  - `Simulator` for rollout
  - `Filter / Smoother` for marginal likelihood + filtering / smoothing distributions
  - `LatentPathBuilder` for constructing explicit representations of latent states/paths; an altenative to marginal-likelihood-based inference which expands the parameter space to include both unknown parameters and unknown states.
  - `Discretizer` for converting continuous-time systems into discrete-time systems
  - `GaussianRelaxation` for converting deterministic pieces of a model into Gaussians
  - `Evaluation` for evaluating one-step-ahead forecasts
  - NumPyro SVI or `MCMCInference` for parameter inference
- `dsx.sample(name, dynamics, ...)` takes a `DynamicalModel` instance, delegates to `dsx.condition`, and registers the resulting NumPyro sites.
- `dsx.condition` is the public entry point for obtaining the result directly, outside a NumPyro trace.
- `dsx.plate` behaves similarly to `numpyro.plate`, enabling hierarchical and mixed/fixed-effects models for multi-trajectory settings.

## Developer commands

### Testing

```bash
# Run all tests (excluding test_science/) with parallel execution
bash scripts/test.sh

# Run tests directly with pytest
DYNESTYX_PF_PARTICLES_SCALE=0.01 uv run pytest tests/ --ignore=tests/test_science -n auto

# Run a single test file
DYNESTYX_PF_PARTICLES_SCALE=0.01 uv run pytest tests/test_filters.py -v

# Run a single test
DYNESTYX_PF_PARTICLES_SCALE=0.01 uv run pytest tests/test_filters.py::test_jumpy_controls_sde -v

# Run scientific validation tests (local only, not CI)
uv run pytest tests/test_science/ -v
```

Note: `DYNESTYX_PF_PARTICLES_SCALE=0.01` reduces particle counts for speed in CI/smoke checks.

### Linting and type checking

```bash
uv run bash scripts/lint.sh
```

### Docs

```bash
mkdocs serve
mkdocs build
```

### Package management

```bash
uv sync
uv add <pkg>
```

## Architecture in one page

### 1) Model object

`DynamicalModel` bundles:

- `initial_condition`: distribution for `x0`
- `state_evolution`: discrete (`DiscreteTimeStateEvolution`) or continuous (`ContinuousTimeStateEvolution`)
- `observation_model`: distribution for `y_t | x_t`

### 2) Effectful primitive

`dynestyx.sample(name, dynamics, ...)` is interpreted by active handlers.
Same model code, different behavior depending on context:

- with a simulator handler -> latent/observation trajectories are sampled
- with `Filter` -> marginal log-likelihood factors are added

### 3) Handlers and composition

Typical composition:

- `with Simulator():` for synthetic data generation
- `with Filter(...):` for likelihood-based inference
- `with Discretizer(...):` inside filter/simulator when converting continuous models to discrete approximations

## Public API surface (most-used)

Top-level exports (`import dynestyx as dsx`):

- `sample`, `plate`
- `DynamicalModel`
- State evolution/observation helpers:
  - `ContinuousTimeStateEvolution`, `DiscreteTimeStateEvolution`
  - `LinearGaussianStateEvolution`, `GaussianStateEvolution`
  - `LinearGaussianObservation`, `GaussianObservation`, `DiracIdentityObservation`
  - `LTI_discrete`, `LTI_continuous`
- Simulators:
  - `Simulator`, `DiscreteTimeSimulator`, `ODESimulator`, `SDESimulator`
- Filtering:
  - `Filter`
- Discretization:
  - `Discretizer`, `discretize_dynamics`, `discretize_state_evolution`
- Utility:
  - `flatten_draws`

Also useful from `dynestyx.models`:

- `AffineDrift`

## Filters: what is available

All filters are configured through `Filter(filter_config=...)`.

Discrete-time configs:

- `KFConfig` (exact linear-Gaussian)
- `EKFConfig`
- `UKFConfig`
- `EnKFConfig` (default discrete-time filter)
- `PFConfig`
- `HMMConfig` (exact finite-state HMM)

Continuous-discrete configs:

- `ContinuousTimeKFConfig` (exact linear-Gaussian)
- `ContinuousTimeEKFConfig`
- `ContinuousTimeUKFConfig`
- `ContinuousTimeEnKFConfig` (default continuous-time filter)
- `ContinuousTimeDPFConfig`

Defaults when `Filter()` is used with no config:

- Continuous-time model -> `ContinuousTimeEnKFConfig()`
- Discrete-time model -> `EnKFConfig()`

When observations are supplied without an inference handler, Dynestyx uses the model structure and request to choose an interpretation. `dsx.sample` can select `LatentPathBuilder` for eligible models. `dsx.condition` selects a compatible filter.

Backend notes:

- Discrete: `cuthbert` and `cd_dynamax` backends (depends on config).
- Continuous: currently `cd_dynamax` path.
- HMM: internal `dynestyx` implementation.

`PFConfig` also supports resampling customization via `PFResamplingConfig`, e.g.:

```python
from dynestyx.configs import PFConfig, PFResamplingConfig

pf_cfg = PFConfig(
    n_particles=2000,
    resampling_method=PFResamplingConfig(
        base_method="systematic",
        differential_method="stop_gradient",
    ),
)
```

## Usage examples

### 1) Minimal custom discrete-time model + simulation

```python
import dynestyx as dsx
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
from dynestyx import DynamicalModel
from numpyro.infer import Predictive


def model(phi=None, obs_times=None, obs_values=None, predict_times=None):
    phi = numpyro.sample("phi", dist.Uniform(0.0, 1.0), obs=phi)
    dynamics = DynamicalModel(
        control_dim=0,
        initial_condition=dist.MultivariateNormal(jnp.zeros(1), jnp.eye(1)),
        state_evolution=lambda x, u, t_now, t_next: dist.MultivariateNormal(
            loc=phi * x,
            covariance_matrix=0.1**2 * jnp.eye(1),
        ),
        observation_model=lambda x, u, t: dist.MultivariateNormal(
            loc=x,
            covariance_matrix=0.2**2 * jnp.eye(1),
        ),
    )
    return dsx.sample(
        "f",
        dynamics,
        obs_times=obs_times,
        obs_values=obs_values,
        predict_times=predict_times,
    )


obs_times = jnp.arange(20.0)
prior_pred = Predictive(model, num_samples=10)(
    jr.PRNGKey(0),
    phi=0.9,
    predict_times=obs_times,
)
```

### 2) `LTI_discrete` + exact Kalman filter

```python
import dynestyx as dsx
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from dynestyx import LTI_discrete
from dynestyx import Filter
from dynestyx.configs import KFConfig


def lti_model(obs_times=None, obs_values=None, ctrl_times=None, ctrl_values=None):
    alpha = numpyro.sample("alpha", dist.Uniform(-0.7, 0.7))

    A = jnp.array([[alpha, 0.1], [0.1, 0.8]])
    Q = 0.1 * jnp.eye(2)
    H = jnp.array([[1.0, 0.0]])
    R = jnp.array([[0.5**2]])

    # Optional controls supported via B, D.
    B = jnp.array([[0.1], [0.0]])
    D = jnp.array([[0.01]])

    dynamics = LTI_discrete(A=A, Q=Q, H=H, R=R, B=B, D=D)
    return dsx.sample(
        "f",
        dynamics,
        obs_times=obs_times,
        obs_values=obs_values,
        ctrl_times=ctrl_times,
        ctrl_values=ctrl_values,
    )


def conditioned_model(obs_times, obs_values):
    with Filter(filter_config=KFConfig()):
        return lti_model(obs_times=obs_times, obs_values=obs_values)
```

### 3) Same model, different filters (quick switch)

```python
from dynestyx import Filter
from dynestyx.configs import (
    EKFConfig,
    UKFConfig,
    EnKFConfig,
    PFConfig,
)

# EKF
with Filter(filter_config=EKFConfig()):
    ...

# UKF
with Filter(filter_config=UKFConfig()):
    ...

# EnKF
with Filter(filter_config=EnKFConfig(n_particles=64)):
    ...

# Particle filter
with Filter(filter_config=PFConfig(n_particles=1000)):
    ...
```

### 4) `LTI_continuous` + continuous-time Kalman filter

```python
import dynestyx as dsx
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from dynestyx import LTI_continuous
from dynestyx import Filter
from dynestyx.configs import ContinuousTimeKFConfig


def continuous_lti_model(obs_times=None, obs_values=None):
    rho = numpyro.sample("rho", dist.Uniform(0.0, 5.0))
    A = jnp.array([[-1.0, 0.0], [rho, -1.0]])
    L = jnp.eye(2)              # diffusion coefficient, not covariance
    H = jnp.array([[0.0, 1.0]])
    R = jnp.array([[1.0]])
    dynamics = LTI_continuous(A=A, L=L, H=H, R=R)
    return dsx.sample("f", dynamics, obs_times=obs_times, obs_values=obs_values)


with Filter(filter_config=ContinuousTimeKFConfig()):
    ...
```

### 5) Nonlinear continuous-time model + default continuous filter

```python
import dynestyx as dsx
import jax.numpy as jnp
import numpyro.distributions as dist
from dynestyx import ContinuousTimeStateEvolution, DynamicalModel
from dynestyx import Filter


def model(obs_times=None, obs_values=None):
    dynamics = DynamicalModel(
        control_dim=0,
        initial_condition=dist.MultivariateNormal(jnp.zeros(1), jnp.eye(1)),
        state_evolution=ContinuousTimeStateEvolution(
            drift=lambda x, u, t: -0.5 * x,
            diffusion=dsx.ScalarDiffusion(0.1, bm_dim=1),
        ),
        observation_model=lambda x, u, t: dist.MultivariateNormal(x, 0.2**2 * jnp.eye(1)),
    )
    return dsx.sample("f", dynamics, obs_times=obs_times, obs_values=obs_values)


# No config: defaults to ContinuousTimeEnKFConfig()
with Filter():
    ...
```

### 6) HMM (discrete latent states) + `HMMConfig`

```python
import dynestyx as dsx
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from dynestyx import DynamicalModel
from dynestyx import Filter
from dynestyx.configs import HMMConfig


def hmm_model(obs_times=None, obs_values=None):
    K = 3
    A = numpyro.sample("A", dist.Dirichlet(jnp.ones(K)).expand([K]).to_event(1))
    mu = numpyro.sample("mu", dist.Normal(0.0, 10.0).expand([K]).to_event(1))
    sigma = numpyro.sample("sigma", dist.Uniform(0.1, 2.0))

    dynamics = DynamicalModel(
        control_dim=0,
        initial_condition=dist.Categorical(probs=jnp.ones(K) / K),
        state_evolution=lambda x, u, t_now, t_next: dist.Categorical(probs=A[x]),
        observation_model=lambda x, u, t: dist.Normal(mu[x], sigma),
    )
    return dsx.sample("f", dynamics, obs_times=obs_times, obs_values=obs_values)


with Filter(filter_config=HMMConfig()):
    ...
```

### 7) Filter-based parameter inference via `MCMCInference`

```python
import jax.random as jr
from dynestyx import Filter
from dynestyx.inference.mcmc import MCMCInference
from dynestyx.configs import NUTSConfig


with Filter():
    inference = MCMCInference(
        mcmc_config=NUTSConfig(
            num_samples=200,
            num_warmup=200,
            num_chains=1,
            mcmc_source="numpyro",  # or "blackjax"
        ),
        model=my_dynestyx_model,
    )
    posterior_samples = inference.run(
        rng_key=jr.PRNGKey(0),
        obs_times=obs_times,
        obs_values=obs_values,
    )
```

Available MCMC configs:

- `NUTSConfig`
- `HMCConfig`
- `AdaptiveMetropolisConfig`
- `AdaptiveMWGConfig`
- `SGLDConfig`
- `MALAConfig`

### 8) Discretize continuous-time dynamics for discrete filters

```python
import dynestyx as dsx
from dynestyx import Filter
from dynestyx.configs import EKFConfig


def conditioned_model(obs_times, obs_values):
    # Discretizer should be inside filter/simulator handler stack.
    with Filter(filter_config=EKFConfig()):
        with dsx.Discretizer(discretizer_config=dsx.configs.EulerMaruyamaConfig()):
            return my_continuous_time_model(obs_times=obs_times, obs_values=obs_values)
```

### 9) Hierarchical trajectories with `dsx.plate`

```python
import dynestyx as dsx
import numpyro
import numpyro.distributions as dist


def hierarchical_model(obs_times=None, obs_values=None):
    with dsx.plate("groups", 3):
        beta = numpyro.sample("beta", dist.Normal(0.0, 1.0))
        with dsx.plate("trajectories", 5):
            alpha = numpyro.sample("alpha", dist.Normal(beta, 0.5))
            dynamics = build_dynamics_from_alpha(alpha)
            dsx.sample("f", dynamics, obs_times=obs_times, obs_values=obs_values)
```

## Practical notes for agents

- Most inference models should accept:
  - `obs_times`, `obs_values`, and optionally `ctrl_times`, `ctrl_values`, `predict_times`.
- `obs_times` and `obs_values` must be provided together.
- `dsx.sample(...)` requires at least one of `obs_times` or `predict_times`.
- For linear-Gaussian structure (`LTI_discrete`, `LTI_continuous`, or equivalent explicit classes), prefer KF-style configs for speed/accuracy.
- For non-Gaussian observations or hard nonlinearities, prefer PF/DPF style configs.
- `Simulator()` auto-routes among discrete/ODE/SDE simulators based on model structure.
- Inside `dsx.plate`, store member-specific parameters as sliceable PyTree fields and put vector state dimensions in `event_shape`.
- Keep times and controls finite. Use `NaN` in `obs_values` for missing measurements and check that the inference path supports the pattern, especially partial rows with correlated observations.
- Benchmark methods on the same data and report numerical agreement or inference quality alongside runtime. Synchronize JAX results before stopping the timer and state whether timing includes compilation and warmup.

## Design principles

- Keep consistent vocabulary throughout the code, documentation, examples, and tutorials:
  - do not use the term "emission" to refer to observation operators, data, or dimensions.
- Ensure as much computation is done during initialization / pre-compilation phases as possible.





## Style guide

- Omit non-ambiguous default handlers (e.g. `DiscreteTimeSimulator`) .
- Do not hard-code a simulator, filter, smoother, or discretization if the functionality is already provided by appropriately configuring a handler. It is okay for a user to choose to break this rule for instructive purposes, but please inform them when large chunks of bespoke code can be replaced by pre-existing Dynestyx code.
- When building jupyter notebooks, always present the problem cohorently in mathematics via the state-space-model formalism (modified appropriately when in discrete vs continuous time). This means always defining in latex any parameter priors, hierarchical structure (if present), initial condition prior, state evolution, and observation model. We favor $x$ for the state, $y$ for observations, and $\theta$ for collection of all parameters. We prefer $k$ to index time (e.g., $t_k$) and $n$ or $i$ to index components within the states and observations. Subscript is best used for a time index and a parenthetical superscript ${(n)}$ is best used for a component-level index. Developers and users are of course welcomed to deviate from this, but please convey our preference for unified notation that enables users across fields to quickly understand new settings.
- We recommend stacking multiple Handlers vertically (each with their own `with` statement) rather than a product of handlers.
- When possible, use Dynestyx classes for DynamicalModel arguments; some inference algorithms require classes that declare linearity and gaussianity to work.
- When building tutorials, notebooks, and other experimental pipelines, make sure that random seeds are not hard-coded
  - There should be global/master seeds that can easily be changed to ensure robustness of the experimental pipeline to randomness
  - Also, you should use this feature to ensure that experiments you build are robust to such keys (i.e., achieve the similar qualitative results expected)

## Coding practices

- Give defaults, validation, and input normalization a clear owner. Keep wrappers thin.
- Extract a helper when its callers should share future fixes. Keep it close to those callers.
- Make input and output contracts clear in names and types. Name array axes and preserve model structure through transformations.
- Keep behavior changes with their tests. Prefer extending an existing test through the public call that exposed the problem.
- Check refactors against current `main` for concurrent fixes, defaults, and public behavior.
- When an API, default, or workflow changes, check `AGENTS.md`, tutorials, and reference docs. Put updates to each affected category in a separate commit from the implementation and from each other.
- Keep notebook syntax migrations surgical. Edit only the affected cells and preserve figures, saved outputs, and metadata unless the change makes them inaccurate.

## Modeling guide

- When given free-reign to design a modeling strategy for a given problem, here are some guidelines and rules-of-thumb.
- For synthetic recovery, simulate at known parameters and reserve the truth for evaluation. Check the inference objective against a simple reference, such as an exact filter or a one-parameter likelihood sweep.
- Validate what the model is meant to recover, such as the drift field, observable predictions, or long-run statistics. Propagate uncertainty using complete joint posterior draws.
- Long rollout problem:
  - For parameter inference on deterministic systems with partial observations, it can be tempting to jointly learn initial conditions and parameters with a likelihood given by ODE solve + the observation model
  - However, for systems with large sensitivity to unknown initial conditions, this strategy typically fails if the trajectory is longer than the characteristic predictability timescale (e.g. Lyapunov time) for the true underlying system.
  - The two main strategies are either to: (a) explicitly infer latent states across the whole path (typically achieved via LatentPathBuilder and, if deterministic state evolution, a GaussianRelaxation hanlder) or (b) use Filter to marginalize out unknown initial conditions.
  - It is often best to attempt both approaches to compare efficiency and accuracy/robustness
  - Can also separate into many smaller trajectories, but not so short that there is insufficient memory in the data to fully synchronize the filter within that window. They will be treated as independent, so that should not be too bad of an assumption/relaxation.

- Filter collapse:
  - Particle/ensemble-based filters/smoothers can suffer collapse, making their computations unreliable.
  - This can occur due to:
    - overly informative observations
    - particular forms of model mis-specifications
  - This can be combatted via injecting noise into the filtering process. However this will also inflate the variance of the filtering distributions as well as parameter posteriors
- Other filtering issues:
  - cdEKF solves an ODE for m, P (mean and covariance) of the filtered state: if this ODE is not sufficiently resolved, it can produce covariances P that are non-PSD. This can create catastrophic failures.
  - UKF is also often susceptible to catastrophic failures;
- In operational settings with challenging/slow MCMC warm-up, consider warm-starting MCMC with estimates from SVI
- NumPyro HMC and NUTS use common random numbers (CRN) for stochastic filter likelihoods. Within a chain, each likelihood evaluation reuses the same model seed, even when the filter has `crn_seed=None`. The sampler still draws fresh randomness for its proposals. For fresh filter randomness across MCMC steps, use the Dynestyx BlackJAX backend with `crn_seed=None`.
- When running MCMC with filters/smoothers in inner loop, `record_max_elems=0` is recommended to avoid slow filter replay
  - often easier to take a subset of parameter samples and run through Predictive filter to obtain a push forward of posterior parameter distribution of filtered means
- Running NUTS with ParticleFilter likelihood is not recommended, as it is too random for NUTS to manage.
- Neural DEs and other under-constrained models
  - Use `cd_dynamax.adjust_rhs` to direct the drift inward when any state coordinate crosses its configured bounds. This helps stabilize trajectories during parameter inference.
- Explore tradeoffs between solver/filter expense and full inference expense/quality
  - It is possible that a more expensive filter-based likelihood evaluation (e.g., more particles, an adaptive ODE solver, etc.) can result in overall faster convergence of parameter optimization / posterior sampling; this is because the refinement can create a more regular and exploitable likelihood surface. This is not always the case, though.
  - Other times, it makes sense to take an annealing or multi-stage strategy---e.g., using a coarse likelihood approximator in early phases of training, then refining once in region of high-probability.

## Repository map

- Core primitives: `dynestyx/handlers.py`
- Model abstractions: `dynestyx/models/core.py`
- Specialized models:
  - `dynestyx/models/lti_dynamics.py`
  - `dynestyx/models/state_evolution.py`
  - `dynestyx/models/observations.py`
- Filtering:
  - `dynestyx/inference/filters.py`
  - `dynestyx/configs/filters.py`
- MCMC wrappers:
  - `dynestyx/inference/mcmc.py`
  - `dynestyx/configs/mcmc.py`
- Simulators: `dynestyx/simulation/` (automatic dispatch in `dynestyx/simulation/auto.py`)
- Discretizers: `dynestyx/discretizers.py`
- Useful tests/examples:
  - `tests/models.py`
  - `tests/fixtures.py`
  - `tests/test_mcmc_filter_smokes.py`
  - `tests/test_hierarchical_simulator_discretizer_smokes.py`
