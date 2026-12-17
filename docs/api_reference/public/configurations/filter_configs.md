# Filter Configurations

The single `Filter()` handler is directed to the appropriate filtering algorithm via the provided `FilterConfig`. We provide a summary below, as well as an exhaustive list of classes.

Filter configs, including localization and resampling options, are frozen dataclasses.
Create an updated config with `dataclasses.replace` instead of assigning to its fields:

```python
from dataclasses import replace

import dynestyx as dsx

config = dsx.configs.EnKFConfig(n_particles=30)
larger_ensemble = replace(config, n_particles=100)
```

Replacement reruns configuration validation and leaves the original unchanged.
Nested objects such as `extra_filter_kwargs` dictionaries are not recursively frozen.

`include_predicted_observations` controls whether supported backend predictive-observation outputs are collected into `ConditionedResult` and defaults to `True`. The shared `record_predicted_observations_*` fields independently control whether available means, covariances, or ensembles are recorded to the NumPyro trace. They default to `None` and follow `record_max_elems`. Observation scoring is configured on the separate `Evaluation` handler.

For parameter-only MCMC, set `record_max_elems=0` to skip automatically recorded filter outputs. Collecting those outputs can rerun the filter for every retained draw. Explicit `record_*=True` settings override the size limit. To recover outputs later, enable the desired fields and run NumPyro `Predictive` on the posterior parameter draws or a subset of them.

The marginal likelihood always contributes to inference. To also return it as a named `*_marginal_loglik` site, set `record_marginal_loglik=True`.

## Available filter configurations

| Config class               | Time domain         | When it fits best |
|----------------------------|---------------------|-------------------|
| `KFConfig`                 | Discrete            | Linear-Gaussian dynamics and linear-Gaussian observations (exact & optimal). |
| `EnKFConfig`               | Discrete            | Nonlinear or expensive models with Gaussian observations; cuthbert-backed and a good general-purpose default. *(default)* |
| `EKFConfig`                | Discrete            | Nonlinear, differentiable Gaussian dynamics, nonlinear (and with `cuthbert`, non-Gaussian) but differentiable observations (approximate). |
| `UKFConfig`                | Discrete            | Nonlinear, differentiable Gaussian dynamics, nonlinear but differentiable Gaussian observations (approximate). Generally more accurate, but slower than `EKFConfig`. |
| `PFConfig`                 | Discrete            | Applicable for arbitrary state-space models, but quite expensive and noisy estimates (asymptotically exact in the limit of infinite particles, approximate in practice). |
| `RBPFConfig`               | Discrete            | Switching linear dynamical systems with Gaussian observations. |
| `HMMConfig`                | Discrete (HMM)      | Finite discrete latent state space (exact & optimal). |
| `ContinuousTimeKFConfig`   | Continuous-discrete | Linear-Gaussian SDE + linear-Gaussian observations (exact and optimal). |
| `ContinuousTimeEKFConfig`  | Continuous-discrete | Mildly nonlinear SDE with differentiable drift and difussion terms; Gaussian observations (approximate). |
| `ContinuousTimeUKFConfig`  | Continuous-discrete | Nonlinear SDE; derivative-free; Gaussian observations (approximate). Generally more accurate, but slower than `ContinuousTimeEKFConfig`. |
| `ContinuousTimeEnKFConfig` | Continuous-discrete | High-dimensional or expensive models with lower-dimensional structure and Gaussian observations (approximate). Performs reasonably as a default. *(default)* |
| `ContinuousTimeDPFConfig`  | Continuous-discrete | Applicable for arbitrary state-space models, but quite expensive and noisy estimates (asymptotically exact in the limit of infinite particles, approximate in practice). |

## EnKF localization

Localization is a common technique in EnKFs, related to the issue of estimating a covariance matrix from a few samples. The (cuthbert, discrete-time) EnKF supports localization via covariance tapering via pairwise distances, or direct control over localization functions, using `EnKFLocalizationConfig` for the former and `EnKFLocalizationFunctions` for the latter. For localization in a deterministic continuous-time dynamics, combine `EnKFConfig` with an ODE-flow `Discretizer`.

For a worked example with a custom differentiable taper, see [Learning EnKF localization with proper scoring rules](../../../deep_dives/l96_localization_hyperparameter_scoring.ipynb). For the mathematical definitions of the taper functions and the factorization of the localized innovation covariance, see [Cuthbert's covariance localization reference](https://state-space-models.github.io/cuthbert/api_cuthbertlib/ensemble_kalman/localization/).

Dynestyx offers a few built-in taper functions for commonly-used correlation functions, namely `"gaspari_cohn"` and `"gaussian"`. Supplying `observation_distances` localizes both the state–observation cross covariance and the observation marginal covariance; omitting it localizes only the cross covariance. A callable taper receives a distance matrix and may close over differentiable JAX parameters:

```python
import jax.numpy as jnp

import dynestyx as dsx


def gaussian_taper(distances):
    length_scale = 3.0
    return jnp.exp(-0.5 * (distances / length_scale) ** 2)


localization = dsx.configs.EnKFLocalizationConfig(
    state_observation_distances=cross_distances,
    observation_distances=observation_distances,
    taper=gaussian_taper,
)
filter_config = dsx.configs.EnKFConfig(localization=localization)
```

For advanced usage, one may provide directly the functions that modify the covariance and cross-covariance. [Cuthbert's localization tutorial](https://state-space-models.github.io/cuthbert/examples/enkf_localization_l96/) shows how to construct these callbacks from distance-based tapers and explains their role in the EnKF update:

```python
from cuthbertlib.ensemble_kalman import construct_tapered_chol_innovation_covariance

import dynestyx as dsx


def modify_cross_covariance(cross_covariance, model_inputs):
    return cross_taper * cross_covariance


def construct_chol_innovation_covariance(Y, chol_R, model_inputs):
    return construct_tapered_chol_innovation_covariance(Y, chol_observation_taper, chol_R)


def modify_predicted_observation_covariance(covariance, model_inputs):
    return observation_taper * covariance


filter_config = dsx.configs.EnKFConfig(
    localization=dsx.configs.EnKFLocalizationFunctions(
        modify_cross_covariance=modify_cross_covariance,
        construct_chol_innovation_covariance=construct_chol_innovation_covariance,
        modify_predicted_observation_covariance=modify_predicted_observation_covariance,
    )
)
```

Projected forecast ensembles remain the raw ensemble even when the observation marginal is localized. For an `EnergyScore` intended to represent the localized Gaussian covariance, select `dsx.configs.ObservationScoringConfig(sample_source="gaussian_moments")`.

## Discrete Time Configuration Classes

::: dynestyx.configs.filters
    options:
      members:
        - BaseFilterConfig
        - KFConfig
        - EKFConfig
        - UKFConfig
        - PFConfig
        - PFResamplingConfig
        - RBPFConfig
        - TaperCovarianceFn
        - ModifyCrossCovariance
        - ConstructCholInnovationCovariance
        - ModifyPredictedObservationCovariance
        - EnKFLocalizationConfig
        - EnKFLocalizationFunctions
        - EnKFConfig

## Continuous Time Configuration Classes

::: dynestyx.configs.filters
    options:
      members:
        - ContinuousTimeConfig
        - ContinuousTimeKFConfig
        - ContinuousTimeEKFConfig
        - ContinuousTimeUKFConfig
        - ContinuousTimeDPFConfig
        - ContinuousTimeEnKFConfig


## Discrete State-Space Configuration Classes

::: dynestyx.configs.filters
    options:
      members:
        - HMMConfig
