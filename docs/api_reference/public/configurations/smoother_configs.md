# Smoother Configurations

`Smoother` is configured using explicit `*SmootherConfig` classes.

Use smoother configs instead of filter configs when entering a `Smoother`
handler. The classes inherit the familiar filtering options, plus smoother
recording fields such as `record_smoothed_states_mean`,
`record_smoothed_states_cov_diag`, `record_smoothed_particles`, and
`record_smoothed_log_weights`.

Smoother configs are frozen dataclasses, like filter configs. Use
`dataclasses.replace(config, n_particles=100)` to create an updated config
instead of assigning to its fields.

For parameter-only MCMC, set `record_max_elems=0` to skip automatically recorded smoother outputs. Collecting those outputs can rerun the smoother for every retained draw. Explicit `record_*=True` settings override the size limit. To recover outputs later, enable the desired fields and run NumPyro `Predictive` on the posterior parameter draws or a subset of them.

The marginal likelihood always contributes to inference. To also return it as a named `*_marginal_loglik` site, set `record_marginal_loglik=True`.

## Common Choices

```python
import dynestyx as dsx

kf = dsx.configs.KFSmootherConfig(filter_source="cd_dynamax")
enrts = dsx.configs.EnRTSSmootherConfig(n_particles=100)
pf = dsx.configs.PFSmootherConfig(filter_source="cuthbert", n_particles=1_000)
ct_kf = dsx.configs.ContinuousTimeKFSmootherConfig()
```

`EnRTSSmootherConfig` inherits the EnKF ensemble-size, inflation, perturbed-observation, and localization options. Localization affects its forward EnKF; the EnRTS backward gain remains the standard unlocalized empirical gain. `PFSmootherConfig` exposes particle-smoother options: `pf_backward_sampling_method`, `pf_mcmc_n_steps`, and `pf_n_smoother_particles`. `ContinuousTimeKFSmootherConfig` exposes `cdlgssm_smoother_type` for the CD-Dynamax continuous-discrete linear Gaussian smoother variant.

::: dynestyx.configs.smoother
    options:
      filters: []
