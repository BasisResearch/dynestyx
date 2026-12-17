# MCMC Inference

`MCMCInference` is the high-level inference wrapper for filter-based parameter inference. It wraps your model in an inference context and dispatches to the configured backend (`numpyro` or `blackjax`). `run(prng_key, *args, **kwargs)` keeps its samples-only return value; call `get_diagnostics()` afterward for compact sampler-specific diagnostics when supported.

For a model that calls `dsx.sample(...)`, provide observation and control data
according to your model's signature.

By default, `MCMCInference` announces its phases and reports wall-clock times,
including JAX compilation when it occurs. BlackJAX reports sampling time
(including model initialization and warmup) separately from diagnostics and
sample postprocessing. NumPyro reports one duration for sampling and result
collection, including warmup. Set `verbose=False` on your MCMC config to
suppress phase messages and NumPyro's progress bar. Direct calls to
`run_blackjax_mcmc()` and `run_blackjax_mcmc_with_diagnostics()` read the
same config setting.

When using the NumPyro backend, `init_params` and `extra_fields` retain their
meaning as NumPyro `MCMC.run` options. Both backends use NumPyro helpers that can have their own keyword name collisions.

See [MCMC configurations](../configurations/mcmc_configs.md).

For joint Gaussian random-walk proposals, use `AdaptiveMetropolisConfig`.
Its mean, full covariance, and global multiplier adapt only during warmup.
`get_diagnostics()` reports observed acceptance over retained transitions,
the final global multiplier, and the effective proposal covariance in flattened
unconstrained coordinates (including numerical diagonal regularization).
The coordinate-wise alternative is `AdaptiveMWGConfig`, whose diagnostics
retain one acceptance rate and final proposal scale per coordinate.

::: dynestyx.inference.mcmc
    options:
      members:
        - MCMCInference
