"""Filter interface contains the runners for the predict/update and prepare/combine filters.
Implementations closely mirror the corresponding CD-Dyanamax or Cuthbert code.

The runner lines up times and controls, calls the filter's step methods, and
stacks the values returned by `gather_outputs`. The records those callbacks
receive and return live in `dynestyx.inference.filter_types`.
"""

from collections.abc import Callable
from typing import cast, overload

import jax
import jax.numpy as jnp
from cuthbert.inference import Filter as CuthbertFilter
from cuthbert.utils import dummy_leading_element
from jaxtyping import Array, PRNGKeyArray, Real, Shaped
from numpyro.distributions import Distribution

from dynestyx.configs.filters import (
    PredictUpdateFilterConfig,
    PrepareCombineFilterConfig,
)
from dynestyx.inference import filter_types
from dynestyx.inference.filter_types import PredictUpdateSteps, PrepareCombineSteps
from dynestyx.inference.utils.distribution_utils import (
    _gaussian_sequence_to_dists,
    _particle_sequence_to_dists,
)
from dynestyx.models import DynamicalModel
from dynestyx.utils.random import split_optional_key


def step_inputs(
    dynamics: DynamicalModel,
    times: Real[Array, " time"],
    ys: Shaped[Array, "time observation_dim"],
    ctrl_times: Real[Array, " control_time"] | None,
    controls: Real[Array, "control_time control_dim"] | None,
) -> filter_types.FilterInputs:
    """Line up the inputs a filter needs at each observation.

    Controls with one row per observation are treated as aligned. For a separate
    control grid, look up each observation time in `ctrl_times` using
    `searchsorted`. When there are no controls, use zeros.

    At step `k`, `u` is the control for the observation and `u_prev` is the
    control for the transition from `time_prev` to `time`. The first row repeats
    its own time and control in the previous-step fields and sets
    `is_first_step`.
    """
    length = len(times)
    if not length:
        raise ValueError("Filtering requires at least one observation.")
    if controls is None:
        controls = jnp.zeros((length, dynamics.control_dim), dtype=ys.dtype)
    elif len(controls) != length:
        if ctrl_times is None:
            raise ValueError(
                "ctrl_times is required to align controls to observations."
            )
        controls = controls[jnp.searchsorted(ctrl_times, times)]
    return filter_types.FilterInputs(
        ys,
        controls,
        jnp.concatenate((controls[:1], controls[:-1])),
        times,
        jnp.concatenate((times[:1], times[:-1])),
        jnp.arange(length) == 0,
    )


def _prepend[T](first: T, tail: T) -> T:
    """Add one unstacked step before a time-indexed pytree."""
    return jax.tree.map(
        lambda x, xs: jnp.concatenate((jnp.asarray(x)[None], xs)), first, tail
    )


@overload
def run_filter_steps[P, S, O](
    algorithm: PredictUpdateSteps[P, S],
    inputs: filter_types.FilterInputs,
    key: PRNGKeyArray | None,
    gather: Callable[[P, S], O],
    *,
    parallel: bool = False,
    include_initial: bool = False,
) -> O: ...


@overload
def run_filter_steps[E, S, O](
    algorithm: PrepareCombineSteps[E, S],
    inputs: filter_types.FilterInputs,
    key: PRNGKeyArray | None,
    gather: Callable[[S], O],
    *,
    parallel: bool = False,
    include_initial: bool = False,
) -> O: ...


def run_filter_steps[P, S, E, O](
    algorithm: PredictUpdateSteps[P, S] | PrepareCombineSteps[E, S],
    inputs: filter_types.FilterInputs,
    key: PRNGKeyArray | None,
    gather: Callable[[P, S], O] | Callable[[S], O],
    *,
    parallel: bool = False,
    include_initial: bool = False,
) -> O:
    """Run a filter that has already been bound to a model.

    A predict/update filter passes both the prior and filtered state to
    `gather`. A prepare/combine filter passes only the filtered state.
    Sequential execution carries the previous state from one observation to
    the next. With `parallel=True`, the runner prepares all observations
    independently and uses an associative combine to find the state at each
    prefix of the sequence.

    A key supplies randomness for initialization and each step. Predict/update
    steps receive separate prediction and update keys. With `key=None`, the
    callbacks receive `None` for their keys.

    Each leaf returned by `gather` gets a leading time axis.
    For prepare/combine filters, `include_initial=True` also gathers the
    initial state and places it before the first observation.
    """
    init_key, scan_key = split_optional_key(key)
    keys = None if scan_key is None else jax.random.split(scan_key, len(inputs.y))
    if hasattr(algorithm, "filter_combine"):
        prepare_combine = cast(PrepareCombineSteps[E, S], algorithm)
        project = cast(Callable[[S], O], gather)
        initial = prepare_combine.init_prepare(key=init_key)
        if (
            isinstance(algorithm, CuthbertFilter)
            and hasattr(initial, "_replace")
            and getattr(initial, "model_inputs", False) is None
        ):
            initial = getattr(initial, "_replace")(
                model_inputs=dummy_leading_element(inputs)
            )
        if parallel:
            if not getattr(algorithm, "associative", False):
                raise ValueError("Parallel filtering requires an associative combine.")
            prepared = jax.vmap(
                lambda x, k: prepare_combine.filter_prepare(x, key=k),
                in_axes=(0, None if keys is None else 0),
            )(inputs, keys)
            prefixes = jax.lax.associative_scan(
                jax.vmap(prepare_combine.filter_combine), _prepend(initial, prepared)
            )
            if not include_initial:
                prefixes = jax.tree.map(lambda xs: xs[1:], prefixes)
            return jax.vmap(project)(prefixes)

        def combine(
            state: S, args: tuple[filter_types.FilterInputs, PRNGKeyArray | None]
        ) -> tuple[S, O]:
            x, k = args
            updated = prepare_combine.filter_combine(
                state, prepare_combine.filter_prepare(x, key=k)
            )
            return updated, project(updated)

        _, history = jax.lax.scan(combine, initial, (inputs, keys))
        return _prepend(project(initial), history) if include_initial else history

    if parallel:
        raise ValueError("Parallel filtering requires an associative combine.")
    if not all(
        callable(getattr(algorithm, name, None))
        for name in ("initialize", "predict", "update")
    ):
        raise TypeError("Expected a predict/update filter or a prepare/combine filter.")
    predict_update = cast(PredictUpdateSteps[P, S], algorithm)
    project_predict_update = cast(Callable[[P, S], O], gather)
    if keys is None:
        predict_keys = update_keys = None
    else:
        pairs = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        predict_keys, update_keys = pairs[:, 0], pairs[:, 1]
    return run_predict_update_steps(
        predict_update,
        inputs,
        project_predict_update,
        init_key,
        predict_keys,
        update_keys,
    )


def run_predict_update_steps[P, S, O](
    algorithm: PredictUpdateSteps[P, S],
    inputs: filter_types.FilterInputs,
    gather: Callable[[P, S], O],
    init_key: PRNGKeyArray | None,
    predict_keys: Array | None,
    update_keys: Array | None,
) -> O:
    """Run predict/update steps with a key schedule supplied by the caller.

    Update the initial prior with the first observation. At later times,
    predict from the last filtered state before updating. The prior and
    filtered state can have different pytree structures. Call `gather` with
    both at each step and stack its results over time.

    `predict_keys` and `update_keys` each have one entry per observation if
    supplied. The first prediction key is unused.
    """
    first = jax.tree.map(lambda xs: xs[0], inputs)
    prior = algorithm.initialize(first, key=init_key)
    first_key = None if update_keys is None else update_keys[0]
    if len(inputs.y) == 1:
        updated = algorithm.update(prior, first, key=first_key)
        return jax.tree.map(lambda x: jnp.asarray(x)[None], gather(prior, updated))

    # Prior and filtered pytrees may differ. The first iteration ignores the
    # filtered carry, so infer its shape without executing an extra update.
    shape = jax.eval_shape(lambda: algorithm.update(prior, first, key=first_key))
    initial = jax.tree.map(jnp.zeros_like, shape)

    def step(
        filtered: S,
        args: tuple[
            filter_types.FilterInputs, PRNGKeyArray | None, PRNGKeyArray | None
        ],
    ) -> tuple[S, O]:
        x, pred_key, upd_key = args
        predicted = jax.lax.cond(
            x.is_first_step,
            lambda: prior,
            lambda: algorithm.predict(filtered, x, key=pred_key),
        )
        updated = algorithm.update(predicted, x, key=upd_key)
        return updated, gather(predicted, updated)

    _, history = jax.lax.scan(step, initial, (inputs, predict_keys, update_keys))
    return history


def compute_custom_filter(
    dynamics: DynamicalModel,
    config: PredictUpdateFilterConfig | PrepareCombineFilterConfig,
    times: Real[Array, " time"],
    values: Shaped[Array, "time observation_dim"],
    ctrl_times: Real[Array, " control_time"] | None,
    controls: Real[Array, "control_time control_dim"] | None,
    key: PRNGKeyArray | None,
) -> filter_types.FilterOutputs:
    """Bind a custom config to the model and collect its output history.

    Each call to `gather_outputs` must return a `FilterOutputs` with a scalar
    cumulative log likelihood. If `include_predicted_observations` is disabled
    on the config, drop that field before stacking the results.
    """
    inputs = step_inputs(dynamics, times, values, ctrl_times, controls)

    def gather(*step) -> filter_types.FilterOutputs:
        output = config.gather_outputs(*step)
        if not isinstance(output, filter_types.FilterOutputs):
            raise TypeError("gather_outputs must return FilterOutputs.")
        if jnp.ndim(output.log_normalizing_constant) != 0:
            raise ValueError("Expected a scalar cumulative log likelihood per step.")
        if not config.include_predicted_observations:
            output = output._replace(predicted_observations=None)
        return output

    return run_filter_steps(
        config.build_filter(dynamics),
        inputs,
        key,
        gather,
        parallel=isinstance(config, PrepareCombineFilterConfig) and config.parallel,
    )


def map_outputs_to_dists(
    outputs: filter_types.FilterOutputs, plate_shapes: tuple[int, ...]
) -> list[Distribution]:
    """Turn the output history into one filtered distribution per time.

    Supply either Gaussian means and covariances or particles and their log
    weights. Any plate dimensions remain batch dimensions of the returned
    distributions.
    """
    gaussian = (
        outputs.filtered_means is not None,
        outputs.filtered_covariances is not None,
    )
    particles = (outputs.particles is not None, outputs.log_weights is not None)
    if all(gaussian) and not any(particles):
        return _gaussian_sequence_to_dists(
            outputs.filtered_means,
            outputs.filtered_covariances,
            plate_shapes=plate_shapes,
        )
    if (
        outputs.particles is not None
        and outputs.log_weights is not None
        and not any(gaussian)
    ):
        return _particle_sequence_to_dists(
            outputs.particles, outputs.log_weights, plate_shapes=plate_shapes
        )
    raise ValueError(
        "FilterOutputs requires either Gaussian means and covariances or particles and log weights."
    )
