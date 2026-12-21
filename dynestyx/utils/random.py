"""Helpers for working with JAX PRNG keys."""

import jax.random as jr
from jaxtyping import PRNGKeyArray


def split_optional_key(
    key: PRNGKeyArray | None,
) -> tuple[PRNGKeyArray | None, PRNGKeyArray | None]:
    """Split a key in two, or return two absent keys for deterministic callers."""
    if key is None:
        return None, None
    left, right = jr.split(key)
    return left, right
