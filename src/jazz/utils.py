from jazz.ebm import Model
from jazz.types import Free, Param
import jax
import equinox as eqx


def is_free(x) -> bool:
    return isinstance(x, Free)


def is_param(x) -> bool:
    return isinstance(x, Param)


def is_wrapper(x) -> bool:
    return isinstance(x, (Free, Param))


def make_filter_spec(model: Model) -> Model:
    """Create filter spec: 0 for Free (batched), None for Param (shared)."""
    return jax.tree.map(
        lambda x: 0 if isinstance(x, Free) else None,
        model,
        is_leaf=is_wrapper,
    )


def grad_wrt(fn, filter_fn, pytree, *args, **kwargs):
    """Gradient of fn with respect to filtered parts of pytree."""
    dynamic, static = eqx.partition(pytree, filter_fn, is_leaf=is_wrapper)

    def f(dyn):
        return fn(eqx.combine(dyn, static, is_leaf=is_wrapper), *args, **kwargs)

    return jax.grad(f)(dynamic)
