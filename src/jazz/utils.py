from jazz.types import State, InputState, Param
import jax
import equinox as eqx


def is_state(self) -> bool:
    return isinstance(self, State)


def is_param(self) -> bool:
    return isinstance(self, Param)


def is_var(self) -> bool:
    return isinstance(self, (State, Param))


def is_free_state(self) -> bool:
    return is_state(self) and not isinstance(self, InputState)


def grad_wrt(fn, filter_fn, pytree, *args, **kwargs):
    """Gradient of fn with respect to filtered parts of pytree."""
    dynamic, static = eqx.partition(pytree, filter_fn, is_leaf=is_var)

    def f(dyn):
        return fn(eqx.combine(dyn, static, is_leaf=is_var), *args, **kwargs)

    return jax.grad(f)(dynamic)
