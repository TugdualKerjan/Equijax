from jazz.types import Node
from jazz.factor import SymbolicFactor
import jax
import equinox as eqx


def is_free_variable(x) -> bool:
    """Check if a node is a free variable."""
    return isinstance(x, Node) and x.is_free_variable()


def is_parameter(x) -> bool:
    """Check if a node is a parameter."""
    return isinstance(x, Node) and x.is_parameter()


def is_node(x) -> bool:
    """Check if x is a Node."""
    return isinstance(x, (Node, SymbolicFactor))


def grad_wrt(fn, filter_fn, pytree, *args, **kwargs):
    """Gradient of fn with respect to filtered parts of pytree."""
    dynamic, static = eqx.partition(pytree, filter_fn, is_leaf=is_node)

    def f(dyn):
        return fn(eqx.combine(dyn, static, is_leaf=is_node), *args, **kwargs)

    return jax.grad(f)(dynamic)
