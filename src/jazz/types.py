from enum import Enum
import equinox as eqx
from jaxtyping import Array
import jax


class NodeType(Enum):
    VARIABLE = "variable"  # Fixed during optimization
    FREE_VAR = "free_var"  # Optimized during inference
    PARAMETER = "parameter"  # Learned across examples


class Node(eqx.Module):
    """Unified node class replacing Variable, Parameter, and FreeVariable."""

    value: Array
    name: str = eqx.field(static=True)
    node_type: NodeType = eqx.field(static=True)

    def __init__(self, value: Array, name: str, node_type: NodeType):
        self.value = value
        self.name = name
        self.node_type = node_type

    @property
    def symbol(self) -> str:
        """Return symbol name for backwards compatibility."""
        return self.name

    def is_variable(self) -> bool:
        return self.node_type == NodeType.VARIABLE

    def is_free_variable(self) -> bool:
        return self.node_type == NodeType.FREE_VAR

    def is_parameter(self) -> bool:
        return self.node_type == NodeType.PARAMETER

    def is_optimizable(self) -> bool:
        return self.node_type in [NodeType.FREE_VAR, NodeType.PARAMETER]


# Backward compatibility aliases
def Variable(value: Array, name: str) -> Node:
    return Node(value, name, NodeType.VARIABLE)


def FreeVariable(value: Array, name: str) -> Node:
    return Node(value, name, NodeType.FREE_VAR)


def Parameter(value: Array, name: str) -> Node:
    return Node(value, name, NodeType.PARAMETER)


class DimensionedSymbol:
    """Symbol with dimension information."""

    def __init__(self, name, shape=None, init_method="zeros", init_scale=1.0):
        self.name = name
        self._shape = shape or ()
        self._init_method = init_method
        self._init_scale = init_scale

    @property
    def shape(self):
        return self._shape

    @property
    def init_method(self):
        return self._init_method

    @property
    def init_scale(self):
        return self._init_scale

    def __str__(self):
        return self.name


# Convenience functions for creating dimensioned symbols
def Scalar(name, init_method="zeros", init_scale=1.0):
    """Create a scalar symbol."""
    return DimensionedSymbol(
        name, shape=(), init_method=init_method, init_scale=init_scale
    )


def Vector(name, dim, init_method="zeros", init_scale=1.0):
    """Create a vector symbol."""
    return DimensionedSymbol(
        name, shape=(dim,), init_method=init_method, init_scale=init_scale
    )


def Matrix(name, rows, cols, init_method="normal", init_scale=0.1):
    """Create a matrix symbol."""
    return DimensionedSymbol(
        name, shape=(rows, cols), init_method=init_method, init_scale=init_scale
    )


def create_node(
    name: str,
    shape=(),
    node_type=NodeType.VARIABLE,
    init_method="zeros",
    init_scale=1.0,
    key=None,
) -> Node:
    """Factory function to create nodes with proper initialization."""
    if key is None:
        key = jax.random.PRNGKey(42)

    # Create initial value based on method
    if init_method == "zeros":
        value = jax.numpy.zeros(shape)
    elif init_method == "ones":
        value = jax.numpy.ones(shape) * init_scale
    elif init_method == "normal":
        if shape == ():  # Scalar
            value = jax.random.normal(key) * init_scale
        else:
            value = jax.random.normal(key, shape) * init_scale
    elif init_method == "uniform":
        if shape == ():
            value = jax.random.uniform(key) * init_scale
        else:
            value = jax.random.uniform(key, shape) * init_scale
    else:
        raise ValueError(f"Unknown init_method: {init_method}")

    return Node(value, name, node_type)