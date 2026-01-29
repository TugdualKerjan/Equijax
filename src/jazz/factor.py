from typing import List
import equinox as eqx
from jaxtyping import Array

from jazz.types import Node
from jazz.symbolic import Expression


class Factor(eqx.Module):
    """Abstract base class for factors."""

    name: str = eqx.field(static=True)
    is_clamping: bool = eqx.field(static=True)

    def __init__(self, name: str, is_clamping: bool = False):
        self.name = name
        self.is_clamping = is_clamping

    def __call__(self, nodes: List[Node]) -> Array:
        raise NotImplementedError


class SymbolicFactor(Factor):
    """A factor defined by a symbolic expression."""

    expression: Expression = eqx.field(static=True)
    compiled_fn: object = eqx.field(static=True)
    name: str = eqx.field(static=True)
    variable_names: List[str] = eqx.field(static=True)
    parameter_names: List[str] = eqx.field(static=True)

    def __init__(
        self,
        expression: Expression,
        name: str = "",
        variable_names: List[str] = None,
        parameter_names: List[str] = None,
        is_clamping: bool = False,
    ):
        super().__init__(name=name, is_clamping=is_clamping)
        self.expression = expression
        self.compiled_fn = expression.compile()
        self.variable_names = variable_names or []
        self.parameter_names = parameter_names or []

    def __call__(self, nodes: List[Node]) -> Array:
        """Evaluate the factor given current node values."""
        # Build symbol dictionary
        symbol_dict = {}

        for node in nodes:
            if node.name in self.variable_names or node.name in self.parameter_names:
                symbol_dict[node.name] = node.value

        return self.compiled_fn(**symbol_dict)
