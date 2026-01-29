from typing import Dict, List
import equinox as eqx
import jax
from jaxtyping import Array

from jazz.factor import Factor, SymbolicFactor
from jazz.symbolic import Expression, Variable, Parameter
from jazz.types import (
    DimensionedSymbol,
    Node,
    NodeType,
    create_node,
)


class FactorGraph(eqx.Module):
    """A generic factor graph."""

    nodes: List[Node]
    factors: List[Factor]

    def __init__(self, nodes: List[Node], factors: List[Factor]):
        self.nodes = nodes
        self.factors = factors

    @classmethod
    def from_expressions(
        cls,
        expressions: List[Expression],
        key: jax.random.PRNGKey = None,
    ) -> "FactorGraph":
        """Initialize factor graph from symbolic expressions with automatic categorization."""
        if key is None:
            key = jax.random.PRNGKey(42)

        # Extract all symbols from expressions
        all_symbols = set()
        for expr in expressions:
            all_symbols.update(expr.free_symbols())

        # Create nodes with proper initialization
        nodes = []
        keys = jax.random.split(key, len(all_symbols))

        for i, symbol_name in enumerate(sorted(all_symbols)):
            name = symbol_name

            # Get initialization info from symbol or defaults
            shape = ()
            init_method = "normal" if cls._is_parameter_symbol(name) else "zeros"
            init_scale = 0.1 if cls._is_parameter_symbol(name) else 1.0

            # Determine node type
            if cls._is_parameter_symbol(name):
                node_type = NodeType.PARAMETER
            elif cls._is_free_variable_symbol(name):
                node_type = NodeType.FREE_VAR
            else:
                node_type = NodeType.VARIABLE

            node = create_node(name, shape, node_type, init_method, init_scale, keys[i])
            nodes.append(node)

        # Create factors from expressions
        factors = []
        for i, expr in enumerate(expressions):
            factor_name = f"factor_{i}"

            # Get symbol names used in this expression
            symbols_in_expr = expr.free_symbols()
            var_names = [
                node.name
                for node in nodes
                if not node.is_parameter() and node.name in symbols_in_expr
            ]
            param_names = [
                node.name
                for node in nodes
                if node.is_parameter() and node.name in symbols_in_expr
            ]

            is_clamping = any(
                cls._is_clamping_symbol(s) for s in symbols_in_expr
            )

            factor = SymbolicFactor(
                expr, factor_name, var_names, param_names, is_clamping=is_clamping
            )
            factors.append(factor)

        return cls(nodes, factors)

    @classmethod
    def from_variables_and_expressions(
        cls,
        variables: List[Variable],
        parameters: List[Parameter],
        expressions: List[Expression],
        key: jax.random.PRNGKey = None,
    ) -> "FactorGraph":
        """Initialize factor graph from variables, parameters, and expressions."""
        if key is None:
            key = jax.random.PRNGKey(42)

        # Create nodes from variables and parameters
        nodes = []
        all_symbols = variables + parameters
        keys = jax.random.split(key, len(all_symbols))

        for i, symbol_obj in enumerate(all_symbols):
            if isinstance(symbol_obj, Variable):
                node_type = NodeType.VARIABLE
                if cls._is_free_variable_symbol(symbol_obj.name):
                    node_type = NodeType.FREE_VAR
            else:  # Parameter
                node_type = NodeType.PARAMETER

            node = create_node(
                symbol_obj.name,
                symbol_obj.shape,
                node_type,
                symbol_obj.init_method,
                symbol_obj.init_scale,
                keys[i]
            )
            nodes.append(node)

        # Create factors from expressions
        factors = []
        for i, expr in enumerate(expressions):
            factor_name = f"factor_{i}"

            # Get symbol names used in this expression
            symbols_in_expr = expr.free_symbols()
            var_names = [
                node.name
                for node in nodes
                if not node.is_parameter() and node.name in symbols_in_expr
            ]
            param_names = [
                node.name
                for node in nodes
                if node.is_parameter() and node.name in symbols_in_expr
            ]

            is_clamping = any(
                cls._is_clamping_symbol(s) for s in symbols_in_expr
            )

            factor = SymbolicFactor(
                expr, factor_name, var_names, param_names, is_clamping=is_clamping
            )
            factors.append(factor)

        return cls(nodes, factors)

    @staticmethod
    def _is_clamping_symbol(name: str) -> bool:
        """Check if symbol name indicates a clamping variable (t_i pattern)."""
        import re

        return bool(re.match(r"t(_\\{?\\d+\\}?|_?\\d+)?$", name))

    @staticmethod
    def _is_parameter_symbol(name: str) -> bool:
        """Check if symbol name indicates a parameter (W_i pattern)."""
        import re

        return bool(re.match(r"W(_\\{?\d+\}?|_?\d+)?$", name))

    @staticmethod
    def _is_free_variable_symbol(name: str) -> bool:
        """Check if symbol name indicates a free variable (s_i or y pattern)."""
        import re

        return name == "y" or bool(re.match(r"s(_\\{?\d+\}?|_?\d+)?$", name))

    def total_energy(self, beta: float = 1.0) -> Array:
        """Compute total energy as sum of all factor energies."""
        total = 0.0
        for factor in self.factors:
            energy = factor(self.nodes)
            if factor.is_clamping:
                total += beta * energy
            else:
                total += energy
        return total

    def get_node_values(self) -> Dict[str, Array]:
        """Get dictionary of all node values."""
        return {node.name: node.value for node in self.nodes}

    def get_variable_values(self) -> Dict[str, Array]:
        """Get dictionary of variable values."""
        return {
            node.name: node.value for node in self.nodes if not node.is_parameter()
        }

    def get_parameter_values(self) -> Dict[str, Array]:
        """Get dictionary of parameter values."""
        return {node.name: node.value for node in self.nodes if node.is_parameter()}