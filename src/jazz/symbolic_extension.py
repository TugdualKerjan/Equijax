"""
Extension to EBM for symbolic energy functions using s_i layer notation.
"""

import jax
from jaxtyping import Array
from typing import List, Optional
import equinox as eqx
import sympy as sp
import sympy2jax

from jazz.model import EBM
from jazz.types import Free, Param
from jazz.utils import grad_wrt, is_free


class SymbolicEBM(EBM):
    """EBM that uses a symbolic energy function with s_i layer notation."""

    symbolic_energy_expr: Optional[sp.Expr]
    compiled_energy: Optional[sympy2jax.SymbolicModule]

    def __init__(
        self,
        states: List[Free],
        params: List[Param],
        symbolic_energy_expr: Optional[sp.Expr] = None,
        compiled_energy: Optional[sympy2jax.SymbolicModule] = None,
    ):
        super().__init__(states, params)
        self.symbolic_energy_expr = symbolic_energy_expr
        self.compiled_energy = compiled_energy

    @staticmethod
    def from_symbolic_expression(
        layer_dims: List[int], key: Array, energy_expr: sp.Expr
    ) -> "SymbolicEBM":
        """
        Create SymbolicEBM from a symbolic expression using s_i notation.

        The expression should use:
        - s_0, s_1, s_2, ... for layer states
        - W_0, W_1, W_2, ... for weight matrices
        - x for input, y for target, beta for clamping strength
        """
        # Create EBM structure first
        base_model = EBM.build_model(layer_dims, key)

        # Compile the symbolic energy
        compiled_energy = sympy2jax.SymbolicModule([energy_expr])

        return SymbolicEBM(
            states=base_model.states,
            params=base_model.params,
            symbolic_energy_expr=energy_expr,
            compiled_energy=compiled_energy,
        )

    @eqx.filter_jit
    def energy(self, x: Array, target: Array, beta: float) -> Array:
        """Compute energy using compiled symbolic function with EBM pytree structure."""
        if self.compiled_energy is None:
            # Fall back to parent energy if no symbolic energy defined
            return super().energy(x, target, beta)

        # Prepare arguments using s_i notation that matches EBM structure
        kwargs = {"beta": beta, "x": x, "y": target}

        # Add layer states as s_0, s_1, s_2, ...
        for i, state in enumerate(self.states):
            kwargs[f"s_{i}"] = state.value

        # Add weight parameters as W_0, W_1, W_2, ...
        for i, param in enumerate(self.params):
            kwargs[f"W_{i}"] = param.value

        result = self.compiled_energy(**kwargs)
        return result[0] if isinstance(result, (list, tuple)) else result

    @staticmethod
    @eqx.filter_jit
    def equilibrate_step(
        model: "SymbolicEBM", x: Array, target: Array, beta: float, lr: float
    ) -> "SymbolicEBM":
        """Single equilibration step."""
        grads = grad_wrt(
            lambda model, x, target, beta: model.energy(x, target, beta),
            is_free,
            model,
            x,
            target,
            beta,
        )

        new_states = [
            Free(s.value - lr * g.value) for s, g in zip(model.states, grads.states)
        ]

        updated_model = model
        for i, new_state in enumerate(new_states):
            updated_model = eqx.tree_at(lambda m: m.states[i], updated_model, new_state)

        return updated_model

    @staticmethod
    @eqx.filter_jit
    def equilibrate(
        model: "SymbolicEBM",
        x: Array,
        target: Array,
        beta: float,
        lr: float,
        n_steps: int,
    ) -> "SymbolicEBM":
        """Run equilibration for n_steps."""

        def step(model, _):
            return SymbolicEBM.equilibrate_step(model, x, target, beta, lr), None

        final_model, _ = jax.lax.scan(step, model, None, length=n_steps)
        return final_model
