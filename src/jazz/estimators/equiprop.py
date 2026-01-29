from typing import final
import jax
import equinox as eqx
from jaxtyping import Array
import optimistix as optx

from jazz.model import FactorGraph
from jazz.utils import grad_wrt, is_var, is_free_state, is_param
from jazz.estimators.estimator import GradEstimator


class EquiPropEstimator(GradEstimator):
    beta: float
    solver: optx.AbstractMinimiser
    num_iter: int

    def __init__(
        self,
        model: FactorGraph,
        cost: FactorGraph,
        beta: float = 0.1,
        lr_equi: float = 0.5,
        num_iter: int = 20,
    ):
        self.beta = beta
        self.solver = optx.GradientDescent(lr_equi, rtol=1e-5, atol=1e-8)
        self.num_iter = num_iter

    @final
    def filter_value_and_grad(
        self, model: FactorGraph, cost: FactorGraph, x_batch: Array, target_batch: Array
    ) -> tuple[FactorGraph, Array]:
        """Calculates gradients for the given model and batch using Equilibrium Propagation."""
        # Free phase
        dynamic_states, rest = eqx.partition(model, is_free_state, is_leaf=is_var)

        def energy_fn(y, args):
            model = eqx.combine(y, rest, is_leaf=is_var)
            cost = eqx.tree_at(lambda c: c.output.value, args, model.output.value)
            return model() + 0.0 * cost()

        sol_free = optx.minimise(
            energy_fn,
            self.solver,
            dynamic_states,
            args=cost,
            max_steps=self.num_iter,
            throw=False,
        )
        model_free = eqx.combine(sol_free.value, rest, is_leaf=is_var)

        # Nudged phase
        y0_nudged, rest = eqx.partition(model_free, is_free_state, is_leaf=is_var)

        def total_energy_fn(y, args):
            model = eqx.combine(y, rest, is_leaf=is_var)
            cost = eqx.tree_at(lambda c: c.output.value, args, model.output.value)
            return model() + self.beta * cost()

        sol_nudged = optx.minimise(
            total_energy_fn,
            self.solver,
            y0_nudged,
            args=cost,
            max_steps=self.num_iter,
            throw=False,
        )
        model_nudged = eqx.combine(sol_nudged.value, rest, is_leaf=is_var)

        # Gradients
        grad_free = grad_wrt(energy_fn, is_param, model_free, args=cost)
        grad_nudged = grad_wrt(total_energy_fn, is_param, model_nudged, args=cost)

        # Contrastive Hebbian update
        grads = jax.tree.map(
            lambda gn, gf: (gn - gf) / self.beta, grad_nudged, grad_free
        )

        # model_grads = eqx.combine(grads, model, is_leaf=is_var)

        # model_grads = eqx.filter(model_grads, is_param)

        return grads, model_free.output.value
