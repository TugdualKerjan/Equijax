from operator import is_
from abc import abstractmethod
from functools import partial
from typing import final
import jax
import equinox as eqx
from jaxtyping import Array
import optimistix as optx

from jazz.model import FactorGraph
from jazz.types import Node, NodeType
from jazz.utils import grad_wrt, is_free_variable, is_node, is_parameter

import jax.numpy as jnp


class GradEstimator(eqx.Module):
    """Abstract base class for gradient estimators."""

    @abstractmethod
    def value_and_grad(
        self, model: FactorGraph, x_batch: Array, target_batch: Array
    ) -> tuple[FactorGraph, Array]:
        """Calculate gradients for the given model and batch."""
        raise NotImplementedError


class EquiPropEstimator(GradEstimator):
    beta: float
    solver: optx.AbstractMinimiser
    num_iter: int

    def __init__(
        self,
        beta: float = 0.1,
        lr_equi: float = 0.5,
        num_iterations: int = 20,
    ):
        self.beta = beta
        self.solver = optx.GradientDescent(lr_equi, rtol=1e-5, atol=1e-8)
        self.num_iter = num_iterations

    @final
    def value_and_grad(
        self, model: FactorGraph, x_batch: Array, target_batch: Array
    ) -> tuple[FactorGraph, Array]:
        """Calculates gradients for the given model and batch using Equilibrium Propagation."""

        # This function will be vmapped over the batch axis.
        @partial(
            jax.vmap,
            in_axes=(None, 0, 0),
            out_axes=(
                eqx.filter(model, is_parameter),
                0,
            ),
        )
        def train_and_infer_single(
            model: FactorGraph, x: Array, target: Array
        ) -> tuple[FactorGraph, Array]:
            # Update the input and target nodes for this specific sample.
            new_nodes = []
            for node in model.nodes:
                if node.name == "x":
                    new_nodes.append(
                        Node(value=x, name="x", node_type=NodeType.VARIABLE)
                    )
                elif node.name == "t":
                    new_nodes.append(
                        Node(value=target, name="t", node_type=NodeType.VARIABLE)
                    )
                else:
                    new_nodes.append(node)
            model = eqx.tree_at(lambda m: m.nodes, model, new_nodes)

            # Free phase
            y0_free, static_free = eqx.partition(
                model, is_free_variable, is_leaf=is_node
            )

            def free_energy_fn(y, args):
                m = eqx.combine(y, static_free, is_leaf=is_node)
                return m.total_energy(beta=0.0)

            sol_free = optx.minimise(
                free_energy_fn,
                self.solver,
                y0_free,
                max_steps=self.num_iter,
                throw=False,
            )
            model_free = eqx.combine(sol_free.value, static_free)

            # Nudged phase
            y0_nudged, static_nudged = eqx.partition(
                model_free, is_free_variable, is_leaf=is_node
            )

            def nudged_energy_fn(y, args):
                m = eqx.combine(y, args, is_leaf=is_node)
                return m.total_energy(beta=self.beta)

            sol_nudged = optx.minimise(
                nudged_energy_fn,
                self.solver,
                y0_nudged,
                args=static_nudged,
                max_steps=self.num_iter,
                throw=False,
            )
            model_nudged = eqx.combine(sol_nudged.value, static_nudged)

            # Gradients
            grad_free = grad_wrt(
                FactorGraph.total_energy, is_parameter, model_free, beta=0.0
            )
            grad_nudged = grad_wrt(
                FactorGraph.total_energy, is_parameter, model_nudged, beta=self.beta
            )

            # Contrastive Hebbian update
            grads = jax.tree.map(
                lambda gn, gf: (gn - gf) / self.beta, grad_nudged, grad_free
            )

            # Get prediction from the free model
            pred = 0.0
            for node in model_free.nodes:
                if node.name == "y":
                    pred = node.value
                    break

            return grads, pred

        # Run the vmapped function
        grads, preds = train_and_infer_single(model, x_batch, target_batch)

        # Average gradients over the batch
        grads = jax.tree.map(lambda x: jnp.mean(x, axis=0), grads)

        # Apply the averaged gradients to the model structure
        final_grads = eqx.combine(grads, model)

        return final_grads, jnp.argmax(preds, axis=1)
