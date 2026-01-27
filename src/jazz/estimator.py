from abc import abstractmethod
from typing import final
import jax
import equinox as eqx
from jaxtyping import Array

from jazz.ebm import Model
from jazz.model import EBM
from jazz.types import Param
from jazz.utils import grad_wrt, is_param, is_wrapper, make_filter_spec

import jax.numpy as jnp


class GradientEstimator(eqx.Module):
    """Abstract base class for gradient estimators."""

    @abstractmethod
    def value_and_grad(
        self, model: Model, x_batch: Array, target_batch: Array
    ) -> tuple[Model, Array]:
        """Calculate gradients for the given model and batch."""
        raise NotImplementedError


class EquiPropEstimator(eqx.Module):
    beta: float
    equilibrium_lr: float
    num_iterations: int

    def __init__(
        self,
        # cost: Interaction,
        beta: float = 1,
        lr_equi: float = 0.001,
        num_iterations: int = 10,
    ):
        self.beta = beta
        self.equilibrium_lr = lr_equi
        self.num_iterations = num_iterations

    @jax.jit
    def compute_weight_grads(
        model_free: EBM, model_nudged: EBM, x: Array, target: Array, beta: float
    ) -> EBM:
        """Contrastive Hebbian weight gradients. Returns full pytree with None for states."""
        grad_free = grad_wrt(model_free.energy, is_param, model_free, x, target, 0.0)
        grad_nudged = grad_wrt(
            model_nudged.energy, is_param, model_nudged, x, target, beta
        )

        weight_grads = [
            Param((gn.value - gf.value) / beta)
            for gf, gn in zip(grad_free.params, grad_nudged.params)
        ]

        # Return pytree with None for states, grads for params
        return Model(states=[None for _ in model_free.states], params=weight_grads)

    @final
    def value_and_grad(
        self, model: Model, x_batch: Array, target_batch: Array
    ) -> tuple[Model, Array]:
        filter_spec = make_filter_spec(model)

        # Free phase (beta=0)
        model_free = eqx.filter_vmap(
            model.equilibrate,
            in_axes=(None, 0, 0, None, None, None),
            out_axes=filter_spec,
        )(model, x_batch, target_batch, 0.0, self.lr_equi, 20)

        # Nudged phase
        model_nudged = eqx.filter_vmap(
            model.equilibrate,
            in_axes=(filter_spec, 0, 0, None, None, None),
            out_axes=filter_spec,
        )(model_free, x_batch, target_batch, self.beta, self.lr_equi, 20)

        # Weight gradients
        grads = eqx.filter_vmap(
            self.compute_weight_grads,
            in_axes=(filter_spec, filter_spec, 0, 0, None),
        )(model_free, model_nudged, x_batch, target_batch, self.beta)

        # Average gradients over batch
        return jax.tree.map(
            lambda m: Param(jnp.mean(m.value, axis=0)) if is_param(m) else m,
            grads,
            is_leaf=is_wrapper,
        ), jnp.argmax(model_nudged.states[-1].value, axis=1)
