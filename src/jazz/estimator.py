from abc import abstractmethod
from typing import final
import jax
import equinox as eqx
from jaxtyping import Array

from jazz.model import EBM, Model
from jazz.types import Param, Free
from jazz.utils import grad_wrt, is_param, is_wrapper

import jax.numpy as jnp


class GradEstimator(eqx.Module):
    """Abstract base class for gradient estimators."""

    @abstractmethod
    def value_and_grad(
        self, model: Model, x_batch: Array, target_batch: Array
    ) -> tuple[Model, Array]:
        """Calculate gradients for the given model and batch."""
        raise NotImplementedError


class BackpropEstimator(GradEstimator):
    @final
    @eqx.filter_jit
    def value_and_grad(
        self, model: EBM, x_batch: Array, target_batch: Array
    ) -> tuple[EBM, Array]:
        filter_spec = jax.tree.map(
            lambda x: 0 if isinstance(x, Free) else None,
            model,
            is_leaf=is_wrapper,
        )

        # Free phase (beta=0)
        model = eqx.filter_vmap(
            EBM.equilibrate,
            in_axes=(None, 0, 0, None, None, None),
            out_axes=filter_spec,
        )(model, x_batch, target_batch, 0.0, 0.5, 20)

        grads = grad_wrt(
            EBM.energy,
            is_param,
            model,
            x_batch,
            target_batch,
            1.0,
        )

        return grads, jnp.argmax(model.states[-1].value, axis=1)


class EquiPropEstimator(GradEstimator):
    beta: float
    lr_equi: float
    num_iter: int

    def __init__(
        self,
        beta: float = 0.1,
        lr_equi: float = 0.5,
        num_iterations: int = 20,
    ):
        self.beta = beta
        self.lr_equi = lr_equi
        self.num_iter = num_iterations

    @staticmethod
    @eqx.filter_jit
    def compute_weight_grads(
        model_free: EBM, model_nudged: EBM, x: Array, target: Array, beta: float
    ) -> EBM:
        """Contrastive Hebbian weight gradients. Returns full pytree with None for states."""
        grad_free = grad_wrt(EBM.energy, is_param, model_free, x, target, 0.0)
        grad_nudged = grad_wrt(EBM.energy, is_param, model_nudged, x, target, beta)

        weight_grads = [
            Param((gn.value - gf.value) / beta)
            for gf, gn in zip(grad_free.params, grad_nudged.params)
        ]

        # Return pytree with None for states, grads for params
        return EBM(states=[None for _ in model_free.states], params=weight_grads)  # type: ignore

    @final
    @eqx.filter_jit
    def value_and_grad(
        self, model: EBM, x_batch: Array, target_batch: Array
    ) -> tuple[EBM, Array]:
        filter_spec = jax.tree.map(
            lambda x: 0 if isinstance(x, Free) else None,
            model,
            is_leaf=is_wrapper,
        )

        # Free phase (beta=0)
        model_free = eqx.filter_vmap(
            model.equilibrate,
            in_axes=(None, 0, 0, None, None, None),
            out_axes=filter_spec,
        )(model, x_batch, target_batch, 0.0, self.lr_equi, self.num_iter)

        # Nudged phase
        model_nudged = eqx.filter_vmap(
            model_free.equilibrate,
            in_axes=(filter_spec, 0, 0, None, None, None),
            out_axes=filter_spec,
        )(
            model_free,
            x_batch,
            target_batch,
            self.beta,
            self.lr_equi,
            self.num_iter,
        )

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
        ), jnp.argmax(model_free.states[-1].value, axis=1)
