import jax
from jaxtyping import Array

from jazz.types import Free, Param
from jazz.utils import grad_wrt, is_free

import jax.numpy as jnp
import equinox as eqx


class Model(eqx.Module):
    states: list[Free]
    params: list[Param]

    @staticmethod
    def init(layer_dims: list[int], key: Array):
        """
        Initialize model with given layer dimensions.
        layer_dims: [input_dim, hidden1, hidden2, ..., output_dim]
        """
        n_layers = len(layer_dims) - 1  # number of weight matrices
        keys = jax.random.split(key, n_layers)

        # States for all layers except input (h1, h2, ..., y)
        states = [Free(jnp.zeros(dim)) for dim in layer_dims[1:]]

        # params between consecutive layers
        params = [
            Param(jax.random.normal(keys[i], (layer_dims[i], layer_dims[i + 1])) * 0.01)
            for i in range(n_layers)
        ]

        return Model(states=states, params=params)


class EBM(Model):
    @jax.jit
    def energy(model: Model, x: Array, target: Array, beta: float) -> Array:
        """Energy for single sample."""
        states = [s.value for s in model.states]
        params = [p.value for p in model.params]

        # Prediction energy: sum of squared errors between layers
        total_energy = 0.0

        # First layer prediction from input
        pred = jnp.tanh(x @ params[0])
        total_energy += jnp.sum((states[0] - pred) ** 2)

        # Subsequent layer predictions
        for i in range(1, len(states)):
            pred = jnp.tanh(states[i - 1] @ params[i])
            total_energy += jnp.sum((states[i] - pred) ** 2)

        # Clamping cost on output layer (last state)
        c = jnp.sum((states[-1] - target) ** 2)

        return total_energy + beta * c

    @jax.jit
    def equilibrate_step(
        model: Model, x: Array, target: Array, beta: float, lr: float
    ) -> Model:
        """Single equilibration step."""
        grads = grad_wrt(EBM.energy, is_free, model, x, target, beta)

        new_states = [
            Free(s.value - lr * g.value) for s, g in zip(model.states, grads.states)
        ]

        return Model(states=new_states, params=model.params)

    @jax.jit
    def equilibrate(
        model: Model, x: Array, target: Array, beta: float, lr: float, n_steps: int
    ) -> Model:
        """Run equilibration for n_steps."""

        def step(m, _):
            return EBM.equilibrate_step(m, x, target, beta, lr), None

        final_model, _ = jax.lax.scan(step, model, None, length=20)
        return final_model
