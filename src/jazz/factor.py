import jax.numpy as jnp
import equinox as eqx

from jazz.types import State, Param


class Factor(eqx.Module):
    input_layer: State
    output_layer: State
    weight: Param


class LinearReLU(Factor):
    # TODO Make this composable with activations
    def __init__(self, input_layer, output_layer, key):
        self.input_layer = input_layer
        self.output_layer = output_layer
        self.weight = Param(
            (output_layer.value.shape[0], input_layer.value.shape[0]), key
        )

    def __call__(self):
        return jnp.sum(
            (
                self.output_layer.value
                - jnp.max(self.weight.value @ self.input_layer.value)
            )
            ** 2
        )
