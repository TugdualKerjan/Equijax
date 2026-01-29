from jaxtyping import Array
import jax.numpy as jnp

from jazz.model import FactorGraph
from jazz.types import InputState, State


class MSE(FactorGraph):
    def __init__(self, target: InputState, output: State):
        super().__init__([], input=target, output=output)

    def __call__(self) -> Array:
        return jnp.mean((self.input.value - self.output.value) ** 2)
