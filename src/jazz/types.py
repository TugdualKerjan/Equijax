import equinox as eqx
import jax
import jax.numpy as jnp


class Param(eqx.Module):
    value: jax.Array

    def __init__(self, shape: tuple[int, ...], key):
        self.value = jax.random.normal(key, shape)
        self.value = jnp.ones(shape)


class State(eqx.Module):
    value: jax.Array

    def __init__(self, shape: tuple[int, ...], key):
        self.value = jax.random.normal(key, shape)


class InputState(State):
    value: jax.Array

    def __init__(self, shape: tuple[int, ...], key):
        self.value = jax.random.normal(key, shape)
