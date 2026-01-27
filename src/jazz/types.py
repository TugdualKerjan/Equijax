import equinox as eqx
from jaxtyping import Array


class Free(eqx.Module):
    """Free variable - optimized during equilibration, batched."""

    value: Array


class Param(eqx.Module):
    """Learnable parameter - optimized during training, shared across batch."""

    value: Array
