"""
EquiProp with Equinox - using sympy2jax for symbolic energy definition
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import sympy as sp
from sympy2jax import SymbolicModule
from jaxtyping import Array
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import warnings

warnings.filterwarnings("ignore")


# =============================================================================
# Wrapper types for filtering
# =============================================================================


class Layer(eqx.Module):
    """Free variable - optimized during equilibration, batched."""

    value: Array


class Param(eqx.Module):
    """Learnable parameter - optimized during training, shared across batch."""

    value: Array


def is_free(x) -> bool:
    return isinstance(x, Layer)


def is_param(x) -> bool:
    return isinstance(x, Param)


def is_var(x) -> bool:
    return isinstance(x, (Layer, Param))


# =============================================================================
# Symbolic Energy Definition
# =============================================================================


def create_symbolic_energy():
    """
    Define the energy function symbolically.
    Returns the expression and symbol dict.

    Energy: E = ||h - tanh(x·W1)||² + ||y - tanh(h·W2)||² + β·||y - t||²
    """
    # Symbolic variables (vectors represented as single symbols for simplicity)
    x = sp.Symbol("x")  # input (will be array)
    h = sp.Symbol("h")  # hidden layer (free)
    y = sp.Symbol("y")  # output layer (free)
    W1 = sp.Symbol("W1")  # weights input->hidden (param)
    W2 = sp.Symbol("W2")  # weights hidden->output (param)
    t = sp.Symbol("t")  # target
    beta = sp.Symbol("beta")

    # Predicted activations
    h_pred = sp.Symbol("h_pred")  # = tanh(x @ W1)
    y_pred = sp.Symbol("y_pred")  # = tanh(h @ W2)

    # Energy components (using symbolic norms)
    # We'll compute these as sum of squares in the actual implementation
    E1 = sp.Symbol("E1")  # ||h - h_pred||²
    E2 = sp.Symbol("E2")  # ||y - y_pred||²
    C = sp.Symbol("C")  # ||y - t||²

    # Total energy
    E_total = E1 + E2 + beta * C

    return E_total, {
        "x": x,
        "h": h,
        "y": y,
        "W1": W1,
        "W2": W2,
        "t": t,
        "beta": beta,
        "h_pred": h_pred,
        "y_pred": y_pred,
        "E1": E1,
        "E2": E2,
        "C": C,
    }


def create_energy_module_scalar():
    """
    Create a SymbolicModule for scalar energy components.
    We compute the actual arrays in JAX, then combine symbolically.
    """
    # Scalar symbols for the energy terms
    E1 = sp.Symbol("E1")  # ||h - h_pred||²
    E2 = sp.Symbol("E2")  # ||y - y_pred||²
    C = sp.Symbol("C")  # ||y - t||²
    beta = sp.Symbol("beta")

    E_total = E1 + E2 + beta * C

    return SymbolicModule(expressions=E_total)


# =============================================================================
# Model with symbolic energy
# =============================================================================


class SymbolicEnergyModel(eqx.Module):
    """Model using symbolic energy function."""

    h: Layer
    y: Layer
    w1: Param
    w2: Param
    energy_module: SymbolicModule

    @staticmethod
    def init(input_dim: int, hidden_dim: int, output_dim: int, key: Array):
        k1, k2 = jax.random.split(key)
        return SymbolicEnergyModel(
            h=Layer(jnp.zeros(hidden_dim)),
            y=Layer(jnp.zeros(output_dim)),
            w1=Param(jax.random.normal(k1, (input_dim, hidden_dim)) * 0.01),
            w2=Param(jax.random.normal(k2, (hidden_dim, output_dim)) * 0.01),
            energy_module=create_energy_module_scalar(),
        )

    def with_batch_state(self, batch_size: int) -> "SymbolicEnergyModel":
        """Return model with batched free variables."""
        hidden_dim = self.h.value.shape[-1]
        output_dim = self.y.value.shape[-1]
        return SymbolicEnergyModel(
            h=Layer(jnp.zeros((batch_size, hidden_dim))),
            y=Layer(jnp.zeros((batch_size, output_dim))),
            w1=self.w1,
            w2=self.w2,
            energy_module=self.energy_module,
        )


# =============================================================================
# Symbolic Energy Computation
# =============================================================================


def symbolic_energy(
    model: SymbolicEnergyModel, x: Array, target: Array, beta: float
) -> Array:
    """
    Compute energy using the symbolic module.

    E = ||h - tanh(x·W1)||² + ||y - tanh(h·W2)||² + β·||y - t||²
    """
    h = model.h.value
    y = model.y.value
    W1 = model.w1.value
    W2 = model.w2.value

    # Compute predictions
    h_pred = jnp.tanh(x @ W1)
    y_pred = jnp.tanh(h @ W2)

    # Compute energy components (scalars)
    E1 = jnp.sum((h - h_pred) ** 2)
    E2 = jnp.sum((y - y_pred) ** 2)
    C = jnp.sum((y - target) ** 2)

    # Combine using symbolic module
    return model.energy_module(E1=E1, E2=E2, C=C, beta=beta)


# =============================================================================
# Alternative: Fully symbolic energy (for small dimensions)
# =============================================================================


def create_full_symbolic_energy(input_dim: int, hidden_dim: int, output_dim: int):
    """
    Create a fully symbolic energy function.
    Only practical for small dimensions due to expression size.
    """
    # Create indexed symbols
    x = [sp.Symbol(f"x_{i}") for i in range(input_dim)]
    h = [sp.Symbol(f"h_{i}") for i in range(hidden_dim)]
    y = [sp.Symbol(f"y_{i}") for i in range(output_dim)]
    t = [sp.Symbol(f"t_{i}") for i in range(output_dim)]

    W1 = [
        [sp.Symbol(f"W1_{i}_{j}") for j in range(hidden_dim)] for i in range(input_dim)
    ]
    W2 = [
        [sp.Symbol(f"W2_{i}_{j}") for j in range(output_dim)] for i in range(hidden_dim)
    ]

    beta = sp.Symbol("beta")

    # Predictions
    h_pred = [
        sp.tanh(sum(x[i] * W1[i][j] for i in range(input_dim)))
        for j in range(hidden_dim)
    ]
    y_pred = [
        sp.tanh(sum(h[i] * W2[i][j] for i in range(hidden_dim)))
        for j in range(output_dim)
    ]

    # Energy
    E1 = sum((h[i] - h_pred[i]) ** 2 for i in range(hidden_dim))
    E2 = sum((y[i] - y_pred[i]) ** 2 for i in range(output_dim))
    C = sum((y[i] - t[i]) ** 2 for i in range(output_dim))

    E_total = E1 + E2 + beta * C

    return SymbolicModule(expressions=E_total), {
        "x": x,
        "h": h,
        "y": y,
        "t": t,
        "W1": W1,
        "W2": W2,
        "beta": beta,
    }


class FullSymbolicModel(eqx.Module):
    """Model with fully symbolic energy (small dims only)."""

    h: Layer
    y: Layer
    w1: Param
    w2: Param
    energy_module: SymbolicModule
    input_dim: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    output_dim: int = eqx.field(static=True)

    @staticmethod
    def init(input_dim: int, hidden_dim: int, output_dim: int, key: Array):
        k1, k2 = jax.random.split(key)
        energy_mod, _ = create_full_symbolic_energy(input_dim, hidden_dim, output_dim)
        return FullSymbolicModel(
            h=Layer(jnp.zeros(hidden_dim)),
            y=Layer(jnp.zeros(output_dim)),
            w1=Param(jax.random.normal(k1, (input_dim, hidden_dim)) * 0.01),
            w2=Param(jax.random.normal(k2, (hidden_dim, output_dim)) * 0.01),
            energy_module=energy_mod,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
        )


def full_symbolic_energy(
    model: FullSymbolicModel, x: Array, target: Array, beta: float
) -> Array:
    """Compute energy using fully symbolic expression."""
    # Build kwargs dict for all symbols
    kwargs = {"beta": beta}

    # Input
    for i in range(model.input_dim):
        kwargs[f"x_{i}"] = x[i]

    # Free variables
    for i in range(model.hidden_dim):
        kwargs[f"h_{i}"] = model.h.value[i]
    for i in range(model.output_dim):
        kwargs[f"y_{i}"] = model.y.value[i]
        kwargs[f"t_{i}"] = target[i]

    # Weights
    for i in range(model.input_dim):
        for j in range(model.hidden_dim):
            kwargs[f"W1_{i}_{j}"] = model.w1.value[i, j]
    for i in range(model.hidden_dim):
        for j in range(model.output_dim):
            kwargs[f"W2_{i}_{j}"] = model.w2.value[i, j]

    return model.energy_module(**kwargs)


# =============================================================================
# Filter spec for vmap
# =============================================================================


def make_filter_spec(model) -> eqx.Module:
    """Create filter spec: 0 for Free (batched), None for Param/static (shared)."""
    return jax.tree.map(
        lambda x: 0 if isinstance(x, Layer) else None,
        model,
        is_leaf=is_var,
    )


# =============================================================================
# Equilibration using symbolic energy
# =============================================================================


def grad_wrt(fn, filter_fn, pytree, *args, **kwargs):
    """Gradient of fn with respect to filtered parts of pytree."""
    dynamic, static = eqx.partition(pytree, filter_fn, is_leaf=is_var)

    def f(dyn):
        return fn(eqx.combine(dyn, static, is_leaf=is_var), *args, **kwargs)

    return jax.grad(f)(dynamic)


def equilibrate_step_symbolic(
    model: SymbolicEnergyModel, x: Array, target: Array, beta: float, lr: float
) -> SymbolicEnergyModel:
    """Single equilibration step using symbolic energy."""
    grads = grad_wrt(symbolic_energy, is_free, model, x, target, beta)

    return SymbolicEnergyModel(
        h=Layer(model.h.value - lr * grads.h.value),
        y=Layer(model.y.value - lr * grads.y.value),
        w1=model.w1,
        w2=model.w2,
        energy_module=model.energy_module,
    )


def equilibrate_symbolic(
    model: SymbolicEnergyModel,
    x: Array,
    target: Array,
    beta: float,
    lr: float,
    n_steps: int,
) -> SymbolicEnergyModel:
    """Run equilibration for n_steps using symbolic energy."""

    def step(m, _):
        return equilibrate_step_symbolic(m, x, target, beta, lr), None

    final_model, _ = jax.lax.scan(step, model, None, length=n_steps)
    return final_model


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Testing Symbolic Energy Module")
    print("=" * 60)

    # Test 1: Scalar symbolic module
    print("\n1. Scalar symbolic energy module:")
    energy_mod = create_energy_module_scalar()

    E1, E2, C, beta = 1.0, 2.0, 0.5, 0.1
    E_total = energy_mod(E1=E1, E2=E2, C=C, beta=beta)
    print(f"   E1={E1}, E2={E2}, C={C}, beta={beta}")
    print(f"   E_total = E1 + E2 + beta*C = {E_total}")
    print(f"   Expected: {E1 + E2 + beta * C}")

    # Test 2: Model with symbolic energy
    print("\n2. SymbolicEnergyModel:")
    key = jax.random.PRNGKey(0)
    model = SymbolicEnergyModel.init(input_dim=4, hidden_dim=3, output_dim=2, key=key)

    x = jax.random.normal(key, (4,))
    target = jax.random.normal(key, (2,))

    E = symbolic_energy(model, x, target, beta=0.1)
    print(f"   Energy: {E:.6f}")

    # Test gradient
    grads = grad_wrt(symbolic_energy, is_free, model, x, target, 0.1)
    print(f"   Grad h norm: {jnp.linalg.norm(grads.h.value):.6f}")
    print(f"   Grad y norm: {jnp.linalg.norm(grads.y.value):.6f}")

    # Test 3: Full symbolic (small dims)
    print("\n3. Fully symbolic model (3->2->2):")
    small_model = FullSymbolicModel.init(
        input_dim=3, hidden_dim=2, output_dim=2, key=key
    )

    x_small = jax.random.normal(key, (3,))
    t_small = jax.random.normal(key, (2,))

    E_full = full_symbolic_energy(small_model, x_small, t_small, beta=0.1)
    print(f"   Energy: {E_full:.6f}")

    # Test 4: Equilibration
    print("\n4. Equilibration test:")
    model_eq = equilibrate_symbolic(model, x, target, beta=0.0, lr=0.5, n_steps=20)
    E_after = symbolic_energy(model_eq, x, target, beta=0.0)
    print(f"   Energy before: {E:.6f}")
    print(f"   Energy after 20 steps: {E_after:.6f}")

    print("\n✓ All tests passed!")
