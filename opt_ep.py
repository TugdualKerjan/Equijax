"""
EquiProp with Equinox - using filter_vmap to batch over free variables only
"""

import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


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
# Model
# =============================================================================


class Model(eqx.Module):
    h: Layer
    y: Layer
    w1: Param
    w2: Param

    @staticmethod
    def init(input_dim: int, hidden_dim: int, output_dim: int, key: Array):
        k1, k2 = jax.random.split(key)
        return Model(
            h=Layer(jnp.zeros(hidden_dim)),
            y=Layer(jnp.zeros(output_dim)),
            w1=Param(jax.random.normal(k1, (input_dim, hidden_dim)) * 0.01),
            w2=Param(jax.random.normal(k2, (hidden_dim, output_dim)) * 0.01),
        )

    def with_batch_state(self, batch_size: int) -> "Model":
        """Return model with batched free variables."""
        hidden_dim = self.h.value.shape[-1]
        output_dim = self.y.value.shape[-1]
        return Model(
            h=Layer(jnp.zeros((batch_size, hidden_dim))),
            y=Layer(jnp.zeros((batch_size, output_dim))),
            w1=self.w1,
            w2=self.w2,
        )


# =============================================================================
# Filter spec for vmap
# =============================================================================


def make_filter_spec(model: Model) -> Model:
    """Create filter spec: 0 for Free (batched), None for Param (shared)."""
    return jax.tree.map(
        lambda x: 0 if isinstance(x, Layer) else None,
        model,
        is_leaf=is_var,
    )


# =============================================================================
# Energy and equilibration
# =============================================================================


@jax.jit
def energy(model: Model, x: Array, target: Array, beta: float) -> Array:
    """Energy for single sample."""
    h = model.h.value
    y = model.y.value
    w1 = model.w1.value
    w2 = model.w2.value

    h_pred = jnp.tanh(x @ w1)
    y_pred = jnp.tanh(h @ w2)

    e1 = jnp.sum((h - h_pred) ** 2)
    e2 = jnp.sum((y - y_pred) ** 2)
    c = jnp.sum((y - target) ** 2)

    return e1 + e2 + beta * c


def grad_wrt(fn, filter_fn, pytree, *args, **kwargs):
    """Gradient of fn with respect to filtered parts of pytree."""
    dynamic, static = eqx.partition(pytree, filter_fn, is_leaf=is_var)

    def f(dyn):
        return fn(eqx.combine(dyn, static, is_leaf=is_var), *args, **kwargs)

    return jax.grad(f)(dynamic)


@jax.jit
def equilibrate_step(
    model: Model, x: Array, target: Array, beta: float, lr: float
) -> Model:
    """Single equilibration step."""
    grads = grad_wrt(energy, is_free, model, x, target, beta)

    return Model(
        h=Layer(model.h.value - lr * grads.h.value),
        y=Layer(model.y.value - lr * grads.y.value),
        w1=model.w1,
        w2=model.w2,
    )


@jax.jit
def equilibrate(
    model: Model, x: Array, target: Array, beta: float, lr: float, n_steps: int
) -> Model:
    """Run equilibration for n_steps."""

    def step(m, _):
        return equilibrate_step(m, x, target, beta, lr), None

    final_model, _ = jax.lax.scan(step, model, None, length=20)
    return final_model


@jax.jit
def compute_weight_grads(
    model_free: Model, model_nudged: Model, x: Array, target: Array, beta: float
) -> Model:
    """Contrastive Hebbian weight gradients."""
    grad_free = grad_wrt(energy, is_param, model_free, x, target, 0.0)
    grad_nudged = grad_wrt(energy, is_param, model_nudged, x, target, beta)

    return Model(
        h=model_free.h,  # unchanged
        y=model_free.y,  # unchanged
        w1=Param((grad_nudged.w1.value - grad_free.w1.value) / beta),
        w2=Param((grad_nudged.w2.value - grad_free.w2.value) / beta),
    )


# =============================================================================
# Training
# =============================================================================


@jax.jit
def train_step(
    model: Model,
    x_batch: Array,
    target_batch: Array,
    beta: float,
    lr_equi: float,
    lr_weight: float,
) -> tuple[Model, Array]:
    """Single training step using filter_vmap."""
    batch_size = x_batch.shape[0]

    # Add batch dimension to free variables
    model = model.with_batch_state(batch_size)

    # Filter spec: batch over Free, share Param
    filter_spec = make_filter_spec(model)

    # Free phase (beta=0)
    model_free = eqx.filter_vmap(
        equilibrate,
        in_axes=(filter_spec, 0, 0, None, None, None),
        out_axes=filter_spec,
    )(model, x_batch, target_batch, 0.0, lr_equi, 20)

    # Nudged phase
    model_nudged = eqx.filter_vmap(
        equilibrate,
        in_axes=(filter_spec, 0, 0, None, None, None),
        out_axes=filter_spec,
    )(model_free, x_batch, target_batch, beta, lr_equi, 20)

    # Weight gradients
    grads = eqx.filter_vmap(
        compute_weight_grads,
        in_axes=(filter_spec, filter_spec, 0, 0, None),
    )(model_free, model_nudged, x_batch, target_batch, beta)

    # Average gradients over batch
    avg_grads = eqx.tree_at(
        lambda m: (m.w1.value, m.w2.value),
        grads,
        (jnp.mean(grads.w1.value, axis=0), jnp.mean(grads.w2.value, axis=0)),
    )

    # Update weights only
    new_model = Model(
        h=Layer(jnp.zeros_like(model.h.value[0])),  # reset to unbatched
        y=Layer(jnp.zeros_like(model.y.value[0])),
        w1=Param(model.w1.value - lr_weight * avg_grads.w1.value),
        w2=Param(model.w2.value - lr_weight * avg_grads.w2.value),
    )

    # Accuracy
    preds = jnp.argmax(model_free.y.value, axis=1)
    targets = jnp.argmax(target_batch, axis=1)
    correct = jnp.sum(preds == targets)

    return new_model, correct


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    # MNIST data
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )
    train_dataset = datasets.MNIST(
        "./data", train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    # Model
    input_dim = 784
    hidden_dim = 128
    output_dim = 10

    key = jax.random.PRNGKey(0)
    model = Model.init(input_dim, hidden_dim, output_dim, key)

    # Hyperparams
    beta = 0.1
    lr_equi = 0.5
    lr_weight = 0.01

    print("Training on MNIST with EquiProp\n")

    for epoch in range(5):
        total_correct = 0
        total_samples = 0

        for batch_idx, (data, labels) in enumerate(train_loader):
            x_batch = jnp.array(data.numpy().reshape(-1, 784))
            target_batch = jnp.eye(10)[labels.numpy()]

            model, correct = train_step(
                model,
                x_batch,
                target_batch,
                beta,
                lr_equi,
                lr_weight,
            )

            total_correct += correct
            total_samples += x_batch.shape[0]

            if batch_idx % 100 == 0:
                acc = total_correct / total_samples
                print(f"Epoch {epoch} | Batch {batch_idx:4d} | Acc: {acc:.4f}")

        epoch_acc = total_correct / total_samples
        print(f"Epoch {epoch} complete | Accuracy: {epoch_acc:.4f}\n")

    print("Training complete!")
