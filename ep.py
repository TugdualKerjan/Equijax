"""
EquiProp with Equinox - using filter_vmap to batch over free variables only
Generalized to arbitrary number of layers.
"""

import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array
import optax
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =============================================================================
# Wrapper types for filtering
# =============================================================================


class Free(eqx.Module):
    """Free variable - optimized during equilibration, batched."""

    value: Array


class Param(eqx.Module):
    """Learnable parameter - optimized during training, shared across batch."""

    value: Array


def is_free(x) -> bool:
    return isinstance(x, Free)


def is_param(x) -> bool:
    return isinstance(x, Param)


def is_wrapper(x) -> bool:
    return isinstance(x, (Free, Param))


# =============================================================================
# Model
# =============================================================================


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


# =============================================================================
# Filter spec for vmap
# =============================================================================


def make_filter_spec(model: Model) -> Model:
    """Create filter spec: 0 for Free (batched), None for Param (shared)."""
    return jax.tree.map(
        lambda x: 0 if isinstance(x, Free) else None,
        model,
        is_leaf=is_wrapper,
    )


# =============================================================================
# Energy and equilibration
# =============================================================================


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


def grad_wrt(fn, filter_fn, pytree, *args, **kwargs):
    """Gradient of fn with respect to filtered parts of pytree."""
    dynamic, static = eqx.partition(pytree, filter_fn, is_leaf=is_wrapper)

    def f(dyn):
        return fn(eqx.combine(dyn, static, is_leaf=is_wrapper), *args, **kwargs)

    return jax.grad(f)(dynamic)


@jax.jit
def equilibrate_step(
    model: Model, x: Array, target: Array, beta: float, lr: float
) -> Model:
    """Single equilibration step."""
    grads = grad_wrt(energy, is_free, model, x, target, beta)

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
        return equilibrate_step(m, x, target, beta, lr), None

    final_model, _ = jax.lax.scan(step, model, None, length=20)
    return final_model


@jax.jit
def compute_weight_grads(
    model_free: Model, model_nudged: Model, x: Array, target: Array, beta: float
) -> Model:
    """Contrastive Hebbian weight gradients. Returns full pytree with None for states."""
    grad_free = grad_wrt(energy, is_param, model_free, x, target, 0.0)
    grad_nudged = grad_wrt(energy, is_param, model_nudged, x, target, beta)

    weight_grads = [
        Param((gn.value - gf.value) / beta)
        for gf, gn in zip(grad_free.params, grad_nudged.params)
    ]

    # Return pytree with None for states, grads for params
    return Model(states=[None for _ in model_free.states], params=weight_grads)


# =============================================================================
# Training
# =============================================================================


def train_step(
    model: Model,
    x_batch: Array,
    target_batch: Array,
    beta: float,
    lr_equi: float,
    optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
) -> tuple[Model, optax.OptState, Array]:
    """Single training step using filter_vmap."""
    # Filter spec: batch over Free, share Param
    filter_spec = make_filter_spec(model)

    # Free phase (beta=0)
    model_free = eqx.filter_vmap(
        equilibrate,
        in_axes=(None, 0, 0, None, None, None),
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
    avg_grads = jax.tree.map(
        lambda m: Param(jnp.mean(m.value, axis=0)) if is_param(m) else m,
        grads,
        is_leaf=is_wrapper,
    )

    updates, opt_state = optimizer.update(avg_grads, opt_state)
    model = eqx.apply_updates(model, updates)

    # Accuracy (output is the last state)
    preds = jnp.argmax(model_free.states[-1].value, axis=1)
    targets = jnp.argmax(target_batch, axis=1)
    correct = jnp.sum(preds == targets)

    return model, opt_state, correct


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
    train_loader = DataLoader(
        train_dataset, batch_size=128, shuffle=True, drop_last=True
    )

    # Model - now with arbitrary layers
    layer_dims = [784, 128, 10]  # Same as before: input -> hidden -> output

    key = jax.random.PRNGKey(0)
    model = Model.init(layer_dims, key)

    # Hyperparams
    beta = 0.1
    lr_equi = 0.5
    lr_weight = 0.01

    optimizer = optax.sgd(lr_weight)
    params, _ = eqx.partition(model, is_param, is_leaf=is_wrapper)
    opt_state = optimizer.init(params)

    print(f"Training on MNIST with EquiProp ({len(layer_dims) - 1} layers)\n")
    print(f"Layer dimensions: {layer_dims}\n")

    for epoch in range(5):
        total_correct = 0
        total_samples = 0

        for batch_idx, (data, labels) in enumerate(train_loader):
            x_batch = jnp.array(data.numpy().reshape(-1, 784))
            target_batch = jnp.eye(10)[labels.numpy()]

            model, opt_state, correct = train_step(
                model,
                x_batch,
                target_batch,
                beta,
                lr_equi,
                optimizer,
                opt_state,
            )

            total_correct += correct
            total_samples += x_batch.shape[0]

            if batch_idx % 100 == 0:
                acc = total_correct / total_samples
                print(f"Epoch {epoch} | Batch {batch_idx:4d} | Acc: {acc:.4f}")

        epoch_acc = total_correct / total_samples
        print(f"Epoch {epoch} complete | Accuracy: {epoch_acc:.4f}\n")

    print("Training complete!")
