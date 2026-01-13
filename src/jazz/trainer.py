from equinox.nn import Linear
import jax
import jax.numpy as jnp
import equinox as eqx
import optax
import torch
import torchvision
import torchvision.transforms as transforms

# from jazz.ebm import EBM
from jazz.equiprop import EquiPropEstimator
from jazz.forward import MLP
from jazz.variable import Layer


def load_mnist_data(batch_size=12):
    """Load MNIST dataset and return train dataloader."""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    train_dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )

    return train_dataloader


def train(
    model: MLP,
    # cost: Interaction,  # TODO Should be an EBM
    optimizer: optax.GradientTransformationExtraArgs,
    num_epochs: int,
    batch_size: int = 12,
):
    """Train the model using MNIST dataset."""
    # Load MNIST data
    train_dataloader = load_mnist_data(batch_size)

    # Initialize model layers with proper shapes for MNIST (28x28=784 inputs, 10 outputs)
    model = eqx.tree_at(
        lambda m: m.input_layer.layer, model, jnp.ones((batch_size, 784))
    )
    model = eqx.tree_at(
        lambda m: m.hidden_layer.layer, model, jnp.ones((batch_size, 256))
    )
    model = eqx.tree_at(
        lambda m: m.output_layer.layer, model, jnp.ones((batch_size, 10))
    )
    model = eqx.tree_at(
        lambda m: m.target_layer.layer, model, jnp.ones((batch_size, 10))
    )

    optimizer_state = optimizer.init(
        eqx.filter(model, lambda x: not isinstance(x, Layer))
    )

    grad_estimator = EquiPropEstimator()

    multi = 1
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_energy = 0.0
        num_batches = 0

        for data, targets in train_dataloader:
            # Convert PyTorch tensors to JAX arrays and flatten images
            data_np = data.numpy().reshape(data.shape[0], -1)  # Flatten 28x28 to 784
            targets_np = targets.numpy()

            # Convert to one-hot encoding for targets
            targets_onehot = jnp.eye(10)[targets_np]

            # Set input and target data
            model = eqx.tree_at(
                lambda m: m.input_layer.layer, model, jnp.array(data_np)
            )
            model = eqx.tree_at(lambda m: m.target_layer.layer, model, targets_onehot)

            # Create filter_spec that matches the full structure
            filter_spec = jax.tree.map(
                lambda x: 0 if isinstance(x, Layer) else None,
                model,
                is_leaf=lambda x: isinstance(x, Layer) or isinstance(x, Linear),
            )
            model = eqx.filter_vmap(
                MLP.equilibriate,
                in_axes=(filter_spec,),
                out_axes=filter_spec,
            )(model)
            multi = -multi
            grads = eqx.filter_vmap(
                grad_estimator.equiprop,
                in_axes=(filter_spec, None),
            )(model, multi)
            grads = jax.tree.map(lambda x: jnp.mean(x, axis=0), grads)
            updates, optimizer_state = optimizer.update(grads, optimizer_state)
            model = eqx.apply_updates(model, updates)

            # Calculate loss and energy for this batch
            loss = jax.vmap(model.cost)(
                model.output_layer.layer, model.target_layer.layer
            ).mean()
            energy = jax.vmap(MLP.__call__, in_axes=(filter_spec,))(model).mean()

            epoch_loss += loss
            epoch_energy += energy
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        avg_energy = epoch_energy / num_batches

        if epoch % 1 == 0:
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}, Energy: {avg_energy:.4f}")
