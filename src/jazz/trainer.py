from abc import abstractmethod
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array
import optax
from torch.utils.data.dataloader import DataLoader

from jazz.estimator import GradientEstimator
from jazz.model import Model


class Trainer:
    model: Model
    train_loader: DataLoader

    def __init__(self, model: Model, train_loader: DataLoader):
        self.model = model
        self.train_loader = train_loader

    @abstractmethod
    def train_step(self, x_batch: Array, target_batch: Array):
        pass

    def train(
        self,
        num_epochs: int,
    ):
        for epoch in range(num_epochs):
            total_correct = 0
            total_samples = 0

            for batch_idx, (data, labels) in enumerate(self.train_loader):
                x_batch = jnp.array(data.numpy().reshape(-1, 784))
                target_batch = jnp.eye(10)[labels.numpy()]

                self.model = self.train_step(self.model, x_batch, target_batch)

                total_samples += x_batch.shape[0]

                if batch_idx % 100 == 0:
                    acc = total_correct / total_samples
                    print(f"Epoch {epoch} | Batch {batch_idx:4d} | Acc: {acc:.4f}")

            epoch_acc = total_correct / total_samples
            print(f"Epoch {epoch} complete | Accuracy: {epoch_acc:.4f}\n")

        print("Training complete!")


class GradTrainer(Trainer):
    optimizer: optax.GradientTransformation
    opt_state: optax.OptState

    def __init__(
        self,
        model: Model,
        train_loader: DataLoader,
        gradient_estimator: GradientEstimator,
        opt_state: optax.OptState,
        optimizer: optax.GradientTransformation,
    ):
        super().__init__(model=model, train_loader=train_loader)

        self.gradient_estimator = gradient_estimator
        self.optimizer = optimizer
        self.opt_state = opt_state

    def train_step(
        self,
        model: Model,
        x_batch: Array,
        target_batch: Array,
        optimizer: optax.GradientTransformation,
        opt_state: optax.OptState,
    ) -> tuple[Model, optax.OptState, Array]:
        """Single training step using filter_vmap."""
        grads, preds = self.gradient_estimator.value_and_grad(
            model, x_batch, target_batch
        )
        updates, opt_state = optimizer.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)

        # Accuracy (output is the last state)
        targets = jnp.argmax(target_batch, axis=1)
        correct = jnp.sum(preds == targets)

        return model, opt_state, correct
