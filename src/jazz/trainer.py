import jax
from abc import abstractmethod
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array
import optax
from torch.utils.data.dataloader import DataLoader

from jazz.estimators.estimator import GradEstimator
from jazz.model import FactorGraph
from jazz.types import InputState
from jazz.utils import is_var


class Trainer:
    model: FactorGraph
    cost: FactorGraph
    train_loader: DataLoader

    def __init__(self, model: FactorGraph, cost: FactorGraph, train_loader: DataLoader):
        self.model = model
        self.cost = cost
        self.train_loader = train_loader

    @abstractmethod
    def train_step(
        self, model: FactorGraph, cost: FactorGraph, x_batch: Array, target_batch: Array
    ) -> tuple[FactorGraph, Array]:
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

                self.model, preds = self.train_step(
                    self.model, self.cost, x_batch, target_batch
                )

                targets = jnp.argmax(target_batch, axis=1)

                total_correct += jnp.sum(jnp.argmax(preds, axis=1) == targets)
                total_samples += x_batch.shape[0]

                # if batch_idx % 100 == 0:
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
        model: FactorGraph,
        cost: FactorGraph,
        train_loader: DataLoader,
        grad_estimator: GradEstimator,
        opt_state: optax.OptState,
        optimizer: optax.GradientTransformation,
    ):
        super().__init__(model=model, cost=cost, train_loader=train_loader)

        self.grad_estimator = grad_estimator
        self.optimizer = optimizer
        self.opt_state = opt_state

    def train_step(
        self,
        model: FactorGraph,
        cost: FactorGraph,
        x_batch: Array,
        target_batch: Array,
    ) -> tuple[FactorGraph, Array]:
        """Single training step using filter_vmap."""
        model = eqx.tree_at(lambda m: m.input.value, model, x_batch)
        cost = eqx.tree_at(lambda m: m.input.value, cost, target_batch)

        filter_model = jax.tree.map(
            lambda x: 0 if isinstance(x, InputState) else None,
            model,
            is_leaf=is_var,
        )
        filter_cost = jax.tree.map(
            lambda x: 0 if isinstance(x, InputState) else None,
            cost,
            is_leaf=is_var,
        )

        # Get gradients from equilibrium propagation
        grads, preds = eqx.filter_vmap(
            self.grad_estimator.filter_value_and_grad,
            in_axes=(filter_model, filter_cost, 0, 0),
            out_axes=(0, 0),
        )(model, cost, x_batch, target_batch)

        updates, self.opt_state = self.optimizer.update(grads, self.opt_state)  # type: ignore
        model = eqx.apply_updates(model, updates)

        return model, preds
