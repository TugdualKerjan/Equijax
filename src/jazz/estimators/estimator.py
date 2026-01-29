from abc import abstractmethod
import equinox as eqx
from jaxtyping import Array

from jazz.model import FactorGraph


class GradEstimator(eqx.Module):
    """Abstract base class for gradient estimators."""

    @abstractmethod
    def filter_value_and_grad(
        self, model: FactorGraph, cost: FactorGraph, x_batch: Array, target_batch: Array
    ) -> tuple[FactorGraph, Array]:
        """Calculate gradients for the given model and batch."""
        raise NotImplementedError
