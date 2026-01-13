from equinox.nn import Linear
import jax
import equinox as eqx

from jazz.forward import MLP
from jazz.variable import Layer


class EquiPropEstimator:
    def __init__(
        self,
        # cost: Interaction,
        beta: float = 1,
        equilibrium_lr: float = 0.001,
        num_iterations: int = 10,
    ):
        self.beta = beta
        self.equilibrium_lr = equilibrium_lr
        self.num_iterations = num_iterations

    # def __call__(self, state: State, beta: float) -> Energy:
    #     """Compute the energy of the model given the state.

    #     In the case of EquiProp, it's E + beta * C where C is the cost interaction.

    #     Args:
    #         state: The current state of the EBM.
    #         beta: The nudging factor.

    #     Returns:
    #         The total energy of the model.

    #     """
    #     return self.model(state) + beta * self.cost(state)

    def equiprop(self, model: MLP, multi: int) -> MLP:
        """Compute the gradients of the model parameters using equilibrium propagation."""
        model = eqx.tree_at(
            lambda m: m.interaction_3.weight,
            model,
            jax.numpy.ones((model.interaction_3.weight.shape)) * self.beta * multi,
        )

        model = MLP.equilibriate(model, num_steps=self.num_iterations)

        # Phase 3: Compute parameter gradients using equilibrium propagation formula
        # Gradient = (1/BETA) * (nudged_state - free_state)
        layers, parameters = eqx.partition(
            model,
            lambda x: isinstance(x, Layer),
            is_leaf=lambda x: isinstance(x, Layer) or isinstance(x, Linear),
        )

        def partial_grad(tree_grads, complement_model):
            combined = eqx.combine(
                tree_grads,
                complement_model,
                is_leaf=lambda x: isinstance(x, Layer) or isinstance(x, Linear),
            )
            return MLP.__call__(combined)

        grads = jax.grad(partial_grad)(parameters, layers)
        grads = jax.tree.map(lambda g: g / (self.beta * multi), grads)
        model = eqx.tree_at(
            lambda m: m.interaction_3.weight,
            model,
            jax.numpy.zeros((model.interaction_3.weight.shape)),
        )
        return grads
