from equinox.nn import Linear
import optax
import jax
import jax.numpy as jnp
from jazz.types import Energy
import equinox as eqx

from jazz.variable import Layer


class MLP(eqx.Module):
    input_layer: Layer
    hidden_layer: Layer
    output_layer: Layer
    target_layer: Layer

    interaction_1: eqx.nn.Linear
    interaction_2: eqx.nn.Linear
    interaction_3: eqx.nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int,
        num_layers: int = 3,
        key=None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)

        # Create shared layer arrays
        self.input_layer = Layer(jnp.zeros((in_features,)))
        self.hidden_layer = Layer(jnp.zeros((hidden_features,)))
        self.output_layer = Layer(jnp.zeros((out_features,)))
        self.target_layer = Layer(jnp.zeros((out_features,)))

        # Create interactions with shared layers
        key1, key2, key3 = jax.random.split(key, 3)
        self.interaction_1 = eqx.nn.Linear(
            in_features=in_features,
            out_features=hidden_features,
            use_bias=False,
            key=key1,
        )
        self.interaction_2 = eqx.nn.Linear(
            in_features=hidden_features,
            out_features=out_features,
            use_bias=False,
            key=key2,
        )
        self.interaction_3 = eqx.nn.Linear(
            in_features=1,
            out_features=1,
            use_bias=False,
            key=key3,
        )

    def __call__(self) -> Energy:
        """Compute the energy of the MLP.

        Returns:
            Energy of the MLP.
        """
        energy = jnp.zeros((1,))
        energy += MLP.energy(
            self.input_layer.layer, self.hidden_layer.layer, self.interaction_1.weight
        )
        energy += MLP.energy(
            self.hidden_layer.layer, self.output_layer.layer, self.interaction_2.weight
        )
        energy += (
            MLP.cost(self.output_layer.layer, self.target_layer.layer)
            * self.interaction_3.weight
        )

        return energy.flatten()[0]

    @staticmethod
    def cost(output_layer: jax.Array, target_layer: jax.Array) -> Energy:
        """Compute the cost of the MLP.

        Returns:
            Cost of the MLP.
        """
        return jnp.sum((output_layer - target_layer) ** 2)

    @staticmethod
    def energy(
        layer_1: jax.Array, layer_2: jax.Array, interaction: jax.Array
    ) -> Energy:
        """Compute the energy of the MLP.

        Returns:
            Energy of the MLP.
        """
        return jnp.sum((layer_2 - MLP.forward(layer_1, interaction))) ** 2

    @staticmethod
    def forward(layer_1: jax.Array, interaction: jax.Array) -> jax.Array:
        """Forward pass through the layer.

        Args:
            layer_1_state: The state of layer 1.

        Returns:
            The predicted output for layer 2.
        """
        output = interaction @ layer_1
        return jax.nn.relu(output)

    @staticmethod
    def equilibriate(self: "MLP", num_steps: int = 10) -> "MLP":
        """Compute the free phase of the EBM.

        Args:
            num_steps: Number of free phase optimization steps.

        Returns:
            Updated MLP with optimized shared layers.
        """
        optimizer = optax.adam(learning_rate=0.01)
        optimizer_state = optimizer.init(self)

        layers, rest = eqx.partition(
            self,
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

        for _ in range(num_steps):
            grads = jax.grad(partial_grad)(layers, rest)
            updates, optimizer_state = optimizer.update(grads, optimizer_state)
            self = eqx.apply_updates(self, updates)

        # Return updated model with new shared layers
        return self
