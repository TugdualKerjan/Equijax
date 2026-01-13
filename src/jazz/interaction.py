# import equinox as eqx
# import jax
# import jax.numpy as jnp

# from jazz.types import Energy


# class Interaction(eqx.Module):
#     vars: list[jax.Array]


# class LinearInteraction(Interaction):
#     layer_1_ref: jax.Array
#     layer_2_ref: jax.Array
#     linear: eqx.nn.Linear
#     shared_layers: eqx.nn.Shared

#     def __init__(self, layer_1: jax.Array, layer_2: jax.Array, key: jax.Array):
#         self.layer_1_ref = layer_1
#         self.layer_2_ref = layer_2

#         # Initialize the linear layer with weights
#         self.linear = eqx.nn.Linear(in_features=layer_1.shape[0], out_features=layer_2.shape[0], use_bias=False, key=key)

#         # Set up shared layers structure
#         shared_dict = {id(layer_1): layer_1, id(layer_2): layer_2}

#         # Use eqx.nn.Shared to manage shared layer states
#         self.shared_layers = eqx.nn.Shared(shared_dict, where=, get=)

#         self.vars = [layer_1, layer_2]

#     def __call__(self) -> Energy:
#         """Energy of this interaction.

#         Args:
#             shared_state: Dictionary mapping layer references to their current states.

#         Returns:
#             The energy of the interaction between layer_1 and layer_2.
#         """

#         prediction = self.forward()

#         _, layer_2 = self.shared_layers()
#         return jnp.sum((layer_2 - prediction) ** 2)

#     def forward(self) -> jax.Array:
#         """Forward pass through the layer.

#         Args:
#             layer_1_state: The state of layer 1.

#         Returns:
#             The predicted output for layer 2.
#         """
#         layer_1, _ = self.shared_layers()
#         output = self.linear(layer_1)
#         return jax.nn.relu(output)
