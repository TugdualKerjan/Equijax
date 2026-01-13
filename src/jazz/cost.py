# class MSE(Interaction):
#     output_layer: Layer
#     target_layer: Layer

#     def __init__(self, output_layer: Layer):
#         self.output_layer = output_layer
#         self.target_layer = Layer(size=self.output_layer.size)

#         self.vars = [output_layer, self.target_layer]

#     def __call__(self, state: State) -> Energy:
#         """Compute the mean squared error between the output layer and the target.

#         Args:
#             output_layer: The output layer of the network.
#             target: The target layer.

#         Returns:
#             The mean squared error.

#         """
#         return jnp.mean((state[self.output_layer] - state[self.target_layer]) ** 2)
