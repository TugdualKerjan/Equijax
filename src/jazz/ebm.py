# EBM should be a function that takes in a pytree and returns a pytree.

# from jazz.interaction import Interaction
# from jazz.types import Energy


# class EBM(Interaction):
#     interactions: list[Interaction]

#     def __init__(self, interactions: list[Interaction]):
#         self.interactions = interactions
#         self.vars = sum([interaction.vars for interaction in interactions], [])

#     # def __call__(self) -> Energy:
#     #     """Compute the total energy of the EBM.

#     #     Returns:
#     #         Total energy of the EBM.
#     #     """
#     #     total_energy = 0.0
#     #     for interaction in self.interactions:
#     #         total_energy += interaction()
#     #     return total_energy

#     def free_phase(self, num_steps: int = 10):
#         """Compute the free phase of the EBM.

#         Args:
#             num_steps: Number of free phase optimization steps.

#         Returns:
#             Updated MLP with optimized shared layers.
#         """
#         optimizer = optax.adam(learning_rate=0.01)

#         # Get current shared layers
#         optimizer_state = optimizer.init(shared_layers)

#         # Optimize the shared layers
#         for _ in range(num_steps):
#             grads = jax.grad(self.__call__)()
#             updates, optimizer_state = optimizer.update(grads, optimizer_state, shared_layers)
#             shared_layers = optax.apply_updates(shared_layers, updates)

#         # Return updated model with new shared layers
#         return eqx.tree_at(lambda x: x.interactions[0].shared_layers, self, shared_layers)
