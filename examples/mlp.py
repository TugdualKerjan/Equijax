import jax
import jax.numpy as jnp
import optax

from jazz.model import FactorGraph
from jazz.trainer import GradTrainer
from jazz.datasets import get_mnist_dataloader
from jazz.utils import is_parameter, is_node
from jazz.estimator import EquiPropEstimator
from jazz.symbolic import Scalar, Parameter, tanh

import equinox as eqx

# 1. Define the model using symbolic expressions (scalar example from notebook)
x = Scalar("x", init_method="ones", init_scale=2.0)
s_1 = Scalar("s_1", init_method="zeros")
y = Scalar("y", init_method="zeros")
t = Scalar("t", init_method="ones", init_scale=0.8)
W_1 = Parameter("W_1", init_method="normal", init_scale=0.5)
W_2 = Parameter("W_2", init_method="normal", init_scale=0.5)

variables = [x, s_1, y, t]
parameters = [W_1, W_2]

# Define energy factors
factor1 = 0.5 * (s_1.symbol() - tanh(W_1.symbol() * x.symbol())) ** 2
factor2 = 0.5 * (y.symbol() - tanh(W_2.symbol() * s_1.symbol())) ** 2
factor3 = 0.5 * (y.symbol() - t.symbol()) ** 2
expressions = [factor1, factor2, factor3]

# 2. Create the FactorGraph model
key = jax.random.PRNGKey(123)
model = FactorGraph.from_variables_and_expressions(variables, parameters, expressions, key=key)

# We need to create a dummy data loader for the trainer
dummy_data = [(jnp.array([[0.0]]), jnp.array([[0.0]]))]

# 3. Setup estimator and optimizer
ep_estimator = EquiPropEstimator(
    beta=0.1,
    lr_equi=0.1,
    num_iterations=20,
)

optimizer = optax.sgd(0.01)
params, _ = eqx.partition(model, is_parameter, is_leaf=is_node)
opt_state = optimizer.init(params)

# 4. Setup trainer
# The trainer expects a dataloader, so we'll pass a dummy one
trainer = GradTrainer(
    model,
    train_loader=dummy_data,
    grad_estimator=ep_estimator,
    optimizer=optimizer,
    opt_state=opt_state,
)

print("Training a simple scalar network.\n")

# We can't use the full train method as it's designed for MNIST.
# Let's do a single training step.
model, preds = trainer.train_step(model, jnp.array([[2.0]]), jnp.array([[0.8]]))

print("Training step completed.")
print("Learned parameters:")
for node in model.nodes:
    if node.is_parameter():
        print(f"  {node.name}: {node.value}")

print("\nFree variables:")
for node in model.nodes:
    if node.is_free_variable():
        print(f"  {node.name}: {node.value}")