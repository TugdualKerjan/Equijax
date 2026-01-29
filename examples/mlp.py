import jax
import optax

from jazz.model import FactorGraph
from jazz.trainer import GradTrainer
from jazz.estimators.equiprop import EquiPropEstimator
from jazz.factor import LinearReLU
from jazz.types import State, InputState
from jazz.cost import MSE
from jazz.utils import is_param, is_var
from jazz.datasets import get_mnist_dataloader
import equinox as eqx

key = jax.random.PRNGKey(0)
k1, k2, k3, kf1, kf2, kf3 = jax.random.split(key, 6)


# Create 3 unique layers (variables)
input = InputState(shape=(784,), key=k1)
h_1 = State(shape=(100,), key=k2)
# h_2 = State(shape=(64,), key=k3)
output = State(shape=(10,), key=kf3)
target = InputState(shape=(10,), key=kf3)

F1 = LinearReLU(input, h_1, kf1)
# F2 = LinearReLU(h_1, h_2, kf2)
F3 = LinearReLU(h_1, output, kf3)

raw_factors = [F1, F3]

# Instantiate the Graph
# This automatically detects that L1, L2, and L3 appear multiple times
model = FactorGraph(raw_factors, input=input, output=output)
cost = MSE(target=target, output=output)

# We need to create a dummy data loader for the trainer
dummy_data = get_mnist_dataloader(batch_size=128)

# 3. Setup estimator and optimizer
ep_estimator = EquiPropEstimator(
    model=model,
    cost=cost,
    beta=0.1,
    lr_equi=0.5,
    num_iter=20,
)

optimizer = optax.sgd(0.01)
params, _ = eqx.partition(model, is_param, is_leaf=is_var)
opt_state = optimizer.init(params)

# 4. Setup trainer
# The trainer expects a dataloader, so we'll pass a dummy one
trainer = GradTrainer(
    model=model,
    cost=cost,
    train_loader=dummy_data,
    grad_estimator=ep_estimator,
    optimizer=optimizer,
    opt_state=opt_state,
)

trainer.train(num_epochs=1)
