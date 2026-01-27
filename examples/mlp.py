import jax
import optax

from jazz.model import EBM
from jazz.trainer import GradTrainer
from jazz.datasets import get_mnist_dataloader
from jazz.utils import is_param, is_wrapper
from jazz.estimator import EquiPropEstimator, BackpropEstimator

import equinox as eqx


ep_estimator = EquiPropEstimator(
    beta=0.1,
    lr_equi=0.5,
    num_iterations=20,
)

bp_estimator = BackpropEstimator()

# MNIST data
train_loader = get_mnist_dataloader(batch_size=128)

# Model - now with arbitrary layers
layer_dims = [784, 128, 128, 10]

key = jax.random.PRNGKey(0)
model = EBM.build_model(layer_dims, key)

optimizer = optax.sgd(0.01)
params, _ = eqx.partition(model, is_param, is_leaf=is_wrapper)
opt_state = optimizer.init(params)

trainer = GradTrainer(
    model,
    train_loader=train_loader,
    grad_estimator=ep_estimator,
    optimizer=optimizer,
    opt_state=opt_state,
)

print(f"Training on MNIST with EquiProp ({len(layer_dims) - 1} layers)\n")
print(f"Layer dimensions: {layer_dims}\n")

trainer.train(num_epochs=100)
