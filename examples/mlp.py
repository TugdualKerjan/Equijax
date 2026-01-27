import jax
from jazz.estimator import EquiPropEstimator
import optax

from jazz.model import EBM
from jazz.trainer import GradTrainer

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import equinox as eqx

from jazz.utils import is_param, is_wrapper

EquiPropEstimator(
    beta=0.1,
    lr_equi=0.5,
    num_iterations=20,
)

# MNIST data
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
)
train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=True)

# Model - now with arbitrary layers
layer_dims = [784, 128, 10]  # Same as before: input -> hidden -> output

key = jax.random.PRNGKey(0)
model = EBM.init(layer_dims, key)

optimizer = optax.sgd(0.01)
params, _ = eqx.partition(model, is_param, is_leaf=is_wrapper)
opt_state = optimizer.init(params)

trainer = GradTrainer(
    model,
    train_loader=train_loader,
    optimizer=optimizer,
    opt_state=opt_state,
    num_epochs=1000,
)

trainer.train()
