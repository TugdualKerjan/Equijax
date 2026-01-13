from jazz.forward import MLP
import optax

from jazz.trainer import train

model = MLP(in_features=784, out_features=10, hidden_features=256)  # 28x28 MNIST images
# cost = MSE(model.output_layer)
optimizer = optax.adam(learning_rate=0.0015)

train(model, optimizer, num_epochs=1000)
