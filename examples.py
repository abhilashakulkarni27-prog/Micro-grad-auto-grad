from src import *

# Input data
X = tensor.Tensor([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

Y = tensor.Tensor([
    [0],
    [1],
    [1],
    [0]
])

# Network
layer1 = nn.Layer(2, 4)
layer2 = nn.Layer(4, 1)

params = layer1.parameters() + layer2.parameters()

# Training
for epoch in range(10000):

    h = nn.sigmoid(layer1(X))
    out = nn.sigmoid(layer2(h))

    loss = losses.squared_error(out, Y)

    optim.zero_grad(params)
    loss.backprop()
    optim.optimiser(params, 0.1)

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss = {loss.data}")

# Prediction
with tensor.no_grad():
    h = nn.sigmoid(layer1(X))
    out =nn.sigmoid(layer2(h))

print("\nPredictions:")
print(out.data)