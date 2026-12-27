"""Two images, one neuron. Run with Cmd+Shift+B."""
import numpy as np

with np.load("data/mnist.npz") as data:
    images = data["x_train"][:2]
    labels = data["y_train"][:2]

# Keep one row per image.
X = images.reshape(2, 784) / 255
y = (labels == 5).astype(int)

# Same starting weights as lesson02.py.
rng = np.random.default_rng(42)
w = rng.normal(loc=0.0, scale=0.01, size=784)
b = 0.0

print("Digits:", labels)
print("Targets:", y)
print("X shape:", X.shape)
print("w shape:", w.shape)

# Your turn. Compute both scores in one line, then print them.
z =  X @ w + b

print("Scores:", z)

# Sigmoid activation
p = 1 / (1 + np.exp(-z))

# Prediction errors
error = p - y
               
# Average bias gradient
bias_gradient = np.mean(error)

print("Probabilities:", p)
print("Errors:", error)
print("Bias gradient:", bias_gradient)


print(X.shape)
print(X.T.shape)
print(error.shape)

weight_gradient = X.T @ error / len(error)

print(weight_gradient.shape)
print(weight_gradient[405])

learning_rate = 0.1

# Update parameters
w = w - weight_gradient * learning_rate
b = b - bias_gradient * learning_rate

# Repeat forward pass
z_new = X @ w + b
p_new = 1 / (1 + np.exp(-z_new))

print("Original probabilities:", p)
print("Updated probabilities:", p_new)