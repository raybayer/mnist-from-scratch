"""One neuron for a handwritten five. Run with Cmd+Shift+B."""
import numpy as np

with np.load("data/mnist.npz") as data:
    image = data["x_train"][0]
    label = data["y_train"][0]

x = image.flatten() / 255
print("True digit:", label)
print("Input shape:", x.shape)

if label == 5:
    y = 1
else:
    y = 0  

# Initial parameters, before any learning.
rng = np.random.default_rng(42)
w = rng.normal(loc=0.0, scale=0.01, size=x.size)
b = 0.0

print("Weight shape:", w.shape)
print("First three weights:", w[:3])

# Your turn: calculate the score z using x, w and b. Then print z.

z = np.dot(x, w) + b
print("Score z:", z)

p = 1 / (1 + np.exp(-z))
print ("predicted probability", p)

loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
print("loss:", loss)

learning_rate = 0.1

# Calculate gradients
weight_gradient = (p - y) * x
bias_gradient = (p - y)

# Inspect one weight before learning
print("Original weight:", w[405])
print("Original bias:", b)

# Update parameters
w = w - learning_rate * weight_gradient
b = b - learning_rate * bias_gradient

# Inspect after learning
print("Updated weight:", w[405])
print("Updated bias:", b) 

# Forward pass after learning

z_new = np.dot(x,w) + b
p_new = 1 / (1 + np.exp(-z_new))
loss_new = -(y * np.log(p_new) + (1 - y) * np.log(1 - p_new))

print("Updated probability:", p_new)
print("Updated loss:", loss_new)

with np.load("data/mnist.npz") as data:
    image_2 = data["x_train"][1]
    label_2 = data["y_train"][1]