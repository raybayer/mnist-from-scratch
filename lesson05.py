"""Ten digit scores per image. Run with Cmd+Shift+B."""
import numpy as np

with np.load("data/mnist.npz") as data:
    images = data["x_train"][:2]
    y = data["y_train"][:2]  # Keep the actual digit labels.

X = images.reshape(2, 784) / 255

# Each column of W belongs to one digit, from 0 through 9.
rng = np.random.default_rng(42)
W = rng.normal(loc=0.0, scale=0.01, size=(784, 10))
b = np.zeros(10)

print("Digits:", y)
print("Shapes:", X.shape, W.shape, b.shape)

# Compute all scores in Z, then print Z.shape and Z.'

Z = X @ W + b

print(Z.shape)
print(Z)

max_scores = np.max(Z, axis=1, keepdims=True)

print(max_scores)

Z_shifted = Z - max_scores

# Exponentiate every shifted score
exp_scores = np.exp(Z_shifted)

# Sum the exponentials within each row
sum_exp_scores = np.sum(exp_scores, axis = 1, keepdims=True)

# Calculate softmax probabilities
P = exp_scores / sum_exp_scores

print(P)
print(np.sum(P, axis=1))

predictions = np.argmax(P, axis=1)

print("Predicted digits:", predictions)
print("Actual digits:", y)

probability_1 = P [0] [y[0]]
probability_2 = P[1] [y[1]] 

print("probability 1:", probability_1)
print("probability 2:", probability_2)

loss_1 = -np.log(probability_1)
loss_2 = -np.log(probability_2)

average_loss = np.mean([loss_1, loss_2])

print("Average loss:", average_loss)

correct_probabilities = P[np.arange(len(y)), y]

print(correct_probabilities)

vectorized_loss = -np.mean(np.log(correct_probabilities))

print("Vectorized loss:", vectorized_loss)

# Create one-hot encoded targets
Y = np.zeros_like(P)

# Assign a 1 to each correct digit
Y[np.arange(len(y)), y] = 1

print(Y)

# Calculate prediction errors
error = P - Y

print(error)

# Verify that each row sums to zero
print(np.sum(error, axis=1))

# Calculate gradients
weight_gradient = X.T @ error / len(y)
bias_gradient = np.mean(error, axis=0)

print(weight_gradient.shape)
print(bias_gradient.shape)

# Learning rate
learning_rate = 0.1

# Update parameters
W = W - learning_rate * weight_gradient
b = b - learning_rate * bias_gradient