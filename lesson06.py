"""Practice functions with the same two digits as lesson05.py."""
import numpy as np


def scores(X, W, b):
    return X @ W + b

def softmax(Z):
    max_scores = np.max(Z, axis=1, keepdims=True)
    Z_shifted = Z - max_scores
    exp_scores = np.exp(Z_shifted)
    sum_exp_scores = np.sum(exp_scores, axis=1, keepdims=True)
    return exp_scores / sum_exp_scores

with np.load("data/mnist.npz") as data:
    X = data["x_train"][:2].reshape(2, 784) / 255
    y = data["y_train"][:2]

rng = np.random.default_rng(42)
W = rng.normal(loc=0.0, scale=0.01, size=(784, 10))
b = np.zeros(10)

Z = scores(X, W, b)
print("Score shape:", Z.shape)

P = softmax(Z)
print("Row sums:", P.sum(axis=1))
print("Predictions:", P.argmax(axis=1))
