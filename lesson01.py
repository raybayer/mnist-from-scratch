
import numpy as np

x = np.array([0.2, 0.8, 0.5, 0.1])
w = np.array([3, 2, -1, 4])

print(np.dot(x, w))

permutation = np.array([2, 0, 3, 1])

x_scrambled = x[permutation]

print(x_scrambled)
print(np.dot(x_scrambled, w))

permutation = np.array([2, 0, 3, 1])

x_scrambled = x[permutation]

print(x_scrambled)
print(np.dot(x_scrambled, w))