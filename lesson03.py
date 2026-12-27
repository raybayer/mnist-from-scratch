import numpy as np
import matplotlib.pyplot as plt

w = 5.0
learning_rate = 0.75
loss_history = []
weight_history = []

for i in range(10):

    loss = (w - 3) ** 2
    loss_history.append(loss)
    weight_history.append(w)
    gradient = 2 * w - 6

    print(i, w, loss, gradient)

    w = w - learning_rate * gradient

print("Final weight:", w)

plt.plot(loss_history, label="Loss")
plt.plot(weight_history, label="Weight")
plt.legend()
plt.xlabel("Iteration")
plt.ylabel("Value")
plt.title("Gradient Descent")
plt.show()