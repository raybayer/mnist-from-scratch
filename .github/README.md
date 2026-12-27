# MNIST from scratch with NumPy

**Work in progress** · Six lessons · Currently turning the ten-class model into reusable functions

How does a classifier learn from a mistake? I’m working through handwritten digit recognition one calculation at a time. NumPy handles the arrays. The lessons spell out the scores, probabilities, loss, gradients and parameter updates.

## What changes after one update?

[Lesson 4](../lesson04.py) gives one neuron two handwritten digits and asks the same question twice. **Is this a 5?** Both images start near a coin flip. A single update moves the two predictions in opposite directions.

| Actual digit | Probability of a 5 before | Probability of a 5 after |
|:---:|---:|---:|
| 5 | 49.5% | 72.9% |
| 0 | 48.2% | 22.9% |

The neuron uses the same 784 weights and one bias for both images. It takes a step using the average gradient across the pair, with a learning rate of 0.1 and random seed 42. These are the **two training images** used for that update. Accuracy on unseen digits is still unknown.

## Follow the math

| Lesson | Question |
|---|---|
| [01 · Dot products](../lesson01.py) | Why does rearranging input values change a score? |
| [02 · One image](../lesson02.py) | How does a sigmoid neuron change after seeing a single 5? |
| [03 · Gradient descent](../lesson03.py) | Why can a weight overshoot its target while the loss keeps falling? |
| [04 · Two images](../lesson04.py) | How can one set of weights learn from opposite targets? |
| [05 · Ten classes](../lesson05.py) | How do softmax, cross-entropy and gradients work for all ten digits? |
| [06 · Functions](../lesson06.py) | Can reusable functions reproduce the same scores and probabilities? |

Lesson 5 calculates the mean cross-entropy twice, first by hand for two images and then with array indexing. Both give **2.34036** before the first update. Lesson 6 currently reproduces the forward pass. Next up are a reusable loss function, mini-batch training and evaluation on held-out images.

## Run it locally

Run these commands from the repository root on macOS or Linux. Tested with Python 3.9.6. The [Keras MNIST archive](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) downloads separately and stays local.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz
echo "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1  data/mnist.npz" | shasum -a 256 -c -
python lesson04.py
python check_lessons.py
```

[The checks](../check_lessons.py) reproduce the table, compare the two loss calculations and verify that the softmax probabilities sum to one and stay the same when a constant is added to every score in a row.

In VS Code on macOS, open a lesson and press **Cmd+Shift+B** to run it. Lesson 3 opens a plot.

I’m learning with AI-assisted tutoring and code review. The numbered files preserve the exercises as I worked through them.
