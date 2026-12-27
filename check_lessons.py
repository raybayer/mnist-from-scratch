"""Reproduce the README results without editing the lessons."""
from contextlib import redirect_stdout
from io import StringIO
from runpy import run_path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


def run_lesson(filename):
    with redirect_stdout(StringIO()):
        return run_path(filename)


def main():
    pair = run_lesson("lesson04.py")
    assert_array_equal(pair["labels"], [5, 0])
    assert_allclose(pair["p"], [0.49499447, 0.48227321], atol=1e-7)
    assert_allclose(pair["p_new"], [0.72933711, 0.22872721], atol=1e-7)
    print("Lesson 4 passed. Both probabilities match the two-image example.")

    digits = run_lesson("lesson05.py")
    assert_allclose(digits["average_loss"], digits["vectorized_loss"])
    assert_allclose(digits["average_loss"], 2.3403576174)
    assert_allclose(digits["error"].sum(axis=1), 0, atol=1e-12)
    assert_array_equal(digits["weight_gradient"].shape, (784, 10))
    assert_array_equal(digits["bias_gradient"].shape, (10,))
    print("Lesson 5 passed. Both loss calculations agree and gradient shapes match.")

    functions = run_lesson("lesson06.py")
    assert_allclose(functions["Z"], digits["Z"])
    assert_allclose(functions["P"], digits["P"])
    assert_allclose(functions["P"].sum(axis=1), 1)
    shifted = functions["Z"] + np.array([[1000.0], [-1000.0]])
    assert_allclose(functions["softmax"](shifted), digits["P"])
    print("Lesson 6 passed. The forward pass agrees, even with shifted scores.")


if __name__ == "__main__":
    main()
