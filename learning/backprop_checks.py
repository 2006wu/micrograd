"""Compare micrograd derivatives with central differences on two small expressions."""
import math

from micrograd.engine import Value


def derivative(function, point, step=1e-5):
    return (function(point + step) - function(point - step)) / (2 * step)


def main():
    # Reusing the same input in multiple branches must accumulate gradients.
    x = Value(2.0)
    output = x * x + x + x
    output.backward()
    expected = derivative(lambda value: value * value + 2 * value, x.data)
    assert math.isclose(x.grad, expected, rel_tol=1e-8)

    # The two inputs of a composed expression receive different derivatives.
    a, b = Value(1.5), Value(-0.5)
    loss = (a * b + a) ** 2
    loss.backward()
    expected_a = derivative(lambda value: (value * b.data + value) ** 2, a.data)
    expected_b = derivative(lambda value: (a.data * value + a.data) ** 2, b.data)
    assert math.isclose(a.grad, expected_a, rel_tol=1e-8)
    assert math.isclose(b.grad, expected_b, rel_tol=1e-8)
    print(f"Shared input: {x.grad:g}; composed expression: da={a.grad:g}, db={b.grad:g}")


if __name__ == "__main__":
    main()
