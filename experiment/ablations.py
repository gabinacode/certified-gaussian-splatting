"""Controlled degree/color ablations of the EXISTING composition kernel.

Degree one moves c2 into the interval remainder after EVERY multiplication.
It retains the three-slot storage/kernel to avoid conflating representation
precision with a different implementation. It is not an optimized affine tool.
"""

from contextlib import contextmanager
import compact
from interval import I


@contextmanager
def degree_limit(degree):
    original = compact.mul
    if degree == 1:

        def linear_product(*args, **kwargs):
            q = original(*args, **kwargs)
            q.r = (I(q.r) + I(q.c[..., 2]).abs()).hi
            q.c[..., 2] = 0.0
            return q

        compact.mul = linear_product
    try:
        yield
    finally:
        compact.mul = original


def compose(pack, a, tail, method):
    with degree_limit(1 if method.startswith("q1") else 2):
        return compact.composite(pack, a, tail, anchored=method.endswith("color"))
