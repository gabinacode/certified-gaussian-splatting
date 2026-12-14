"""Check all 48 original composition examples with exact polynomial arithmetic."""

from types import SimpleNamespace
import torch
import sympy as sp
from ablations import compose


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable all assertions.")
    torch.set_default_dtype(torch.float64)
    t = sp.Symbol("t")
    checks = []
    for n in [3, 4, 5, 7]:
        intercept = torch.tensor([[0.2 + i * 0.05 for i in range(n)]])
        slope = torch.tensor([[(-1.0) ** i * 0.03 for i in range(n)]])
        colors = torch.tensor(
            [
                [
                    [0.15 + (i % 3) * 0.2, 0.3 + (i % 2) * 0.1, 0.65 - (i % 4) * 0.1]
                    for i in range(n)
                ]
            ]
        )
        pack = SimpleNamespace(colors=colors, opacities=torch.ones(1, n))
        a = dict(
            lA=slope,
            uA=slope,
            lbias=intercept,
            ubias=intercept,
            lower=intercept - slope.abs(),
            upper=intercept + slope.abs(),
        )
        for method in ["q1_plain", "q1_color", "q2_plain", "q2_color"]:
            q = compose(pack, a, torch.zeros(1), method)
            if method.startswith("q1"):
                assert (q["c"][..., 2] == 0).all()
            for channel in range(3):
                exact = sp.Rational(1)
                for i in reversed(range(n)):
                    alpha = (
                        sp.Rational(float(intercept[0, i]))
                        + sp.Rational(float(slope[0, i])) * t
                    )
                    exact = (
                        alpha * sp.Rational(float(colors[0, i, channel]))
                        + (1 - alpha) * exact
                    )
                polynomial = sum(
                    sp.Rational(float(q["c"][0, channel, k])) * t**k for k in range(3)
                )
                error = sp.Poly(exact - polynomial, t)
                radius = sp.Rational(float(q["r"][0, channel]))
                for sign in [-1, 1]:
                    slack = sp.Poly(radius + sign * error.as_expr(), t)
                    assert slack.eval(-1) > 0 and slack.eval(1) > 0
                    assert slack.count_roots(-1, 1) == 0
                checks.append(dict(n=n, channel=channel, method=method, sturm=True))
    # Exact color-coordinate identity, without a relaxation.
    b1, b2, d1, d2, a1, a2, x = sp.symbols("b1 b2 d1 d2 a1 a2 x")
    sequential = a1 + d1 + b1 * (a2 + d2 + b2 * (x - a2) - a1)
    merged = a1 + d1 + b1 * (d2 + (1 - b2) * (a2 - a1)) + b1 * b2 * (x - a1)
    assert sp.expand(sequential - merged) == 0
    assert len(checks) == 48
    print("All 48 kernel checks and the colour identity passed.")


if __name__ == "__main__":
    main()
