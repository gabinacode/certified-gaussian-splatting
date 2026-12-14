"""Shared quadratic Taylor models and associative front-to-back composition.

For every continuous t in [-1,1], X(t)=c0+c1*t+c2*t*t+e(t), |e|<=r.
No rendered images enter this construction. Interval coefficient arithmetic
encloses rounding; CROWN's input affine bounds retain its usual real-arithmetic
verification assumptions.
"""

import torch
from interval import I, up


class Q:
    def __init__(self, c, r, absolute):
        self.c, self.r, self.absolute = c, r, absolute

    def __getitem__(self, i):
        return Q(self.c[i], self.r[i], self.absolute[i])


def rounded(coefficients, error, absolute):
    midpoint = (coefficients.lo + coefficients.hi) / 2
    rounding = torch.maximum(
        (midpoint - coefficients.lo).abs(), (coefficients.hi - midpoint).abs()
    )
    return Q(midpoint, up(error + up(rounding.sum(-1))), absolute)


def add(x, y, absolute=None):
    return rounded(
        I(x.c) + I(y.c),
        up(x.r + y.r),
        up(x.absolute + y.absolute) if absolute is None else absolute,
    )


def mul(x, y, absolute=None):
    zero = torch.zeros_like(x.r)
    coefficients = []
    for k in range(5):
        v = I(zero)
        for i in range(3):
            j = k - i
            if 0 <= j < 3:
                v = v + I(x.c[..., i]) * I(y.c[..., j])
        coefficients.append(v)
    discarded = I(zero)
    for v in coefficients[3:]:
        discarded = discarded + v.abs()
    px = up(x.c.abs().sum(-1))
    py = up(y.c.abs().sum(-1))
    e1 = (I(x.r) * y.absolute + I(y.r) * px).hi
    e2 = (I(y.r) * x.absolute + I(x.r) * py).hi
    error = (I(torch.minimum(e1, e2)) + discarded).hi
    coeff = I(
        torch.stack([v.lo for v in coefficients[:3]], -1),
        torch.stack([v.hi for v in coefficients[:3]], -1),
    )
    return rounded(
        coeff, error, (I(x.absolute) * y.absolute).hi if absolute is None else absolute
    )


def concatenate(x, y):
    return Q(
        torch.cat([x.c, y.c], 1),
        torch.cat([x.r, y.r], 1),
        torch.cat([x.absolute, y.absolute], 1),
    )


def composite(pack, a, tail, anchored=True):
    lower = a["lbias"][..., None]
    upper = a["ubias"][..., None]
    la = a["lA"][..., None]
    ua = a["uA"][..., None]
    c0 = (lower + upper) / 2
    # Account for midpoint rounding explicitly.
    i0 = (I(lower) + I(upper)) * 0.5
    i1 = (I(la) + I(ua)) * 0.5
    coeff = I(
        torch.stack([i0.lo, i1.lo, torch.zeros_like(c0)], -1),
        torch.stack([i0.hi, i1.hi, torch.zeros_like(c0)], -1),
    )
    remainder = ((I(upper) - I(lower)) * 0.5 + (I(ua) - I(la)).abs() * 0.5).hi
    alpha = rounded(coeff, remainder, pack.opacities[..., None])
    colors = Q(
        torch.stack(
            [pack.colors, torch.zeros_like(pack.colors), torch.zeros_like(pack.colors)],
            -1,
        ),
        torch.zeros_like(pack.colors),
        pack.colors,
    )
    A = mul(alpha, colors)
    one = torch.ones_like(pack.colors)
    identity = Q(
        torch.stack([one, torch.zeros_like(one), torch.zeros_like(one)], -1),
        torch.zeros_like(one),
        one,
    )
    neg = Q(-alpha.c, alpha.r, alpha.absolute)
    physical_trans = up(1 - a["lower"]).clamp(0, 1)[..., None].expand_as(one)
    B = add(identity, neg, physical_trans)
    # Full white background, exactly alpha=1, is the final leaf.
    bg = Q(identity.c[:, :1], identity.r[:, :1], identity.absolute[:, :1])
    empty = Q(
        torch.zeros_like(bg.c), torch.zeros_like(bg.r), torch.zeros_like(bg.absolute)
    )
    A = concatenate(A, bg)
    B = concatenate(B, empty)
    if anchored:
        anchor = torch.cat([pack.colors, torch.ones_like(pack.colors[:, :1])], 1)
        # C_block(back)=anchor+D(t)+B(t)*(back-anchor). Initially D=0.
        # This prevents two occurrences of the SAME alpha error from being
        # counted independently as alpha*c and (1-alpha)*c.
        A = Q(
            torch.zeros_like(A.c), torch.zeros_like(A.r), torch.zeros_like(A.absolute)
        )
    levels = 0
    while A.c.shape[1] > 1:
        if A.c.shape[1] % 2:
            A = concatenate(A, empty)
            B = concatenate(B, bg)
            if anchored:
                anchor = torch.cat([anchor, anchor[:, :1]], 1)
        left = (slice(None), slice(0, None, 2))
        right = (slice(None), slice(1, None, 2))
        if anchored:
            delta = anchor[right] - anchor[left]
            di = I(anchor[right]) - I(anchor[left])
            z = torch.zeros_like(delta)
            constant = rounded(
                I(torch.stack([di.lo, z, z], -1), torch.stack([di.hi, z, z], -1)),
                z,
                di.abs().hi,
            )
            ident = Q(
                identity.c[:, :1].expand_as(B[right].c),
                torch.zeros_like(B[right].r),
                torch.ones_like(B[right].absolute),
            )
            deficit = add(
                ident,
                Q(-B[right].c, B[right].r, B[right].absolute),
                torch.ones_like(B[right].absolute),
            )
            inner = add(A[right], mul(deficit, constant))
            A = add(A[left], mul(B[left], inner), torch.ones_like(A[left].absolute))
            anchor = anchor[left]
        else:
            A = add(A[left], mul(B[left], A[right]), torch.ones_like(A[left].absolute))
        B = mul(B[left], B[right])
        levels += 1
    coeff = A.c[:, 0]
    error = up(A.r[:, 0] + tail[:, None])
    if anchored:
        ci = I(coeff[..., 0]) + anchor[:, 0]
        coeff[..., 0] = (ci.lo + ci.hi) / 2
        error = up(
            error
            + torch.maximum(
                (coeff[..., 0] - ci.lo).abs(), (coeff[..., 0] - ci.hi).abs()
            )
        )
    return dict(c=coeff, r=error, levels=levels)


def bounds(q):
    c = q["c"]
    r = q["r"]
    end1 = c[..., 0] - c[..., 1] + c[..., 2]
    end2 = c[..., 0] + c[..., 1] + c[..., 2]
    lo = torch.minimum(end1, end2)
    hi = torch.maximum(end1, end2)
    safe = torch.where(c[..., 2] != 0, c[..., 2], torch.ones_like(c[..., 2]))
    stationary = -c[..., 1] / (2 * safe)
    value = c[..., 0] + c[..., 1] * stationary + c[..., 2] * stationary.square()
    valid = (c[..., 2] != 0) & (stationary.abs() <= 1)
    lo = torch.where(valid, torch.minimum(lo, value), lo)
    hi = torch.where(valid, torch.maximum(hi, value), hi)
    guard = 1e-12 * (1 + c.abs().sum(-1))
    return lo - r - guard, hi + r + guard
