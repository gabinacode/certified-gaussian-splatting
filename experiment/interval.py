"""Outward binary64 elementary interval operations for conservative culling.

No transcendental library rounding assumptions enter exp_upper: it uses a
rational lower bound for log2(e) and exact powers of two.
"""

import torch


def down(x):
    return torch.nextafter(x, torch.full_like(x, -float("inf")))


def up(x):
    return torch.nextafter(x, torch.full_like(x, float("inf")))


class I:
    def __init__(self, lo, hi=None, like=None):
        if not isinstance(lo, torch.Tensor):
            lo = torch.as_tensor(
                lo,
                dtype=torch.float64,
                device=like.device if like is not None else "cpu",
            )
        self.lo = lo
        self.hi = lo if hi is None else hi

    def coerce(self, x):
        return x if isinstance(x, I) else I(x, like=self.lo)

    def __add__(self, x):
        x = self.coerce(x)
        return I(down(self.lo + x.lo), up(self.hi + x.hi))

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, x):
        return self + -self.coerce(x)

    def __rsub__(self, x):
        return self.coerce(x) + -self

    def __mul__(self, x):
        x = self.coerce(x)
        v = torch.stack(
            torch.broadcast_tensors(
                self.lo * x.lo, self.lo * x.hi, self.hi * x.lo, self.hi * x.hi
            )
        )
        return I(down(v.amin(0)), up(v.amax(0)))

    __rmul__ = __mul__

    def reciprocal(self):
        if bool(((self.lo <= 0) & (self.hi >= 0)).any()):
            raise ArithmeticError("Interval reciprocal crosses zero")
        return I(down(1 / self.hi), up(1 / self.lo))

    def __truediv__(self, x):
        return self * self.coerce(x).reciprocal()

    def square(self):
        low = torch.minimum(self.lo.abs(), self.hi.abs())
        low = torch.where((self.lo <= 0) & (self.hi >= 0), 0.0, low)
        high = torch.maximum(self.lo.abs(), self.hi.abs())
        return I(down(low * low).clamp(min=0), up(high * high))

    def abs(self):
        return I(
            torch.where(
                (self.lo <= 0) & (self.hi >= 0),
                0.0,
                torch.minimum(self.lo.abs(), self.hi.abs()),
            ),
            torch.maximum(self.lo.abs(), self.hi.abs()),
        )

    def minimum(self, x):
        x = self.coerce(x)
        return I(torch.minimum(self.lo, x.lo), torch.minimum(self.hi, x.hi))

    def maximum(self, x):
        x = self.coerce(x)
        return I(torch.maximum(self.lo, x.lo), torch.maximum(self.hi, x.hi))

    def __getitem__(self, index):
        return I(self.lo[index], self.hi[index])


def exp_upper_nonpositive(x):
    """Upper bound for exp(x) for a binary64 x<=0, using log2(e)>36/25."""
    if bool((x > 0).any()):
        raise ValueError("Expected nonpositive exponent")
    # down enclosures prevent overestimating -x*36/25 before flooring.
    exponent = down(down((-x) * 36) / 25).floor().clamp(0, 1022).to(torch.int32)
    return torch.ldexp(torch.ones_like(x), -exponent)


class FullSceneSelector:
    def __init__(self, renderer, pose, scale):
        self.renderer = renderer
        self.pose = pose
        self.scale = scale
        data = renderer.scene_dict_sorted
        means = I(data["means_hom_world"])
        self.xyz = []
        self.ms = []
        for row in range(3):
            value = I(torch.zeros_like(means.lo[:, 0]))
            for k in range(4):
                value = value + means[:, k] * pose[0, row, k]
            self.xyz.append(value)
            components = []
            for col in range(3):
                value = I(torch.zeros_like(means.lo[:, 0]))
                for k in range(3):
                    value = value + I(data["Ms_world"][:, k, col]) * pose[0, row, k]
                components.append(value)
            self.ms.append(components)
        self.opacities = data["opacities"].flatten()

    def geometry(self, center_m, radius_m):
        r = self.renderer
        depth = self.xyz[2] + r.min_distance
        displacement = (
            I(center_m, like=depth.lo)
            + I(
                -radius_m,
                torch.as_tensor(radius_m, dtype=torch.float64, device=depth.lo.device),
                like=depth.lo,
            )
        ) * self.scale
        u = self.xyz[0] - displacement
        # The interval above has the camera translation sign reversed by subtraction.
        v = self.xyz[1]
        fx, fy = r.camera_dict["fx"], r.camera_dict["fy"]
        rows = []
        for axis, coord, focal in [(0, u, fx), (1, v, fy)]:
            output = []
            for k in range(3):
                m = focal * (depth * self.ms[axis][k] - coord * self.ms[2][k])
                m = m * ((r.eps2d * depth) / (m.abs() + 1e-8)).minimum(1)
                output.append(m)
            rows.append(output)
        det = I(torch.zeros_like(depth.lo))
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            det = det + (rows[0][i] * rows[1][j] - rows[0][j] * rows[1][i]).square()
        trace = sum(
            (m.square() for row in rows for m in row), I(torch.zeros_like(depth.lo))
        )
        augmented = det + depth * 1e-15
        factor = (depth.square().square() * det) / (trace * augmented)
        cx = (fx * u + (r.camera_dict["width"] / 2) * self.xyz[2]) / depth
        cy = (fy * v + (r.camera_dict["height"] / 2) * self.xyz[2]) / depth
        return dict(
            cx=cx, cy=cy, factor=factor, depth=depth, rows=rows, det=augmented, u=u, v=v
        )

    def select(self, geometry, pixel, cutoff=2.0**-44):
        cx, cy, factor = geometry["cx"], geometry["cy"], geometry["factor"]
        y, x = pixel
        distance = (I(x, like=cx.lo) - cx).square() + (I(y, like=cy.lo) - cy).square()
        q = (distance * factor).lo.clamp(min=0)
        upper = up(self.opacities * exp_upper_nonpositive(-q / 2)).clamp(max=1)
        coarse = upper > cutoff
        indices = torch.nonzero(coarse).flatten()
        # Refine anisotropic footprints using the actual source quadratic
        # form, rather than only its trace/eigenvalue enclosure.
        depth = geometry["depth"][indices]
        u, v = geometry["u"][indices], geometry["v"][indices]
        fx, fy = self.renderer.camera_dict["fx"], self.renderer.camera_dict["fy"]
        z = self.xyz[2][indices]
        dx = (
            x * depth - (fx * u + (self.renderer.camera_dict["width"] / 2) * z)
        ) * depth
        dy = (
            y * depth - (fy * v + (self.renderer.camera_dict["height"] / 2) * z)
        ) * depth
        numerator = I(torch.zeros_like(depth.lo))
        for k in range(3):
            numerator = (
                numerator
                + (
                    dx * geometry["rows"][1][k][indices]
                    - dy * geometry["rows"][0][k][indices]
                ).square()
            )
        refined = (numerator / geometry["det"][indices]).lo.clamp(min=0)
        refined_upper = up(
            self.opacities[indices] * exp_upper_nonpositive(-refined / 2)
        ).clamp(max=1)
        upper[indices] = torch.minimum(upper[indices], refined_upper)
        keep = upper > cutoff
        # A conservative summation error allowance on binary64 nonnegative terms.
        omitted = upper[~keep]
        summed = omitted.sum()
        gamma = len(omitted) * (2.0**-53) / (1 - len(omitted) * (2.0**-53))
        error = float(up(summed / (1 - gamma)))
        return torch.nonzero(keep).flatten(), error, upper
