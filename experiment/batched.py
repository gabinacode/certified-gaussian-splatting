"""Ray batching of the official projection equations; source equivalence checked.

The camera moves along its right axis. Camera-space z and visibility order
are constant, while projected centers and covariances vary continuously.
"""

import time
import types
import copy
import torch
from common import BoundedModule, BoundedTensor, PerturbationLpNorm


class PackedProjection(torch.nn.Module):
    def __init__(
        self, renderer, pose, ids, pixels, scale, center_m=0.0, radius_m=0.001
    ):
        super().__init__()
        rows = len(ids)
        count = max(map(len, ids))
        index = torch.zeros(rows, count, device=pose.device, dtype=torch.long)
        present = torch.zeros(rows, count, device=pose.device, dtype=torch.bool)
        for p, selection in enumerate(ids):
            index[p, : len(selection)] = selection
            present[p, : len(selection)] = True
        data = renderer.scene_dict_sorted
        mean = data["means_hom_world"][index]
        xyz = mean @ pose[0, :3, :].T
        ms = pose[0, :3, :3] @ data["Ms_world"][index]
        self.register_buffer("u0", xyz[:, :, 0])
        self.register_buffer("v", xyz[:, :, 1])
        self.register_buffer("z", xyz[:, :, 2])
        self.register_buffer("ms", ms)
        self.register_buffer(
            "opacities", data["opacities"][index].squeeze(-1) * present
        )
        self.register_buffer("colors", data["colors"][index])
        self.register_buffer(
            "px",
            torch.tensor([x for y, x in pixels], device=pose.device).reshape(-1, 1),
        )
        self.register_buffer(
            "py",
            torch.tensor([y for y, x in pixels], device=pose.device).reshape(-1, 1),
        )
        self.fx, self.fy = renderer.camera_dict["fx"], renderer.camera_dict["fy"]
        self.width, self.height = (
            renderer.camera_dict["width"],
            renderer.camera_dict["height"],
        )
        self.eps2d = renderer.eps2d
        self.min_distance = renderer.min_distance
        self.scale = scale
        self.center_m = center_m
        self.radius_m = radius_m
        self.ids = ids
        self.present = present

    def forward(self, t):
        t = t.reshape(-1, 1, 1)
        return self._project(t)

    def _project(
        self, t, u0=None, v=None, z=None, ms=None, opacities=None, px=None, py=None
    ):
        if u0 is None:
            u0, v, z, ms, opacities, px, py = (
                self.u0,
                self.v,
                self.z,
                self.ms,
                self.opacities,
                self.px,
                self.py,
            )
        u = u0 - (self.center_m + self.radius_m * t) * self.scale
        depth = z + self.min_distance
        m0 = self.fx * (
            depth.unsqueeze(-1) * ms[:, :, 0, :] - u.unsqueeze(-1) * ms[:, :, 2, :]
        )
        m1 = self.fy * (
            depth.unsqueeze(-1) * ms[:, :, 1, :] - v.unsqueeze(-1) * ms[:, :, 2, :]
        )
        cap = self.eps2d * depth.unsqueeze(-1)
        # Same ReLU/abs, min and size regulation as the source.
        m0 = m0 * torch.minimum(
            torch.ones_like(m0), cap / (torch.relu(m0) + torch.relu(-m0) + 1e-8)
        )
        m1 = m1 * torch.minimum(
            torch.ones_like(m1), cap / (torch.relu(m1) + torch.relu(-m1) + 1e-8)
        )
        determinant = (m0[..., 0] * m1[..., 1] - m0[..., 1] * m1[..., 0]) ** 2
        determinant = (
            determinant + (m0[..., 0] * m1[..., 2] - m0[..., 2] * m1[..., 0]) ** 2
        )
        determinant = (
            determinant
            + (m0[..., 1] * m1[..., 2] - m0[..., 2] * m1[..., 1]) ** 2
            + depth * 1e-15
        )
        dx = (px * depth - (self.fx * u + self.width / 2 * z)) * depth
        dy = (py * depth - (self.fy * v + self.height / 2 * z)) * depth
        q = (
            (dx * m1[..., 0] - dy * m0[..., 0]) ** 2
            + (dx * m1[..., 1] - dy * m0[..., 1]) ** 2
            + (dx * m1[..., 2] - dy * m0[..., 2]) ** 2
        ) / determinant
        alpha = opacities * torch.exp(-q / 2)
        return (-torch.relu(-alpha + 1) + 1).flatten(1)

    def render(self, t):
        alpha = self(t).reshape(-1, *self.u0.shape)
        shifted = torch.cat([torch.zeros_like(alpha[..., :1]), alpha[..., :-1]], dim=-1)
        trans = torch.cumprod(1 - shifted, dim=-1)
        return (trans.unsqueeze(-1) * alpha.unsqueeze(-1) * self.colors).sum(-2) + (
            1 - alpha
        ).prod(-1).unsqueeze(-1)


def pack_scene(
    renderer,
    pose,
    selector,
    scale,
    resolution,
    center_m,
    radius_m,
    cutoff=2.0**-36,
    pixels=None,
):
    if pixels is None:
        pixels = [(y, x) for y in range(resolution) for x in range(resolution)]
    geometry = selector.geometry(center_m, radius_m)
    ids = []
    tail = []
    for pixel in pixels:
        selected, error, _ = selector.select(geometry, pixel, cutoff)
        ids.append(selected)
        tail.append(error)
    pack = PackedProjection(renderer, pose, ids, pixels, scale, center_m, radius_m)
    return pack, torch.tensor(tail, device=pose.device, dtype=torch.float64)


def affine_projection(pack, method="forward", dense_identity=False):
    ref = torch.zeros(1, 1, dtype=torch.float64, device=pack.u0.device)
    start = time.perf_counter()
    bounded = BoundedModule(pack, ref, device=str(pack.u0.device))
    build = time.perf_counter() - start
    inp = BoundedTensor(
        ref, PerturbationLpNorm(x_L=-torch.ones_like(ref), x_U=torch.ones_like(ref))
    )
    needed = {bounded.output_name[0]: [bounded.input_name[0]]}
    extra = {} if method == "forward" else dict(needed_A_dict=needed)
    start = time.perf_counter()
    bounded.compute_bounds(x=(inp,), method="IBP")
    positive_domains = {}
    for node in bounded.nodes():
        if type(node).__name__ == "BoundReciprocal":
            parent = node.inputs[0]
            if parent.perturbed:
                interval = bounded.IBP_general(node=parent)
                positive_domains[parent.name] = (
                    interval.lower.detach(),
                    interval.upper.detach(),
                )
                old_relax = node.bound_relax
                lo, hi = positive_domains[parent.name]

                def relax(
                    self, x, init=False, dim_opt=None, _old=old_relax, _lo=lo, _hi=hi
                ):
                    # Intersect two independently valid enclosures only for
                    # constructing the reciprocal relaxation. Preserve all
                    # affine coefficients; interm_bounds would discard them.
                    x.lower = torch.maximum(x.lower, _lo)
                    x.upper = torch.minimum(x.upper, _hi)
                    return _old(x, init=init, dim_opt=dim_opt)

                node.bound_relax = types.MethodType(relax, node)
    # auto_LiRPA 0.8 allocates a dense output identity even for forward mode.
    # A dummy scalar specification avoids its quadratic allocation. The
    # final node retains the full forward LinearBound before specification
    # multiplication; with one centered scalar input its coefficients are
    # directly the requested input affine bounds. See validate.py.
    if method == "forward" and not dense_identity:
        dummy = torch.zeros(1, 1, pack.u0.numel(), device=ref.device)
        bounded.compute_bounds(x=(inp,), C=dummy, method=method, return_A=True, **extra)
        linear = bounded.final_node().linear
        result = dict(
            lA=linear.lw.detach(),
            uA=linear.uw.detach(),
            lbias=linear.lb.detach(),
            ubias=linear.ub.detach(),
        )
        lower = linear.lb - linear.lw.abs().sum(1)
        upper = linear.ub + linear.uw.abs().sum(1)
    else:
        lower, upper, A = bounded.compute_bounds(
            x=(inp,), method=method, return_A=True, **extra
        )
        entry = A[bounded.output_name[0]][bounded.input_name[0]]
        result = {
            k: v.detach() for k, v in entry.items() if isinstance(v, torch.Tensor)
        }
    for k in ["lA", "uA", "lbias", "ubias"]:
        result[k] = result[k].reshape(pack.u0.shape)
    result.update(
        lower=lower.detach().reshape(pack.u0.shape),
        upper=upper.detach().reshape(pack.u0.shape),
        build_seconds=build,
        bound_seconds=time.perf_counter() - start,
    )
    return result


def physical_bounds(pack, a):
    """Valid physical constraints, applied identically to every method."""
    peak = pack.opacities
    finite = torch.isfinite(a["lA"]) & torch.isfinite(a["lbias"])
    use_lower = (a["lbias"] < 0) | ~finite
    finite = torch.isfinite(a["uA"]) & torch.isfinite(a["ubias"])
    use_upper = (a["ubias"] > peak) | ~finite
    a = dict(a)
    a["lA"] = torch.where(use_lower, 0.0, a["lA"])
    a["lbias"] = torch.where(use_lower, 0.0, a["lbias"])
    a["uA"] = torch.where(use_upper, 0.0, a["uA"])
    a["ubias"] = torch.where(use_upper, peak, a["ubias"])
    a["lower"] = torch.maximum(a["lbias"] - a["lA"].abs(), torch.zeros_like(peak))
    a["upper"] = torch.minimum(a["ubias"] + a["uA"].abs(), peak)
    return a


class PerRayProjection(PackedProjection):
    def forward(self, t, u0, v, z, ms, opacities, px, py):
        return self._project(t, u0, v, z, ms, opacities, px, py)


def backward_projection(pack, gaussian_batch=64):
    """Published IBP-reference + backward CROWN, batched over independent rays.

    Each row bounds the same scalar camera variable. The final image shares
    that variable after composition; rows are never treated as independent
    perturbations when bounding the perception network.
    """
    P, N = pack.u0.shape
    outputs = []
    start = time.perf_counter()
    for index in range(0, N, gaussian_batch):
        sub = copy.copy(pack)
        sub.__class__ = PerRayProjection
        sub._buffers = dict(pack._buffers)
        for name in ["u0", "v", "z", "ms", "opacities", "colors"]:
            sub._buffers[name] = pack._buffers[name][:, index : index + gaussian_batch]
        reference = torch.zeros(P, 1, device=pack.u0.device)
        inp = BoundedTensor(
            reference,
            PerturbationLpNorm(
                x_L=-torch.ones_like(reference), x_U=torch.ones_like(reference)
            ),
        )
        constants = tuple(
            sub._buffers[name]
            for name in ["u0", "v", "z", "ms", "opacities", "px", "py"]
        )
        bounded = BoundedModule(
            sub, (reference, *constants), device=str(reference.device)
        )
        bounded.compute_bounds(x=(inp, *constants), method="IBP")
        interim = {
            node.name: (node.lower, node.upper)
            for node in bounded.nodes()
            if node.perturbed
            and isinstance(node.lower, torch.Tensor)
            and isinstance(node.upper, torch.Tensor)
        }
        needed = {bounded.output_name[0]: [bounded.input_name[0]]}
        lo, hi, A = bounded.compute_bounds(
            x=(inp, *constants),
            method="backward",
            reference_bounds=interim,
            return_A=True,
            needed_A_dict=needed,
        )
        item = A[bounded.output_name[0]][bounded.input_name[0]]
        outputs.append(
            {
                **{
                    k: item[k].reshape(P, -1).detach()
                    for k in ["lA", "uA", "lbias", "ubias"]
                },
                "lower": lo.detach(),
                "upper": hi.detach(),
            }
        )
    result = {k: torch.cat([x[k] for x in outputs], 1) for k in outputs[0]}
    result.update(build_seconds=0.0, bound_seconds=time.perf_counter() - start)
    return result


class VectorizedOfficialBlend(torch.nn.Module):
    """Algebraically identical vectorization of official SumCumProdModel.

    Native literal code remains a validation and timing control. Providing this
    faster equivalent avoids attributing Python prefix-loop overhead to theory.
    """

    def __init__(self, colors):
        super().__init__()
        self.register_buffer("colors", colors)
        n = colors.shape[1]
        self.register_buffer(
            "prefix_matrix",
            torch.triu(
                torch.ones(n, n, device=colors.device, dtype=colors.dtype), diagonal=1
            ),
        )

    def forward(self, alpha):
        logs = torch.log(torch.relu(1 - alpha - 1e-6) + 1e-6)
        prefix = logs @ self.prefix_matrix
        prefix = torch.exp(-torch.relu(-prefix))
        return (
            prefix.unsqueeze(-1)
            * torch.relu(alpha).unsqueeze(-1)
            * torch.relu(self.colors)
        ).sum(1)
