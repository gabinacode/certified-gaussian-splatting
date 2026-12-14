"""Coverage-preserving camera subdivisions, shared projection, honest timings."""

import time, os
import torch
from common import BoundedModule, BoundedTensor, PerturbationLpNorm, PerturbationLinear
from batched import VectorizedOfficialBlend
from compact import bounds
from prefix_fast import FastOfficialBlend


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clock():
    sync()
    return time.perf_counter()


def _native_lsr(colors, reference, a, tail):
    P, N = reference.shape
    dev = reference.device
    colors = torch.cat([colors, torch.ones(P, 1, 3, device=dev)], 1)
    zero = torch.zeros(P, 1, device=dev)
    one = torch.ones_like(zero)
    la = torch.cat([a["lA"], zero], 1)
    ua = torch.cat([a["uA"], zero], 1)
    lb = torch.cat([a["lbias"], one], 1)
    ub = torch.cat([a["ubias"], one], 1)
    ptb = PerturbationLinear(
        la.unsqueeze(-1),
        ua.unsqueeze(-1),
        lb,
        ub,
        -one,
        one,
        x_L=torch.cat([a["lower"], one], 1),
        x_U=torch.cat([a["upper"], one], 1),
    )
    ref = torch.cat([reference, one], 1).detach()
    blend = (
        FastOfficialBlend
        if os.environ.get("CROWN_BLEND", "fast") == "fast"
        else VectorizedOfficialBlend
    )
    module = BoundedModule(blend(colors), ref, device=str(dev))
    needed = {module.output_name[0]: [module.input_name[0]]}
    low, high, Amat = module.compute_bounds(
        x=(BoundedTensor(ref, ptb),),
        method="backward",
        return_A=True,
        needed_A_dict=needed,
    )
    entry = Amat[module.output_name[0]][module.input_name[0]]
    output = {}
    for prefix in ["l", "u"]:
        A = entry[prefix + "A"]
        positive = A.clamp(min=0)
        negative = A.clamp(max=0)
        aa, ab, ba, bb = (la, ua, lb, ub) if prefix == "l" else (ua, la, ub, lb)
        output[prefix + "s"] = (
            (positive * aa[:, None, :] + negative * ab[:, None, :]).sum(-1).detach()
        )
        output[prefix + "b"] = (
            (positive * ba[:, None, :] + negative * bb[:, None, :]).sum(-1)
            + entry[prefix + "bias"]
        ).detach()
    # The source renderer floors 1-alpha at 1e-6 in compositing. Account for
    # that difference against exact source-over for nonnegative RGB.
    near = (a["upper"] > 1 - 1e-6).sum(-1)
    floor_error = near * 1e-6 * (1 + N * 1e-6)
    output["lb"] -= tail[:, None] + floor_error[:, None] + 1e-10
    output["ub"] += tail[:, None] + 1e-10
    return output


def native_lsr(pack, a, tail):
    reference = (
        pack(torch.zeros(1, 1, device=pack.u0.device)).reshape(pack.u0.shape).detach()
    )
    results = []
    # Backward intermediate CROWN has quadratic memory in the Gaussian count.
    # Ray batching controls this without changing any relaxation or domain.
    batch = int(os.environ.get("CROWN_RAY_BATCH", "32"))
    for start in range(0, len(reference), batch):
        sl = slice(start, start + batch)
        aa = {k: v[sl] for k, v in a.items() if isinstance(v, torch.Tensor)}
        results.append(_native_lsr(pack.colors[sl], reference[sl], aa, tail[sl]))
    return {k: torch.cat([row[k] for row in results], 0) for k in results[0]}


def network_bound(bounded, representation, kind, resolution, center, radius):
    if kind == "quadratic":
        lo, hi = bounds(representation)
    else:
        lo = representation["lb"] - representation["ls"].abs()
        hi = representation["ub"] + representation["us"].abs()
    lo = lo.clamp(min=0, max=1)
    hi = hi.clamp(min=0, max=1)
    shape = lambda x: (
        x.reshape(resolution, resolution, 3).permute(2, 0, 1).unsqueeze(0).contiguous()
    )
    ref = shape((lo + hi) / 2)
    root = BoundedTensor(ref, PerturbationLpNorm(x_L=shape(lo), x_U=shape(hi)))
    needed = {bounded.output_name[0]: [bounded.input_name[0]]}
    low, high, Amat = bounded.compute_bounds(
        x=(root,), method="backward", return_A=True, needed_A_dict=needed
    )
    entry = Amat[bounded.output_name[0]][bounded.input_name[0]]
    final = []
    for prefix in ["l", "u"]:
        A = (
            entry[prefix + "A"]
            .reshape(3, resolution, resolution)
            .permute(1, 2, 0)
            .reshape(-1, 3)
        )
        bias = entry[prefix + "bias"].reshape(()) - center / 0.01
        if kind == "quadratic":
            c = (A[..., None] * representation["c"]).sum((0, 1))
            c[0] += bias
            c[1] -= radius / 0.01
            error = (A.abs() * representation["r"]).sum() + 1e-9 * (1 + A.abs().sum())
            lowq, highq = bounds(dict(c=c, r=error))
            final.append(float(lowq if prefix == "l" else highq))
        else:
            positive = A.clamp(min=0)
            negative = A.clamp(max=0)
            p, n = ("l", "u") if prefix == "l" else ("u", "l")
            slope = (
                positive * representation[p + "s"] + negative * representation[n + "s"]
            ).sum() - radius / 0.01
            intercept = (
                positive * representation[p + "b"] + negative * representation[n + "b"]
            ).sum() + bias
            guard = 1e-9 * (1 + A.abs().sum())
            final.append(
                float(
                    intercept - slope.abs() - guard
                    if prefix == "l"
                    else intercept + slope.abs() + guard
                )
            )
    return dict(
        error_lower_m=final[0] * 0.01,
        error_upper_m=final[1] * 0.01,
        certified=max(abs(x) for x in final) <= 1.0,
        pixel_mean_width=float((hi - lo).mean()),
    )
