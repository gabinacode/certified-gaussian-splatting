"""Frozen equal-budget evaluation; existing artifacts are read-only inputs."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CROWN_RAY_BATCH", "32")
os.environ["CROWN_BLEND"] = "fast"
import sys, json, time, gc, hashlib, platform, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
import torch
from common import load_scene, BoundedModule
from interval import FullSceneSelector
from batched import pack_scene, affine_projection, physical_bounds
from benchmark import native_lsr, network_bound, clock
from gatenet_model import model
from ablations import compose

OUT = HERE.parent / "runs"
P = json.loads((HERE.parent / "data" / "protocol.json").read_text())


def append(name, value):
    with (OUT / name).open("a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")


def evaluate(
    r,
    pose,
    selector,
    scale,
    bounded,
    renderer,
    center,
    radius,
    methods,
    budget,
    setup,
    tag,
):
    """Union BFS shares computation, but never gives free common work.

    Acceptance is based on each method's cumulative standalone charge, not
    the execution time of its competitor. Atomic attempts may overrun: retain
    and bill them, but never accept their late result at the budget cutoff.
    """
    states = {
        m: dict(
            charged=setup, leaves=[], attempts=0, failed=0, overrun=0.0, exceptions=[]
        )
        for m in methods
    }
    pending = {(0, 0): set(methods)}
    start_actual = clock()
    for depth in range(P["max_depth"] + 1):
        for k in range(2**depth):
            active = [
                m
                for m in methods
                if m in pending.get((depth, k), set()) and states[m]["charged"] < budget
            ]
            if not active:
                continue
            midpoint = center - radius + (2 * k + 1) * radius / 2**depth
            subradius = radius / 2**depth
            t0 = clock()
            pack = a = tail = None
            common_error = None
            try:
                pack, tail = pack_scene(
                    r, pose, selector, scale, 16, midpoint, subradius
                )
                selection = clock() - t0
                t1 = clock()
                a = physical_bounds(pack, affine_projection(pack))
                projection = clock() - t1
            except Exception as exc:
                common_error = repr(exc)
                selection = clock() - t0
                projection = 0.0
            common = selection + projection
            # Counterbalance within a cell using a deterministic parity rule.
            order = (
                active
                if (k + depth + P["centers_m"].index(center)) % 2 == 0
                else active[::-1]
            )
            for method in order:
                s = states[method]
                before = s["charged"]
                result = dict(certified=False)
                exception = common_error
                rep = None
                t1 = clock()
                if exception is None and before + common < budget:
                    try:
                        rep = (
                            native_lsr(pack, a, tail)
                            if method == "native_lsr"
                            else compose(pack, a, tail, method)
                        )
                        result = network_bound(
                            bounded,
                            rep,
                            "native_lsr" if method == "native_lsr" else "quadratic",
                            16,
                            midpoint,
                            subradius,
                        )
                        if not all(
                            torch.isfinite(v).all()
                            for v in rep.values()
                            if isinstance(v, torch.Tensor)
                        ):
                            raise ArithmeticError("nonfinite representation")
                        if not all(
                            abs(result[x]) < float("inf")
                            for x in ["error_lower_m", "error_upper_m"]
                        ):
                            raise ArithmeticError("nonfinite network result")
                    except Exception as exc:
                        exception = repr(exc)
                        result = dict(certified=False)
                computation = clock() - t1
                del rep
                s["charged"] += common + computation
                s["attempts"] += 1
                s["failed"] += int(not result["certified"])
                accepted = (
                    result["certified"] and exception is None and s["charged"] <= budget
                )
                if accepted:
                    s["leaves"].append([depth, k, s["charged"]])
                elif (
                    s["charged"] < budget
                    and exception is None
                    and depth < P["max_depth"]
                ):
                    for child in [2 * k, 2 * k + 1]:
                        pending.setdefault((depth + 1, child), set()).add(method)
                if exception:
                    s["exceptions"].append(exception)
                s["overrun"] = max(0.0, s["charged"] - budget)
                row = dict(
                    tag=tag,
                    renderer=renderer,
                    center_m=center,
                    radius_m=radius,
                    method=method,
                    depth=depth,
                    index=k,
                    midpoint_m=midpoint,
                    subradius_m=subradius,
                    setup_seconds=setup,
                    selection_seconds=selection,
                    projection_seconds=projection,
                    computation_seconds=computation,
                    cumulative_seconds=s["charged"],
                    accepted_at_max_budget=accepted,
                    exception=exception,
                    **result,
                )
                append("cells.jsonl", row)
            del pack, a, tail
            # All cleanup overhead is charged equally to active methods.
            t1 = clock()
            gc.collect()
            torch.cuda.empty_cache()
            cleanup = clock() - t1
            for method in active:
                states[method]["charged"] += cleanup
                states[method]["overrun"] = max(0.0, states[method]["charged"] - budget)
                append(
                    "overheads.jsonl",
                    dict(
                        tag=tag,
                        renderer=renderer,
                        center_m=center,
                        radius_m=radius,
                        method=method,
                        depth=depth,
                        index=k,
                        cleanup_seconds=cleanup,
                    ),
                )
    actual = clock() - start_actual
    for method, state in states.items():
        append(
            "trials.jsonl",
            dict(
                tag=tag,
                renderer=renderer,
                center_m=center,
                radius_m=radius,
                method=method,
                budget_seconds=budget,
                **state,
            ),
        )
    append(
        "cost_ledger.jsonl",
        dict(
            category="trial_actual_wall",
            tag=tag,
            renderer=renderer,
            center_m=center,
            radius_m=radius,
            seconds=actual,
            standalone_charges_seconds={m: s["charged"] for m, s in states.items()},
        ),
    )
    print(
        json.dumps(
            dict(
                tag=tag,
                renderer=renderer,
                center=center,
                radius=radius,
                actual_seconds=actual,
                states={
                    m: {k: v for k, v in s.items() if k != "leaves"}
                    for m, s in states.items()
                },
            )
        ),
        flush=True,
    )
    return states


def complete(leaves, cutoff, max_depth=None):
    # Integer endpoints on a common dyadic lattice; no tolerance closes gaps.
    depth = P["max_depth"] if max_depth is None else max_depth
    intervals = sorted(
        (k * 2 ** (depth - d), (k + 1) * 2 ** (depth - d))
        for d, k, t in leaves
        if t <= cutoff
    )
    end = 0
    for lo, hi in intervals:
        if lo != end:
            return False
        end = hi
    return end == 2**depth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--renderer", choices=P["renderers"], required=True)
    parser.add_argument("--centers", type=int, nargs="*", default=list(range(4)))
    parser.add_argument("--stage", choices=["fixed", "radius"], default="fixed")
    args = parser.parse_args()
    if (OUT / "trials.jsonl").exists():
        for line in (OUT / "trials.jsonl").read_text().splitlines():
            old = json.loads(line)
            if (
                old["renderer"] == args.renderer
                and old["tag"].startswith(args.stage)
                and old["center_m"] in [P["centers_m"][i] for i in args.centers]
            ):
                parser.error(
                    "Overlapping trials already exist. Move runs/ aside before repeating a run."
                )
    torch.set_num_threads(P["threads"])
    torch.manual_seed(P["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required: CPU timings must not be pooled with GPU")
    t0 = clock()
    r, pose, scale, total = load_scene(16)
    if args.renderer == "concrete":
        r.min_distance = 0.0
    selector = FullSceneSelector(r, pose, scale)
    checkpoint = HERE / (
        "weights/gatenet.pt"
        if args.renderer == "concrete"
        else "weights/gatenet_scene.pt"
    )
    net = model().to(pose.device)
    net.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location=pose.device)
    )
    net.eval()
    bounded = BoundedModule(
        net, torch.zeros(1, 3, 16, 16, device=pose.device), device=str(pose.device)
    )
    setup = clock() - t0
    append(
        "cost_ledger.jsonl",
        dict(
            category="setup_actual_wall",
            renderer=args.renderer,
            stage=args.stage,
            seconds=setup,
        ),
    )
    environment = dict(
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        platform=platform.platform(),
        total_gaussians=total,
        threads=torch.get_num_threads(),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(
            (HERE / "protocol.json").read_bytes()
        ).hexdigest(),
    )
    (OUT / f"environment_{args.renderer}_{args.stage}.json").write_text(
        json.dumps(environment, indent=2) + "\n"
    )
    with torch.no_grad():
        for ci in args.centers:
            center = P["centers_m"][ci]
            if args.stage == "fixed":
                for radius in P["radii_m"]:
                    methods = P["methods"] + (
                        P["ablation_methods"]
                        if radius == P["ablations_at_radius_m"]
                        else []
                    )
                    evaluate(
                        r,
                        pose,
                        selector,
                        scale,
                        bounded,
                        args.renderer,
                        center,
                        radius,
                        methods,
                        max(P["decision_budgets_seconds"]),
                        setup,
                        "fixed",
                    )
            else:
                rows = [
                    json.loads(x)
                    for x in (OUT / "trials.jsonl").read_text().splitlines()
                ]
                for method in P["methods"]:
                    fixed = [
                        x
                        for x in rows
                        if x["tag"] == "fixed"
                        and x["renderer"] == args.renderer
                        and x["center_m"] == center
                        and x["method"] == method
                    ]
                    low = max(
                        [x["radius_m"] for x in fixed if complete(x["leaves"], 30)]
                        + [0.0]
                    )
                    high = max(P["radii_m"])
                    spent = 0.0
                    for iteration in range(P["radius_search_iterations"]):
                        if low == high:
                            break
                        radius = (low + high) / 2
                        state = evaluate(
                            r,
                            pose,
                            selector,
                            scale,
                            bounded,
                            args.renderer,
                            center,
                            radius,
                            [method],
                            min(
                                P["radius_search_trial_budget_seconds"],
                                P["radius_search_total_budget_seconds"] - spent,
                            ),
                            setup if iteration == 0 else 0.0,
                            f"radius_{iteration}",
                        )[method]
                        spent += state["charged"]
                        if complete(
                            state["leaves"], min(15, 45 - (spent - state["charged"]))
                        ):
                            low = radius
                        else:
                            high = radius
                        if spent >= P["radius_search_total_budget_seconds"]:
                            break
                    append(
                        "radius_search.jsonl",
                        dict(
                            renderer=args.renderer,
                            center_m=center,
                            method=method,
                            best_radius_m=low,
                            heuristic_high_m=high,
                            charged_seconds=spent,
                            mathematical_upper_bound=False,
                        ),
                    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
