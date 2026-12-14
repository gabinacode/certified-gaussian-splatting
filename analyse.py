"""Recompute coverage from accepted intervals and audit every charged cell."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
P = json.loads((DATA / "protocol.json").read_text())


def key(row):
    return tuple(row[k] for k in ("tag", "renderer", "center_m", "radius_m", "method"))


def audit(folder):
    def read(name):
        return [json.loads(line) for line in (folder / name).read_text().splitlines()]

    cells = defaultdict(list)
    for row in read("cells.jsonl"):
        cells[key(row)].append(row)
    cleanup = {}
    for row in read("overheads.jsonl"):
        index = (key(row), row["depth"], row["index"])
        assert index not in cleanup
        cleanup[index] = row["cleanup_seconds"]
    trials = {}
    for trial in read("trials.jsonl"):
        k = key(trial)
        assert k not in trials, f"Duplicate trial {k}"
        rows = cells.pop(k)
        assert len(rows) == trial["attempts"]
        charged = rows[0]["setup_seconds"]
        accepted = []
        for row in rows:
            d, i = row["depth"], row["index"]
            charged += (
                row["selection_seconds"]
                + row["projection_seconds"]
                + row["computation_seconds"]
            )
            assert abs(charged - row["cumulative_seconds"]) < 1e-7
            if row["accepted_at_max_budget"]:
                assert row["certified"] and not row["exception"]
                assert row["cumulative_seconds"] <= trial["budget_seconds"]
                assert (
                    max(abs(row[x]) for x in ("error_lower_m", "error_upper_m"))
                    <= P["tolerance_m"]
                )
                accepted.append([d, i, row["cumulative_seconds"]])
            charged += cleanup.pop((k, d, i))
        assert abs(charged - trial["charged"]) < 1e-7
        assert accepted == trial["leaves"]
        trials[k] = trial
    assert not cells and not cleanup
    print(
        f"Audited {len(trials)} trials and {sum(t['attempts'] for t in trials.values())} cells."
    )
    return trials


def fraction(trial, budget):
    # A depth-d cell is exactly 1/2**d of its parent test domain.
    spans = sorted(
        (Fraction(i, 2**d), Fraction(i + 1, 2**d))
        for d, i, t in trial["leaves"]
        if t <= budget
    )
    assert all(0 <= lo < hi <= 1 for lo, hi in spans)
    assert all(x[1] <= y[0] for x, y in zip(spans, spans[1:])), "Overlapping leaves"
    return sum((hi - lo for lo, hi in spans), Fraction(0))


def cross_check(trials):
    for renderer, filename in [
        ("analytic", "gatenet_scene.pt"),
        ("concrete", "gatenet.pt"),
    ]:
        env = json.loads((DATA / f"environment_{renderer}_fixed.json").read_text())
        for path, digest in [
            (DATA / "protocol.json", env["protocol_sha256"]),
            (ROOT / "experiment" / "weights" / filename, env["checkpoint_sha256"]),
        ]:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    expected = {
        (tag, r, c * 1000, radius * 1000, m, t): fraction(trial, t)
        for (tag, r, c, radius, m), trial in trials.items()
        for t in (
            P["decision_budgets_seconds"]
            if tag == "fixed"
            else [trial["budget_seconds"]]
        )
    }
    with (DATA / "all_trials.csv").open(newline="") as fp:
        for x in csv.DictReader(fp):
            k = (
                x["tag"],
                x["renderer"],
                float(x["center_mm"]),
                float(x["radius_mm"]),
                x["method"],
                float(x["budget_s"]),
            )
            assert expected.pop(k) == Fraction(x["certified_fraction_exact"]), k
    assert not expected
    assert len(trials) == 130


def summary(trials, budget):
    pairs = []
    for config in product(P["renderers"], P["centers_m"], P["radii_m"]):
        q, b = [
            fraction(trials[("fixed", *config, method)], budget)
            for method in P["methods"]
        ]
        pairs.append((*config, q, b))
    a, b = zip(*(row[-2:] for row in pairs))
    print(
        f"{budget}s   mean coverage {float(mean(a)):.2%} vs {float(mean(b)):.2%}"
        f"   complete {a.count(1)}/{len(a)} vs {b.count(1)}/{len(b)}"
        f"   higher/equal/lower {sum(x > y for x, y in zip(a, b))}/{sum(x == y for x, y in zip(a, b))}/{sum(x < y for x, y in zip(a, b))}"
    )
    return pairs


def chart(pairs):
    """Draw each paired test, keeping failed cases visible."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="550" viewBox="0 0 920 550">',
        "<title>Share of each camera interval verified at 30 seconds</title>",
        '<rect width="920" height="550" fill="#f7fafc" rx="12"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#16374c">',
    ]

    def label(x, y, s, size=15, weight=400, color="#16374c"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>'
        )

    label(26, 37, "How much of each camera path was verified?", 24, 700)
    label(
        26,
        65,
        "30 seconds per test   /   1 cm error tolerance   /   24 paired tests on one scene",
        15,
    )
    for col, name, color in [
        (0, "Quadratic", "#00766c"),
        (1, "LSR + CROWN", "#526987"),
    ]:
        x = 26 + col * 452
        label(x, 112, name, 19, 700, color)
        label(
            x + 250,
            112,
            f"{float(mean(r[3 + col] for r in pairs)):.1%} mean",
            18,
            700,
            color,
        )
        label(x, 145, "Centre (mm)", 13)
        for j, radius in enumerate(P["radii_m"]):
            label(x + 114 + 102 * j, 145, f"±{radius * 1000:g} mm", 14, 700)
        for i, (renderer, centre) in enumerate(product(P["renderers"], P["centers_m"])):
            y = 183 + 35 * i + 42 * (i // 4)
            label(x, y + 20, f"{centre * 1000:+.4f}", 14)
            if i % 4 == 0:
                label(x, y - 10, renderer.capitalize() + " renderer", 13, 700, color)
            for j in range(3):
                value = float(pairs[3 * i + j][3 + col])
                px = x + 104 + j * 102
                parts.append(
                    f'<rect x="{px}" y="{y}" width="80" height="27" rx="4" fill="{color}" fill-opacity="{0.06 + 0.94 * value:.4f}"/>'
                )
                label(
                    px + 12,
                    y + 19,
                    f"{value:.1%}",
                    14,
                    600,
                    "white" if value >= 0.68 else "#10293d",
                )
    label(
        26,
        530,
        "Columns show the radius of camera motion. An unverified interval may still meet the error tolerance.",
        14,
    )
    return "\n".join(parts + ["</g></svg>", ""])


def main():
    if not __debug__:
        raise SystemExit("Run without -O so validation is active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=DATA,
        help="Directory of complete trial, cell and overhead logs",
    )
    parser.add_argument(
        "--write-chart",
        action="store_true",
        help="Rebuild the figure for the archived data",
    )
    args = parser.parse_args()
    archived = args.runs.resolve() == DATA
    trials = audit(args.runs)
    if archived:
        cross_check(trials)
    for budget in P["decision_budgets_seconds"]:
        pairs = summary(trials, budget)
    if archived:
        image = ROOT / "docs" / "coverage.svg"
        if args.write_chart:
            image.write_text(chart(pairs))
        assert image.read_text() == chart(pairs), "Stale figure"
    print("All checks passed.")


if __name__ == "__main__":
    main()
