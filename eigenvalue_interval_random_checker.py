#!/usr/bin/env python3
"""
Sample DISTINCT unrooted binary tree shapes on n leaves, build the PLDM of each
shape, and verify that all eigenvalues different from -1/4 and 1/2 lie strictly
inside (-1/6, 1/2).

Features:
- does NOT enumerate all shapes;
- samples distinct unlabeled UBT shapes by canonical code;
- fixes the negative-power issue in PLDM construction;
- parallelizes the spectral verification phase with multiprocessing;
- writes default outputs to out/eigenvalue_interval_checker_summary.csv
  and out/eigenvalue_interval_checker_report.txt;
- writes results incrementally as each n is completed.

Usage:
    python distinct_shape_pldm_test.py help
    python distinct_shape_pldm_test.py run --max-n 30 --samples 200
    python distinct_shape_pldm_test.py run --max-n 30 --samples 200 --workers 8 --print-progress
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np


@dataclass
class RowResult:
    n: int
    requested_shapes: int
    collected_shapes: int
    attempts: int
    violations: int
    total_minus_quarter: int
    total_half: int
    min_non_special: float | None
    max_non_special: float | None
    completed_target: bool


# ---------------------------------------------------------------------
# Time / logging helpers
# ---------------------------------------------------------------------

def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_ts()}] {msg}", flush=True)


# ---------------------------------------------------------------------
# UBT generation and validation
# ---------------------------------------------------------------------

def random_ubt_shape(n: int, rng: random.Random) -> nx.Graph:
    """
    Generate a random unrooted binary tree with exactly n leaves
    by repeated edge subdivision.
    """
    if n < 3:
        raise ValueError("n must be at least 3")

    G = nx.Graph()

    # Unique 3-leaf UBT
    G.add_nodes_from([0, 1, 2, 3])
    G.add_edges_from([(3, 0), (3, 1), (3, 2)])

    next_id = 4

    # Exactly n-3 insertions
    for _ in range(n - 3):
        u, v = rng.choice(list(G.edges()))
        w = next_id
        leaf = next_id + 1
        next_id += 2

        G.remove_edge(u, v)
        G.add_node(w)
        G.add_node(leaf)
        G.add_edge(u, w)
        G.add_edge(v, w)
        G.add_edge(w, leaf)

    return G


def validate_ubt_shape(G: nx.Graph, n: int) -> None:
    if not nx.is_tree(G):
        raise ValueError("Generated graph is not a tree")

    leaves = [v for v in G.nodes() if G.degree[v] == 1]
    internal = [v for v in G.nodes() if G.degree[v] == 3]
    bad = [v for v in G.nodes() if G.degree[v] not in (1, 3)]

    if len(leaves) != n:
        raise ValueError(f"Expected {n} leaves, found {len(leaves)}")
    if len(internal) != n - 2:
        raise ValueError(f"Expected {n-2} internal nodes, found {len(internal)}")
    if G.number_of_nodes() != 2 * n - 2:
        raise ValueError(f"Expected {2*n-2} nodes, found {G.number_of_nodes()}")
    if G.number_of_edges() != 2 * n - 3:
        raise ValueError(f"Expected {2*n-3} edges, found {G.number_of_edges()}")
    if bad:
        raise ValueError(f"Found vertices with invalid degrees: {bad}")


# ---------------------------------------------------------------------
# Canonical code for shape deduplication
# ---------------------------------------------------------------------

def rooted_code(G: nx.Graph, node: int, parent: int | None) -> str:
    children = [nbr for nbr in G.neighbors(node) if nbr != parent]
    if not children:
        return "()"
    subcodes = [rooted_code(G, c, node) for c in children]
    subcodes.sort()
    return "(" + "".join(subcodes) + ")"


def canonical_unrooted_code(G: nx.Graph) -> str:
    centers = nx.center(G)
    if len(centers) == 1:
        return rooted_code(G, centers[0], None)

    c1, c2 = centers
    code1 = rooted_code(G, c1, c2)
    code2 = rooted_code(G, c2, c1)
    if code1 <= code2:
        return "(" + code1 + code2 + ")"
    return "(" + code2 + code1 + ")"


# ---------------------------------------------------------------------
# Canonical leaf ordering for reproducible PLDM construction
# ---------------------------------------------------------------------

def assign_canonical_leaf_order(G: nx.Graph) -> Tuple[nx.Graph, List[int]]:
    """
    Produce a deterministic leaf order for a shape.
    """
    H = nx.convert_node_labels_to_integers(G, ordering="sorted")
    centers = nx.center(H)

    def rooted_code_with_leaves(node: int, parent: int | None):
        children = [nbr for nbr in H.neighbors(node) if nbr != parent]
        if not children:
            return "()", [node]

        items = []
        leaves = []
        for c in children:
            code, leaf_list = rooted_code_with_leaves(c, node)
            items.append((code, leaf_list))

        items.sort(key=lambda x: x[0])
        code = "(" + "".join(code for code, _ in items) + ")"
        for _, leaf_list in items:
            leaves.extend(leaf_list)
        return code, leaves

    if len(centers) == 1:
        _, leaf_order = rooted_code_with_leaves(centers[0], None)
    else:
        c1, c2 = centers
        code1, leaves1 = rooted_code_with_leaves(c1, c2)
        code2, leaves2 = rooted_code_with_leaves(c2, c1)
        if code1 <= code2:
            leaf_order = leaves1 + leaves2
        else:
            leaf_order = leaves2 + leaves1

    leaf_order = [v for v in leaf_order if H.degree[v] == 1]
    return H, leaf_order


# ---------------------------------------------------------------------
# PLDM construction
# ---------------------------------------------------------------------

def leaf_distance_matrix(G: nx.Graph, leaf_order: List[int]) -> np.ndarray:
    n = len(leaf_order)
    tau = np.zeros((n, n), dtype=np.int64)
    all_lengths = dict(nx.all_pairs_shortest_path_length(G))

    for i in range(n):
        for j in range(i + 1, n):
            d = all_lengths[leaf_order[i]][leaf_order[j]]
            tau[i, j] = d
            tau[j, i] = d

    return tau


def pldm_from_tau(tau: np.ndarray) -> np.ndarray:
    n = tau.shape[0]
    K = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            x = math.ldexp(1.0, -int(tau[i, j]))   # 2^{-tau_ij}
            K[i, j] = x
            K[j, i] = x
    return K


# ---------------------------------------------------------------------
# Spectral verification
# ---------------------------------------------------------------------

def classify_eigs(
    eigs: np.ndarray,
    tol_equal: float = 1e-10,
    tol_strict: float = 1e-10,
) -> Tuple[bool, int, int, List[float]]:
    mq = -0.25
    half = 0.5
    lower = -1.0 / 6.0

    count_mq = 0
    count_half = 0
    bad: List[float] = []

    for lam in eigs:
        x = float(lam)
        if abs(x - mq) <= tol_equal:
            count_mq += 1
            continue
        if abs(x - half) <= tol_equal:
            count_half += 1
            continue
        if not (x > lower + tol_strict and x < half - tol_strict):
            bad.append(x)

    return len(bad) == 0, count_mq, count_half, bad


def analyze_shape_worker(args):
    """
    Worker for one sampled shape.
    Input: (n, edges, tol_equal, tol_strict)
    """
    n, edges, tol_equal, tol_strict = args

    G = nx.Graph()
    G.add_edges_from(edges)
    validate_ubt_shape(G, n)

    H, leaf_order = assign_canonical_leaf_order(G)
    tau = leaf_distance_matrix(H, leaf_order)
    K = pldm_from_tau(tau)
    eigs = np.linalg.eigvalsh(K)

    ok, c_mq, c_half, bad = classify_eigs(
        eigs=eigs,
        tol_equal=tol_equal,
        tol_strict=tol_strict,
    )

    min_non_special = None
    max_non_special = None
    for lam in eigs:
        x = float(lam)
        if abs(x + 0.25) <= tol_equal or abs(x - 0.5) <= tol_equal:
            continue
        if min_non_special is None or x < min_non_special:
            min_non_special = x
        if max_non_special is None or x > max_non_special:
            max_non_special = x

    return {
        "ok": ok,
        "count_mq": c_mq,
        "count_half": c_half,
        "min_non_special": min_non_special,
        "max_non_special": max_non_special,
        "bad": bad,
        "spectrum": eigs.tolist(),
        "tau": tau.tolist(),
        "edges": sorted(tuple(sorted(e)) for e in H.edges()),
    }


# ---------------------------------------------------------------------
# Distinct-shape sampling
# ---------------------------------------------------------------------

def sample_distinct_shapes(
    n: int,
    target: int,
    rng: random.Random,
    max_attempts_multiplier: int = 50,
    print_progress: bool = False,
) -> Tuple[List[nx.Graph], int]:
    """
    Randomly generate UBTs until collecting `target` distinct shapes,
    or until a guard on the number of attempts is reached.

    Returns:
        shapes, attempts
    """
    if target <= 0:
        return [], 0

    seen: Dict[str, nx.Graph] = {}
    attempts = 0
    max_attempts = max(target, max_attempts_multiplier * target)
    progress_every = max(1000, max_attempts // 20)

    while len(seen) < target and attempts < max_attempts:
        attempts += 1
        G = random_ubt_shape(n, rng)
        validate_ubt_shape(G, n)
        code = canonical_unrooted_code(G)

        if code not in seen:
            seen[code] = G
            if print_progress:
                log(f"n={n} new_shape {len(seen)}/{target} attempts={attempts}")
        elif print_progress and (attempts % progress_every == 0):
            log(f"n={n} sampling attempts={attempts} distinct={len(seen)}/{target}")

    shapes = list(seen.values())
    return shapes, attempts


def test_shapes_for_n(
    n: int,
    requested_samples: int,
    rng: random.Random,
    max_attempts_multiplier: int,
    print_progress: bool,
    stop_on_violation: bool,
    tol_equal: float,
    tol_strict: float,
    workers: int,
):
    shapes, attempts = sample_distinct_shapes(
        n=n,
        target=requested_samples,
        rng=rng,
        max_attempts_multiplier=max_attempts_multiplier,
        print_progress=print_progress,
    )

    violations = 0
    total_minus_quarter = 0
    total_half = 0
    min_non_special = None
    max_non_special = None
    first_counterexample = None

    tasks = [
        (
            n,
            sorted(tuple(sorted(e)) for e in G.edges()),
            tol_equal,
            tol_strict,
        )
        for G in shapes
    ]

    if workers <= 1 or len(tasks) <= 1:
        results = [analyze_shape_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(analyze_shape_worker, tasks, chunksize=1))

    for idx, res in enumerate(results, start=1):
        total_minus_quarter += res["count_mq"]
        total_half += res["count_half"]

        mn = res["min_non_special"]
        mx = res["max_non_special"]
        if mn is not None and (min_non_special is None or mn < min_non_special):
            min_non_special = mn
        if mx is not None and (max_non_special is None or mx > max_non_special):
            max_non_special = mx

        if not res["ok"]:
            violations += 1
            if first_counterexample is None:
                first_counterexample = {
                    "n": n,
                    "shape_number_in_sample": idx,
                    "violating_eigenvalues": res["bad"],
                    "spectrum": res["spectrum"],
                    "tau": res["tau"],
                    "edges": res["edges"],
                }
            if stop_on_violation:
                break

    row = RowResult(
        n=n,
        requested_shapes=requested_samples,
        collected_shapes=len(shapes),
        attempts=attempts,
        violations=violations,
        total_minus_quarter=total_minus_quarter,
        total_half=total_half,
        min_non_special=min_non_special,
        max_non_special=max_non_special,
        completed_target=(len(shapes) == requested_samples),
    )
    return row, first_counterexample


# ---------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------

def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def compact_row_line(row: RowResult) -> str:
    mn = "NA" if row.min_non_special is None else f"{row.min_non_special:.12f}"
    mx = "NA" if row.max_non_special is None else f"{row.max_non_special:.12f}"
    status = "done" if row.completed_target else "partial"
    return (
        f"[{now_ts()}] "
        f"n={row.n} status={status} "
        f"collected={row.collected_shapes}/{row.requested_shapes} "
        f"attempts={row.attempts} viol={row.violations} "
        f"mq={row.total_minus_quarter} half={row.total_half} "
        f"min={mn} max={mx}"
    )


def init_csv(path: str) -> None:
    ensure_parent_dir(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "n",
            "requested_shapes",
            "collected_shapes",
            "attempts",
            "completed_target",
            "violations",
            "total_minus_quarter",
            "total_half",
            "min_non_special",
            "max_non_special",
        ])


def append_csv_row(path: str, row: RowResult) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            now_ts(),
            row.n,
            row.requested_shapes,
            row.collected_shapes,
            row.attempts,
            row.completed_target,
            row.violations,
            row.total_minus_quarter,
            row.total_half,
            row.min_non_special,
            row.max_non_special,
        ])


def init_report(path: str, args) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"[{now_ts()}] started\n")
        f.write(
            f"[{now_ts()}] params "
            f"max_n={args.max_n} samples={args.samples} seed={args.seed} "
            f"tol_equal={args.tol_equal} tol_strict={args.tol_strict} "
            f"max_attempts_multiplier={args.max_attempts_multiplier} "
            f"workers={args.workers} stop_on_violation={args.stop_on_violation}\n"
        )


def append_report_line(path: str, line: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_counterexample(counterexample: dict, path: str) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"[{now_ts()}] counterexample found\n")
        f.write(f"n = {counterexample['n']}\n")
        f.write(f"shape number in sample = {counterexample['shape_number_in_sample']}\n\n")

        f.write("Violating eigenvalues:\n")
        for x in counterexample["violating_eigenvalues"]:
            f.write(f"  {x:.16f}\n")

        f.write("\nFull spectrum:\n")
        for x in counterexample["spectrum"]:
            f.write(f"  {x:.16f}\n")

        f.write("\nEdges:\n")
        for e in counterexample["edges"]:
            f.write(f"  {e}\n")

        f.write("\nTau matrix:\n")
        for row in counterexample["tau"]:
            f.write("  " + " ".join(map(str, row)) + "\n")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sample DISTINCT unrooted binary tree shapes without enumerating all shapes, "
            "build their PLDMs, and test whether all eigenvalues different from -1/4 and 1/2 "
            "lie strictly inside (-1/6, 1/2)."
        )
    )

    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="run the experiment")
    run_parser.add_argument("--max-n", type=int, required=True, help="largest n to test, starting from n=3")
    run_parser.add_argument("--samples", type=int, required=True, help="number of DISTINCT shapes to sample for each n")
    run_parser.add_argument("--seed", type=int, default=0, help="random seed")
    run_parser.add_argument("--tol-equal", type=float, default=1e-10, help="tolerance for recognizing -1/4 and 1/2")
    run_parser.add_argument("--tol-strict", type=float, default=1e-10, help="strict inequality margin for (-1/6, 1/2)")
    run_parser.add_argument("--print-progress", action="store_true", help="print progress messages")
    run_parser.add_argument("--stop-on-violation", action="store_true", help="stop as soon as a violation is found")
    run_parser.add_argument(
        "--max-attempts-multiplier",
        type=int,
        default=50,
        help="maximum attempts for distinct-shape collection, as a multiple of --samples",
    )
    run_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of worker processes for spectral verification (default: 1)",
    )

    run_parser.add_argument("--summary-csv", default="out/eigenvalue_interval_checker_summary.csv", help="summary CSV output path")
    run_parser.add_argument("--report-txt", default="out/eigenvalue_interval_checker_report.txt", help="main text report output path")
    run_parser.add_argument(
        "--counterexample-txt",
        default="out/counterexample.txt",
        help="counterexample output path if a violation is found",
    )

    subparsers.add_parser("help", help="show help message")

    return parser


def main() -> None:
    parser = build_parser()

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    args = parser.parse_args()

    if args.command == "help":
        parser.print_help()
        sys.exit(0)

    if args.command != "run":
        parser.print_help()
        sys.exit(1)

    if args.max_n < 3:
        raise ValueError("--max-n must be at least 3")
    if args.samples <= 0:
        raise ValueError("--samples must be positive")
    if args.max_attempts_multiplier <= 0:
        raise ValueError("--max-attempts-multiplier must be positive")
    if args.workers <= 0:
        raise ValueError("--workers must be positive")

    rng = random.Random(args.seed)

    init_csv(args.summary_csv)
    init_report(args.report_txt, args)

    rows: List[RowResult] = []
    counterexample = None

    for n in range(3, args.max_n + 1):
        if args.print_progress:
            log(f"start n={n}")

        row, cx = test_shapes_for_n(
            n=n,
            requested_samples=args.samples,
            rng=rng,
            max_attempts_multiplier=args.max_attempts_multiplier,
            print_progress=args.print_progress,
            stop_on_violation=args.stop_on_violation,
            tol_equal=args.tol_equal,
            tol_strict=args.tol_strict,
            workers=args.workers,
        )
        rows.append(row)

        line = compact_row_line(row)
        log(line.split("] ", 1)[1])
        append_csv_row(args.summary_csv, row)
        append_report_line(args.report_txt, line)

        if cx is not None and counterexample is None:
            counterexample = cx
            write_counterexample(counterexample, args.counterexample_txt)
            append_report_line(
                args.report_txt,
                f"[{now_ts()}] counterexample_written path={args.counterexample_txt}",
            )

        if args.stop_on_violation and cx is not None:
            append_report_line(args.report_txt, f"[{now_ts()}] stopped_early_on_violation")
            break

    incomplete = [r.n for r in rows if not r.completed_target]
    if incomplete:
        msg = f"[{now_ts()}] warning incomplete_n=" + ",".join(map(str, incomplete))
        log(msg.split("] ", 1)[1])
        append_report_line(args.report_txt, msg)

    if counterexample is None:
        msg = f"[{now_ts()}] completed no_violations_found"
        log(msg.split("] ", 1)[1])
        append_report_line(args.report_txt, msg)
    else:
        msg = (
            f"[{now_ts()}] completed violation_found "
            f"n={counterexample['n']} shape_in_sample={counterexample['shape_number_in_sample']}"
        )
        log(msg.split("] ", 1)[1])
        append_report_line(args.report_txt, msg)

    log(f"summary_csv={args.summary_csv}")
    log(f"report_txt={args.report_txt}")


if __name__ == "__main__":
    main()