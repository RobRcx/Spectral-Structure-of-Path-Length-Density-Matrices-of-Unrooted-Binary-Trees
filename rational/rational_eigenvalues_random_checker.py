#!/usr/bin/env python3
"""
Sample DISTINCT unlabeled UBT shapes and inspect rational eigenvalues of the PLDM.

Current rule implemented here
-----------------------------
For each sampled DISTINCT unlabeled UBT shape on n leaves:

1) Build the PLDM K:
       K_ii = 0,
       K_ij = 2^{-tau_ij}   for i != j,
   where tau_ij is the leaf-to-leaf distance.

2) Detect rational eigenvalues by using the lifted matrix
       B = 2^D K,
   where D = max(tau_ij).
   A rational eigenvalue of K corresponds to an integer eigenvalue of B.

3) Keep only rational eigenvalues of K strictly inside (-1/6, 1/2).

4) By the CURRENT rule, every such rational eigenvalue is counted as matching.
   Therefore the nonmatching outputs should stay empty unless you later change
   the rule again.

Notes
-----
- DISTINCTness is by unlabeled UBT shape via a canonical AHU-style code.
- Random generation is not uniform over shapes, but duplicates are removed.
- To avoid OverflowError at large n, the lifted matrix B is stored as FLOATING
  powers of two, not as int64.
- The integer-eigenvalue test on B is still numerical. This is practical, but
  for very large n you may want to re-check rare suspicious cases separately.

Default outputs
---------------
- out/distinct_shape_summary.csv
- out/distinct_shape_details.csv
- out/distinct_shape_nonmatching_rational_eigenvalues.csv
- out/distinct_shape_violations_pretty.txt

Help
----
python script_name.py --help
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from fractions import Fraction
from typing import Dict, List, Set, Tuple, Optional

import numpy as np


# ============================================================
# Constants
# ============================================================

LOWER = Fraction(-1, 6)
UPPER = Fraction(1, 2)


# ============================================================
# Basic graph utilities
# ============================================================

def add_edge(adj: Dict[int, Set[int]], u: int, v: int) -> None:
    adj.setdefault(u, set()).add(v)
    adj.setdefault(v, set()).add(u)


def remove_edge(adj: Dict[int, Set[int]], u: int, v: int) -> None:
    adj[u].remove(v)
    adj[v].remove(u)


# ============================================================
# Random UBT generator
# ============================================================

def random_unrooted_binary_tree(
    n_leaves: int,
    rng: random.Random,
) -> Tuple[Dict[int, Set[int]], List[int]]:
    """
    Generate a random labeled UBT on leaves 0,...,n_leaves-1 by repeated
    random edge subdivision.
    """
    if n_leaves < 3:
        raise ValueError("Need at least 3 leaves.")

    adj: Dict[int, Set[int]] = {}

    next_internal = n_leaves
    center = next_internal
    next_internal += 1

    leaves = list(range(n_leaves))
    for leaf in range(3):
        add_edge(adj, center, leaf)

    edges = [(center, 0), (center, 1), (center, 2)]

    for new_leaf in range(3, n_leaves):
        idx = rng.randrange(len(edges))
        u, v = edges[idx]

        w = next_internal
        next_internal += 1

        remove_edge(adj, u, v)
        add_edge(adj, u, w)
        add_edge(adj, w, v)
        add_edge(adj, w, new_leaf)

        edges[idx] = (u, w)
        edges.append((w, v))
        edges.append((w, new_leaf))

    return adj, leaves


# ============================================================
# Canonical code for unlabeled unrooted tree shape
# ============================================================

def tree_centers(adj: Dict[int, Set[int]]) -> List[int]:
    """
    Return the center(s) of a tree: one or two vertices.
    """
    n = len(adj)
    deg = {u: len(adj[u]) for u in adj}
    leaves = [u for u in adj if deg[u] <= 1]

    removed = len(leaves)
    if removed == n:
        return leaves

    while removed < n:
        new_leaves = []
        for u in leaves:
            for v in list(adj[u]):
                deg[v] -= 1
                if deg[v] == 1:
                    new_leaves.append(v)
        if removed + len(new_leaves) >= n:
            return new_leaves
        removed += len(new_leaves)
        leaves = new_leaves

    return leaves


def rooted_code(adj: Dict[int, Set[int]], u: int, parent: Optional[int]) -> str:
    """
    AHU-style rooted canonical code.
    Leaves contribute "()".
    Internal nodes contribute "(" + sorted(children codes) + ")".
    """
    child_codes = []
    for v in adj[u]:
        if v != parent:
            child_codes.append(rooted_code(adj, v, u))
    child_codes.sort()
    return "(" + "".join(child_codes) + ")"


def canonical_unrooted_shape_code(adj: Dict[int, Set[int]]) -> str:
    """
    Canonical code of an unlabeled unrooted tree.
    Uses center rooting. If there are two centers, combine both rooted codes.
    """
    centers = tree_centers(adj)

    if len(centers) == 1:
        return rooted_code(adj, centers[0], None)

    if len(centers) != 2:
        raise RuntimeError("A tree must have one or two centers.")

    c1, c2 = centers
    code1 = rooted_code(adj, c1, c2)
    code2 = rooted_code(adj, c2, c1)
    a, b = sorted([code1, code2])
    return "(" + a + b + ")"


# ============================================================
# Distances and matrices
# ============================================================

def bfs_distances(adj: Dict[int, Set[int]], start: int) -> Dict[int, int]:
    dist = {start: 0}
    q = [start]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        du = dist[u]
        for v in adj[u]:
            if v not in dist:
                dist[v] = du + 1
                q.append(v)
    return dist


def leaf_distance_matrix(adj: Dict[int, Set[int]], leaves: List[int]) -> np.ndarray:
    n = len(leaves)
    tau = np.zeros((n, n), dtype=np.int32)
    for i, leaf in enumerate(leaves):
        dist = bfs_distances(adj, leaf)
        for j in range(i + 1, n):
            tau[i, j] = dist[leaves[j]]
            tau[j, i] = tau[i, j]
    return tau


def pldm_from_tau_float(tau: np.ndarray) -> np.ndarray:
    """
    Build the PLDM K in float64.

    Off-diagonal entries are exact negative powers of 2, which are represented
    exactly in binary floating point.
    """
    n = tau.shape[0]
    K = np.zeros((n, n), dtype=np.float64)
    one = np.ones((n, n), dtype=np.float64)
    # np.ldexp(one, -tau) computes one * 2^{-tau} elementwise.
    K[:, :] = np.ldexp(one, -tau)
    np.fill_diagonal(K, 0.0)
    return K


def lifted_matrix_from_tau_float(tau: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Build B = 2^D K as a FLOATING matrix, not int64.

    This avoids OverflowError when D > 63.

    Since every entry is an exact power of 2, it is still represented exactly
    in binary floating point as long as the exponent stays in range, which is
    completely fine for the values of D encountered here.
    """
    D = int(tau.max())
    n = tau.shape[0]
    B = np.zeros((n, n), dtype=np.float64)
    one = np.ones((n, n), dtype=np.float64)
    B[:, :] = np.ldexp(one, D - tau)
    np.fill_diagonal(B, 0.0)
    return B, D


# ============================================================
# Formatting helpers
# ============================================================

def fraction_to_str(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    return f"{x.numerator}/{x.denominator}"


def format_matrix_from_strings(rows: List[List[str]]) -> str:
    if not rows:
        return "[]"
    cols = len(rows[0])
    widths = [0] * cols
    for row in rows:
        for j, s in enumerate(row):
            widths[j] = max(widths[j], len(s))

    out = []
    for row in rows:
        pieces = [row[j].rjust(widths[j]) for j in range(cols)]
        out.append("[ " + "  ".join(pieces) + " ]")
    return "\n".join(out)


def format_tau_matrix(tau: np.ndarray) -> str:
    rows = [[str(int(x)) for x in row] for row in tau.tolist()]
    return format_matrix_from_strings(rows)


def format_pldm_matrix(tau: np.ndarray) -> str:
    n = tau.shape[0]
    rows: List[List[str]] = []
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                row.append("0")
            else:
                row.append(fraction_to_str(Fraction(1, 1 << int(tau[i, j]))))
        rows.append(row)
    return format_matrix_from_strings(rows)


def format_numeric_spectrum(eigs: List[float], digits: int = 12) -> str:
    fmt = f"{{:.{digits}f}}"
    return "\n".join(fmt.format(x) for x in eigs)


def format_fraction_counter(counter: Counter) -> str:
    if not counter:
        return ""
    return "; ".join(
        f"{fraction_to_str(x)} (mult={mult})"
        for x, mult in sorted(counter.items())
    )


# ============================================================
# Dataclasses
# ============================================================

@dataclass
class ShapeRow:
    n: int
    shape_index: int
    shape_code: str
    D: int
    num_candidate_rational_eigs: int
    num_matching: int
    num_nonmatching: int
    matching_values: str
    nonmatching_values: str


@dataclass
class NonmatchingEigenvalueRow:
    n: int
    shape_index: int
    shape_code: str
    D: int
    lifted_integer_eigenvalue: int
    rational_eigenvalue: str
    multiplicity: int


@dataclass
class SummaryRow:
    n: int
    requested_distinct_shapes: int
    collected_distinct_shapes: int
    generation_attempts: int
    total_candidate_rational_eigs: int
    total_matching: int
    total_nonmatching: int
    avg_candidate_per_shape: float
    avg_matching_per_shape: float
    avg_nonmatching_per_shape: float
    shapes_with_nonmatching: int
    matching_values_seen: str
    nonmatching_values_seen: str


@dataclass
class PrettyViolationRow:
    n: int
    shape_index: int
    shape_code: str
    pretty_text: str


# ============================================================
# Per-shape analysis
# ============================================================

def analyze_shape(
    adj: Dict[int, Set[int]],
    leaves: List[int],
    n: int,
    shape_index: int,
    int_tol: float,
    ignore_zero: bool = True,
) -> Tuple[ShapeRow, List[NonmatchingEigenvalueRow], Optional[PrettyViolationRow]]:
    """
    Under the CURRENT rule:
      - detect rational eigenvalues of K via integer eigenvalues of B = 2^D K,
      - keep only those strictly inside (-1/6, 1/2),
      - optionally ignore 0,
      - count every such rational eigenvalue as matching.

    Therefore nonmatching is always empty under the current rule.
    """
    tau = leaf_distance_matrix(adj, leaves)
    K = pldm_from_tau_float(tau)
    B, D = lifted_matrix_from_tau_float(tau)
    shape_code = canonical_unrooted_shape_code(adj)

    # Use K for a nicely scaled numerical spectrum report.
    evals_K = np.linalg.eigvalsh(K).tolist()

    # Use B to detect rational eigenvalues of K as integer eigenvalues of B.
    evals_B = np.linalg.eigvalsh(B)

    candidate_rationals: List[Fraction] = []

    for lam_B in evals_B:
        m = int(round(float(lam_B)))

        # Only near-integer eigenvalues of B are treated as rational eigenvalues of K.
        if abs(float(lam_B) - m) > int_tol:
            continue

        rat = Fraction(m, 1 << D)

        if not (LOWER < rat < UPPER):
            continue

        if ignore_zero and rat == 0:
            continue

        candidate_rationals.append(rat)

    matching_counter = Counter(candidate_rationals)
    nonmatching_counter = Counter()  # empty under the current rule

    shape_row = ShapeRow(
        n=n,
        shape_index=shape_index,
        shape_code=shape_code,
        D=D,
        num_candidate_rational_eigs=sum(matching_counter.values()),
        num_matching=sum(matching_counter.values()),
        num_nonmatching=0,
        matching_values=format_fraction_counter(matching_counter),
        nonmatching_values="",
    )

    # Under the current rule there are no violations, so pretty_violation is None.
    pretty_violation = None

    return shape_row, [], pretty_violation


# ============================================================
# Distinct-shape sampling
# ============================================================

def sample_distinct_shapes_for_n(
    n: int,
    distinct_shapes: int,
    seed: int,
    int_tol: float,
    max_attempt_factor: int,
    progress_every: int,
    ignore_zero: bool,
) -> Tuple[List[ShapeRow], List[NonmatchingEigenvalueRow], List[PrettyViolationRow], int]:
    rng = random.Random(seed + 1000003 * n)

    seen_codes = set()
    rows: List[ShapeRow] = []
    bad_rows: List[NonmatchingEigenvalueRow] = []
    pretty_violations: List[PrettyViolationRow] = []
    attempts = 0
    max_attempts = max_attempt_factor * distinct_shapes

    while len(rows) < distinct_shapes and attempts < max_attempts:
        attempts += 1
        adj, leaves = random_unrooted_binary_tree(n, rng)
        code = canonical_unrooted_shape_code(adj)
        if code in seen_codes:
            continue

        seen_codes.add(code)
        shape_index = len(rows) + 1
        row, row_bad, pretty_bad = analyze_shape(
            adj=adj,
            leaves=leaves,
            n=n,
            shape_index=shape_index,
            int_tol=int_tol,
            ignore_zero=ignore_zero,
        )
        rows.append(row)
        bad_rows.extend(row_bad)
        if pretty_bad is not None:
            pretty_violations.append(pretty_bad)

        if len(rows) % progress_every == 0 or len(rows) == distinct_shapes:
            print(
                f"n={n}: collected {len(rows)}/{distinct_shapes} distinct shapes "
                f"after {attempts} attempts"
            )

    return rows, bad_rows, pretty_violations, attempts


# ============================================================
# Aggregation
# ============================================================

def aggregate(
    by_n_rows: Dict[int, List[ShapeRow]],
    attempts_by_n: Dict[int, int],
    requested_distinct_shapes: int,
) -> List[SummaryRow]:
    out = []

    for n in sorted(by_n_rows):
        rows = by_n_rows[n]
        attempts = attempts_by_n[n]
        collected = len(rows)

        total_candidate = sum(r.num_candidate_rational_eigs for r in rows)
        total_matching = sum(r.num_matching for r in rows)
        total_nonmatching = sum(r.num_nonmatching for r in rows)
        shapes_with_nonmatching = sum(r.num_nonmatching > 0 for r in rows)

        matching_seen = set()
        nonmatching_seen = set()

        for r in rows:
            if r.matching_values:
                for x in r.matching_values.split("; "):
                    matching_seen.add(x)
            if r.nonmatching_values:
                for x in r.nonmatching_values.split("; "):
                    nonmatching_seen.add(x)

        denom = collected if collected > 0 else 1

        out.append(
            SummaryRow(
                n=n,
                requested_distinct_shapes=requested_distinct_shapes,
                collected_distinct_shapes=collected,
                generation_attempts=attempts,
                total_candidate_rational_eigs=total_candidate,
                total_matching=total_matching,
                total_nonmatching=total_nonmatching,
                avg_candidate_per_shape=total_candidate / denom,
                avg_matching_per_shape=total_matching / denom,
                avg_nonmatching_per_shape=total_nonmatching / denom,
                shapes_with_nonmatching=shapes_with_nonmatching,
                matching_values_seen=" | ".join(sorted(matching_seen)),
                nonmatching_values_seen=" | ".join(sorted(nonmatching_seen)),
            )
        )

    return out


# ============================================================
# Output helpers
# ============================================================

def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def write_csv(path: str, rows: List[dict], fieldnames: List[str]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def write_pretty_violations(path: str, rows: List[PrettyViolationRow]) -> None:
    ensure_parent_dir(path)
    grouped: Dict[int, List[PrettyViolationRow]] = defaultdict(list)
    for row in rows:
        grouped[row.n].append(row)

    with open(path, "w", encoding="utf-8") as f:
        if not rows:
            f.write("No violations found under the current rule.\n")
            return

        for n in sorted(grouped):
            f.write("#" * 78 + "\n")
            f.write(f"Violations for n = {n}\n")
            f.write("#" * 78 + "\n\n")
            for row in grouped[n]:
                f.write(row.pretty_text)
                f.write("\n")


def print_summary_table(summary_rows: List[SummaryRow]) -> None:
    headers = [
        "n",
        "req_shapes",
        "got_shapes",
        "attempts",
        "cand_rat",
        "match",
        "nonmatch",
        "avg_cand",
        "avg_match",
        "avg_nonmatch",
        "shapes_w_nonmatch",
    ]

    data = []
    for r in summary_rows:
        data.append([
            str(r.n),
            str(r.requested_distinct_shapes),
            str(r.collected_distinct_shapes),
            str(r.generation_attempts),
            str(r.total_candidate_rational_eigs),
            str(r.total_matching),
            str(r.total_nonmatching),
            f"{r.avg_candidate_per_shape:.4f}",
            f"{r.avg_matching_per_shape:.4f}",
            f"{r.avg_nonmatching_per_shape:.4f}",
            str(r.shapes_with_nonmatching),
        ])

    widths = [len(h) for h in headers]
    for row in data:
        for i, x in enumerate(row):
            widths[i] = max(widths[i], len(x))

    def fmt_row(row: List[str]) -> str:
        return " | ".join(x.rjust(widths[i]) for i, x in enumerate(row))

    sep = "-+-".join("-" * w for w in widths)

    print(fmt_row(headers))
    print(sep)
    for row in data:
        print(fmt_row(row))


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample DISTINCT unlabeled UBT shapes and inspect rational eigenvalues of the PLDM.",
        epilog=(
            "Example:\n"
            "  python script_name.py --n-max 30 --distinct-shapes 500\n\n"
            "Show help with:\n"
            "  python script_name.py --help"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--n-max",
        type=int,
        required=True,
        help="run for n = 3,...,n-max",
    )
    parser.add_argument(
        "--distinct-shapes",
        type=int,
        required=True,
        help="target number of DISTINCT unlabeled shapes per n",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123456789,
        help="base random seed",
    )
    parser.add_argument(
        "--int-tol",
        type=float,
        default=1e-7,
        help="tolerance for recognizing integer eigenvalues of the lifted matrix B",
    )
    parser.add_argument(
        "--max-attempt-factor",
        type=int,
        default=50,
        help="max attempts per n = factor * distinct-shapes",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="progress message every this many collected shapes",
    )
    parser.add_argument(
        "--count-zero",
        action="store_true",
        help="include 0 among candidate rational eigenvalues inside (-1/6, 1/2); default is to ignore it",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default="out/distinct_shape_summary.csv",
        help='output CSV for summary by n (default: "out/distinct_shape_summary.csv")',
    )
    parser.add_argument(
        "--details-out",
        type=str,
        default="out/distinct_shape_details.csv",
        help='output CSV with one row per distinct sampled shape (default: "out/distinct_shape_details.csv")',
    )
    parser.add_argument(
        "--nonmatching-out",
        type=str,
        default="out/distinct_shape_nonmatching_rational_eigenvalues.csv",
        help='output CSV with nonmatching rational eigenvalues (default: "out/distinct_shape_nonmatching_rational_eigenvalues.csv")',
    )
    parser.add_argument(
        "--violations-pretty-out",
        type=str,
        default="out/distinct_shape_violations_pretty.txt",
        help='pretty text report for violating matrices and spectra (default: "out/distinct_shape_violations_pretty.txt")',
    )

    args = parser.parse_args()

    if args.n_max < 3:
        raise ValueError("--n-max must be at least 3.")
    if args.distinct_shapes <= 0:
        raise ValueError("--distinct-shapes must be positive.")
    if args.max_attempt_factor <= 0:
        raise ValueError("--max-attempt-factor must be positive.")
    if args.progress_every <= 0:
        raise ValueError("--progress-every must be positive.")
    if args.int_tol <= 0:
        raise ValueError("--int-tol must be positive.")

    all_rows: List[ShapeRow] = []
    all_nonmatching_rows: List[NonmatchingEigenvalueRow] = []
    all_pretty_violations: List[PrettyViolationRow] = []
    by_n_rows: Dict[int, List[ShapeRow]] = {}
    attempts_by_n: Dict[int, int] = {}

    t0 = time.time()

    for n in range(3, args.n_max + 1):
        print(f"\nCollecting distinct shapes for n={n}")
        rows, bad_rows, pretty_rows, attempts = sample_distinct_shapes_for_n(
            n=n,
            distinct_shapes=args.distinct_shapes,
            seed=args.seed,
            int_tol=args.int_tol,
            max_attempt_factor=args.max_attempt_factor,
            progress_every=args.progress_every,
            ignore_zero=not args.count_zero,
        )
        by_n_rows[n] = rows
        attempts_by_n[n] = attempts
        all_rows.extend(rows)
        all_nonmatching_rows.extend(bad_rows)
        all_pretty_violations.extend(pretty_rows)

        print(
            f"Finished n={n}: collected {len(rows)} distinct shapes "
            f"after {attempts} attempts"
        )

    summary_rows = aggregate(
        by_n_rows=by_n_rows,
        attempts_by_n=attempts_by_n,
        requested_distinct_shapes=args.distinct_shapes,
    )

    write_csv(
        args.summary_out,
        [asdict(r) for r in summary_rows],
        fieldnames=list(SummaryRow.__annotations__.keys()),
    )
    write_csv(
        args.details_out,
        [asdict(r) for r in all_rows],
        fieldnames=list(ShapeRow.__annotations__.keys()),
    )
    write_csv(
        args.nonmatching_out,
        [asdict(r) for r in all_nonmatching_rows],
        fieldnames=list(NonmatchingEigenvalueRow.__annotations__.keys()),
    )
    write_pretty_violations(args.violations_pretty_out, all_pretty_violations)

    print("\nSummary table:\n")
    print_summary_table(summary_rows)

    print()
    print(f"Summary CSV: {args.summary_out}")
    print(f"Details CSV: {args.details_out}")
    print(f"Nonmatching rational eigenvalues CSV: {args.nonmatching_out}")
    print(f"Pretty violations report: {args.violations_pretty_out}")
    print(f"Elapsed time: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()