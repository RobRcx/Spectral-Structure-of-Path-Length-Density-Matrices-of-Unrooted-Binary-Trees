#!/usr/bin/env python3

import argparse
import csv
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

# Numerical/SDP dependencies are imported lazily.  The parent process imports
# NumPy only; by default every SDP solve is executed in a fresh spawned child
# process, and CVXPY/solver DLLs are loaded only inside that child.  This is
# deliberate on Windows: a native solver crash then kills one worker instead
# of corrupting the long-running experiment process.
cp = None
np = None


# ---------------------------------------------------------------------
# Reading the previous BMEP result file
# ---------------------------------------------------------------------

def parse_results_file(path):
    """
    Reads files of the form:

        instance obj time nodes cuts rlx time gap
        00-A-test_n4 1500.0 0.0 0 0 1500.0 0.0 0.0
        ...

    The header has duplicate 'time', so columns are parsed by position.

    obj is interpreted as the integral BMEP solution.
    """
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if not lines:
        raise ValueError(f"Empty results file: {path}")

    for ln in lines:
        parts = ln.split()

        if not parts:
            continue

        if parts[0].lower() == "instance":
            continue

        if len(parts) < 2:
            continue

        row = {
            "instance": parts[0],
            "obj": float(parts[1]),
        }

        if len(parts) >= 8:
            row.update({
                "bb_time": float(parts[2]),
                "nodes": int(float(parts[3])),
                "cuts": int(float(parts[4])),
                "orig_rlx": float(parts[5]),
                "orig_rlx_time": float(parts[6]),
                "orig_gap": float(parts[7]),
            })

        rows.append(row)

    return rows


def infer_n_from_name(name):
    m = re.search(r"_n(\d+)", name)
    if m:
        return int(m.group(1))
    return None


# ---------------------------------------------------------------------
# Reading distance matrices from ../data/instances/original
# ---------------------------------------------------------------------

def locate_instance_file(instance_name, folder):
    folder = Path(folder)

    candidates = [
        folder / instance_name,
        folder / f"{instance_name}.txt",
        folder / f"{instance_name}.dat",
        folder / f"{instance_name}.csv",
        folder / f"{instance_name}.tsv",
        folder / f"{instance_name}.matrix",
        folder / f"{instance_name}.dist",
    ]

    for c in candidates:
        if c.exists() and c.is_file():
            return c

    matches = sorted(glob.glob(str(folder / f"{instance_name}*")))
    matches = [Path(m) for m in matches if Path(m).is_file()]

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find instance '{instance_name}' in folder '{folder}'."
    )


def floats_in_line(line):
    line = line.split("#", 1)[0]
    line = line.split("%", 1)[0]
    line = line.replace(",", " ").replace(";", " ")

    out = []
    for tok in line.split():
        try:
            out.append(float(tok))
        except ValueError:
            pass

    return out


def load_distance_matrix(path, expected_n=None):
    """
    Flexible distance-matrix reader.

    Supports:
      - first line = n, followed by an n x n matrix;
      - plain n x n whitespace/csv matrix;
      - PHYLIP-like rows with labels followed by n numbers;
      - flat list of n^2 values, optionally preceded by n.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = [ln.strip() for ln in f if ln.strip()]

    numeric_lines = [floats_in_line(ln) for ln in raw_lines]
    numeric_lines = [x for x in numeric_lines if x]

    if not numeric_lines:
        raise ValueError(f"No numeric data found in {path}")

    n = expected_n
    start = 0

    # First line may contain only n.
    if len(numeric_lines[0]) == 1:
        first = numeric_lines[0][0]
        if abs(first - round(first)) < 1e-9:
            possible_n = int(round(first))
            if n is None or n == possible_n:
                n = possible_n
                start = 1

    data_lines = numeric_lines[start:]

    if n is None:
        lengths = [len(x) for x in data_lines]

        if len(set(lengths)) == 1 and len(data_lines) == lengths[0]:
            n = len(data_lines)
        else:
            flat = [v for row in data_lines for v in row]
            root = int(round(math.sqrt(len(flat))))
            if root * root != len(flat):
                raise ValueError(f"Cannot infer matrix size from {path}")
            n = root

    rows = []

    for nums in data_lines:
        if len(nums) == n:
            rows.append(nums)
        elif len(nums) == n + 1:
            # Row label/index followed by n entries.
            rows.append(nums[1:])
        elif len(nums) > n:
            # Conservative fallback: use the last n numeric values.
            rows.append(nums[-n:])

    if len(rows) >= n:
        D = np.array(rows[:n], dtype=float)
    else:
        flat = [v for row in data_lines for v in row]

        if len(flat) == n * n + 1 and abs(flat[0] - n) < 1e-9:
            flat = flat[1:]

        if len(flat) < n * n:
            raise ValueError(
                f"Not enough numeric values in {path}: "
                f"got {len(flat)}, expected {n * n}."
            )

        D = np.array(flat[: n * n], dtype=float).reshape((n, n))

    if D.shape != (n, n):
        raise ValueError(f"Loaded matrix has shape {D.shape}, expected {(n, n)}.")

    if not np.allclose(D, D.T, atol=1e-8):
        D = 0.5 * (D + D.T)

    np.fill_diagonal(D, 0.0)

    return D


def _timestamp_now():
    """Return a local, timezone-aware timestamp suitable for console logs."""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def _print_solve_start(instance, formulation, use_cut, n, K=None):
    """Print a timestamped message immediately before one solver invocation."""
    tag = "WITH" if use_cut else "WITHOUT"
    depth = f", K={K}" if K is not None else ""
    print(
        f"[{_timestamp_now()}] [{instance}] solving {formulation.upper()} "
        f"{tag} -1/4 (n={n}{depth})...",
        flush=True,
    )


def _safe_filename_component(value):
    """Return a Windows-safe filename component while preserving ordinary names."""
    text = str(value).strip() or "instance"
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = text.rstrip(" .")
    return text or "instance"


def _relaxed_solution_path(root, instance, formulation, use_cut):
    """Path of the matrix-only relaxed-solution file for one SDP solve."""
    cut_folder = "with_minus_quarter" if use_cut else "without_minus_quarter"
    filename = _safe_filename_component(instance)
    if not filename.lower().endswith(".txt"):
        filename += ".txt"
    return (
        Path(root)
        / str(formulation).lower()
        / cut_folder
        / filename
    )


RELAXED_SUMMARY_FIELDS = [
    "instance",
    "source_instance",
    "formulation",
    "minus_quarter",
    "n",
    "K",
    "solver",
    "status",
    "objective_value",
    "cpu_time_seconds",
    "solver_wall_time_seconds",
    "total_wall_time_seconds",
    "matrix_type",
    "matrix_shape",
]


def _source_instance_name(value):
    """Return only the source basename, accepting either slash convention."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    return re.split(r"[\\/]", text)[-1]


def _csv_number(value):
    """Convert a finite numeric value to a stable CSV scalar, else blank."""
    if not finite_number(value):
        return ""
    return repr(float(value))


def _write_relaxed_solution_file(root, instance, formulation, use_cut, sol):
    """Write only the relaxed result matrix for one successful SDP solve.

    PLDM writes X and Skums writes Delta. Metadata is deliberately kept out of
    the individual files and stored instead in relaxed_solutions/summary.csv.
    A resumed checkpoint solution may not carry the matrix in memory; in that
    case an already-existing matrix file is preserved.
    """
    path = _relaxed_solution_path(root, instance, formulation, use_cut)
    matrix_key = "X" if formulation == "pldm" else "Delta"
    matrix = sol.get(matrix_key)

    if matrix is None:
        # A checkpoint-resumed solve intentionally carries only scalar metadata;
        # preserve its already-existing matrix file. A newly failed solve should
        # not leave a stale matrix from an earlier fresh run under the same name.
        if sol.get("_resumed_from_checkpoint") and path.exists():
            return path
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(matrix, dtype=float)
    tmp = path.with_name(path.name + ".tmp")
    try:
        np.savetxt(tmp, arr, fmt="%.17g", delimiter=" ")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def _write_relaxed_solution_summary(
    root, instance, formulation, use_cut, sol, *, n=None, K=None, source_instance=None
):
    """Upsert one solve's scalar metadata into relaxed_solutions/summary.csv."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "summary.csv"

    matrix_key = "X" if formulation == "pldm" else "Delta"
    matrix = sol.get(matrix_key)
    if matrix is not None:
        arr = np.asarray(matrix)
        matrix_shape = f"{arr.shape[0]} {arr.shape[1]}" if arr.ndim == 2 else ""
    elif n is not None:
        matrix_shape = f"{int(n)} {int(n)}"
    else:
        matrix_shape = ""

    source_name = _source_instance_name(source_instance)
    display_instance = source_name or str(instance)

    record = {
        "instance": display_instance,
        "source_instance": source_name,
        "formulation": str(formulation),
        "minus_quarter": str(bool(use_cut)),
        "n": "" if n is None else str(int(n)),
        "K": "" if K is None else str(int(K)),
        "solver": str(sol.get("solver_used") or ""),
        "status": str(sol.get("sdp_status") or ""),
        "objective_value": _csv_number(sol.get("sdp_bound")),
        "cpu_time_seconds": _csv_number(sol.get("cpu_time")),
        "solver_wall_time_seconds": _csv_number(sol.get("sdp_time")),
        "total_wall_time_seconds": _csv_number(sol.get("sdp_time_policy_wall")),
        "matrix_type": matrix_key,
        "matrix_shape": matrix_shape,
    }

    existing = []
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                existing = [dict(row) for row in reader]
        except (OSError, csv.Error):
            existing = []

    key = (record["instance"], record["formulation"], record["minus_quarter"])
    replaced = False
    for i, row in enumerate(existing):
        row_key = (
            str(row.get("instance", "")),
            str(row.get("formulation", "")),
            str(row.get("minus_quarter", "")),
        )
        if row_key == key:
            existing[i] = record
            replaced = True
            break
    if not replaced:
        existing.append(record)

    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=RELAXED_SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(existing)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


# ---------------------------------------------------------------------
# Solver configuration
# ---------------------------------------------------------------------

def _solve_cvxpy_problem(
    problem,
    solver,
    verbose=False,
    solver_verbose=False,
    profile="default",
):
    """Solve one CVXPY problem once with the selected solver.

    ``verbose`` requests CVXPY compilation output *and* solver output.
    ``solver_verbose`` requests the native solver log only. CVXPY's documented
    ``solver_verbose=True`` switch dispatches to the selected backend, so the
    script works with MOSEK, CLARABEL, SCS, SDPA, CVXOPT, and other compatible
    CVXPY solvers without inventing backend-specific logging keywords.

    The experiment accepts both ``optimal`` and ``optimal_inaccurate`` results.
    There is deliberately no strict retry and no secondary-solver fallback.
    ``profile`` is retained only for backward compatibility with the isolated
    worker payload format.
    """
    solver_name = str(solver).upper()
    kwargs = {"solver": solver_name}

    if verbose:
        # Full CVXPY diagnostics plus the native solver log.
        kwargs["verbose"] = True
    elif solver_verbose:
        # Native solver log only.
        kwargs["solver_verbose"] = True

    if solver_name == "CLARABEL":
        # Keep Clarabel's standard numerical tolerances.  Equilibration and
        # iterative refinement are inexpensive built-in stabilizers and do not
        # trigger a second solve when CVXPY reports optimal_inaccurate.
        kwargs.update({
            "equilibrate_enable": True,
            "iterative_refinement_enable": True,
        })

    problem.solve(**kwargs)


def _scaled_objective_data(D):
    """Return (D_scaled, scale) using a positive scalar normalization.

    This is the baseline normalization used by the existing implementation:
    divide every objective coefficient by max(abs(D)) and multiply the optimum
    by the same quantity afterwards.  It is an exact reformulation.
    """
    scale = float(np.max(np.abs(D))) if D.size else 0.0
    if not math.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    return D / scale, scale


def _projected_scaled_objective_data(
    D, row_sum, diagonal_value, objective_mode
):
    """Project the objective onto the true variable subspace, then scale it.

    Every feasible matrix M in either relaxation has a fixed diagonal and a
    fixed row sum:
        diag(M) = d0 * 1,   M 1 = r * 1.
    Hence feasible perturbations H satisfy diag(H)=0 and H1=0.  We replace D
    by its Frobenius-orthogonal projection C onto
        T = {H symmetric : diag(H)=0, H1=0}.
    The discarded component is of the form
        Diag(alpha) + 1 beta^T + beta 1^T
    and therefore contributes only a known constant to <D,M>.  This is an
    exact reformulation and, unlike simple scalar scaling, removes every
    objective direction fixed by the affine equalities.

    The projected matrix C is finally divided by max(abs(C)).  For ``upper``
    mode, the original i<j objective is one half of the full symmetric inner
    product because both D and C have zero diagonal.

    Returns (C_scaled, scale, offset, objective_multiplier).
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    if n < 3:
        raise ValueError("Objective projection requires n >= 3.")

    one = np.ones(n)
    diag_D = np.diag(D).copy()
    row_D = D @ one

    # Orthogonal decomposition
    #   D = C + Diag(alpha) + 1 beta^T + beta 1^T,
    # with diag(C)=0 and C1=0.
    g = row_D - diag_D
    beta_sum = float(np.sum(g)) / (2.0 * (n - 1.0))
    beta = (g - beta_sum * one) / (n - 2.0)
    alpha = diag_D - 2.0 * beta

    C = (
        D
        - np.diag(alpha)
        - np.outer(one, beta)
        - np.outer(beta, one)
    )
    C = 0.5 * (C + C.T)

    constant_full = (
        float(diagonal_value) * float(np.sum(alpha))
        + 2.0 * float(row_sum) * float(np.sum(beta))
    )

    # Remove roundoff in the theoretically zero diagonal and transfer its
    # (fixed) contribution to the constant, preserving the objective exactly
    # up to floating-point arithmetic.
    diag_roundoff = np.diag(C).copy()
    constant_full += float(diagonal_value) * float(np.sum(diag_roundoff))
    np.fill_diagonal(C, 0.0)

    scale = float(np.max(np.abs(C))) if C.size else 0.0
    if not math.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    multiplier = 1.0 if objective_mode == "full" else 0.5
    offset = multiplier * constant_full
    return C / scale, scale, offset, multiplier


def _rescaled_problem_value(value, scale, offset=0.0):
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(x):
        return x
    return x * float(scale) + float(offset)


def _orthogonal_complement_basis(v):
    """Return an orthonormal basis for v^perp as columns of a dense matrix."""
    v = np.asarray(v, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("Cannot build an orthogonal complement of the zero vector.")

    # A Householder reflection H maps v/||v|| to +/-e_1.  Since H is
    # orthogonal, columns 2,...,m of H form an orthonormal basis of v^perp.
    u = v / norm
    e = np.zeros_like(u)
    e[0] = 1.0
    sign = 1.0 if u[0] >= 0.0 else -1.0
    h = u + sign * e
    hnorm = float(np.linalg.norm(h))
    if hnorm <= 1.0e-15:
        # This only occurs when u = -e_1; the remaining coordinate vectors
        # already span the orthogonal complement.
        return np.eye(v.size)[:, 1:]
    h = h / hnorm
    H = np.eye(v.size) - 2.0 * np.outer(h, h)
    return H[:, 1:]


def _ones_perp_basis(n):
    """Orthonormal n x (n-1) basis matrix for 1^perp."""
    return _orthogonal_complement_basis(np.ones(int(n), dtype=float))


# ---------------------------------------------------------------------
# SDP relaxation
# ---------------------------------------------------------------------

def unordered_pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def pldm_sdp_bound(
    D,
    solver="CLARABEL",
    objective_mode="full",
    manifold="none",
    strong_triangle=False,
    minus_quarter=True,
    verbose=False,
    solver_verbose=False,
    solver_profile="default",
    numerical_stabilization=False,
):
    """
    Computes a PLDM-based SDP lower bound for BMEP.

    Basic variables:
        X_ij ≈ 2^{-tau_ij}

    Basic constraints:
        X symmetric
        diag(X) = 0
        X 1 = 1/2 1                    Kraft equalities
        2^{-(n-1)} <= X_ij <= 1/4
        X + 1/4 I - 3/(4n) J >= 0       centered -1/4 spectral bound (optional)
        1/2 I - X >= 0                  upper spectral bound

    Optional semidefinite/linear manifold approximation:

        --manifold entropy

    This introduces lambda variables for the convex hull of the dyadic graph

        tau in {2, ..., n-1},
        x_tau = 2^{-tau},
        h_tau = tau 2^{-tau}.

    For each pair {i,j}:

        X_ij = sum_tau lambda_ij,tau x_tau,
        H_ij = sum_tau lambda_ij,tau h_tau,
        sum_tau lambda_ij,tau = 1,
        lambda_ij,tau >= 0.

    Then the scalar UBT-manifold condition is imposed as

        sum_{i<j} H_ij = (2n - 3)/2,

    equivalent to

        sum_{i != j} tau_ij 2^{-tau_ij} = 2n - 3.

    This is still a pure SDP plus linear constraints.

    Optional:

        --strong-triangle

    If manifold == entropy, also defines

        T_ij = sum_tau lambda_ij,tau tau

    and adds the strong triangle inequalities

        T_ij + T_ik - T_jk >= 2

    for all triples.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]

    if D.shape != (n, n):
        raise ValueError("D must be square.")

    if n < 3:
        raise ValueError("UBT instances require n >= 3.")

    if not np.allclose(D, D.T, atol=1e-8):
        D = 0.5 * (D + D.T)

    np.fill_diagonal(D, 0.0)

    if objective_mode not in {"full", "upper"}:
        raise ValueError("objective_mode must be 'full' or 'upper'.")

    if numerical_stabilization:
        D_solver, objective_scale, objective_offset, objective_multiplier = (
            _projected_scaled_objective_data(
                D,
                row_sum=0.5,
                diagonal_value=0.0,
                objective_mode=objective_mode,
            )
        )
    else:
        D_solver, objective_scale = _scaled_objective_data(D)
        objective_offset = 0.0
        objective_multiplier = None

    if manifold not in {"none", "entropy"}:
        raise ValueError("manifold must be 'none' or 'entropy'.")

    if strong_triangle and manifold != "entropy":
        raise ValueError("--strong-triangle requires --manifold entropy.")

    I = np.eye(n)
    J = np.ones((n, n))
    one = np.ones(n)

    x_min = 2.0 ** (-(n - 1))
    x_max = 0.25

    X = cp.Variable((n, n), symmetric=True)

    constraints = [
        cp.diag(X) == 0,
        X @ one == 0.5 * one,
    ]

    # The two spectral matrices below have the all-ones vector as an
    # algebraically forced null direction.  In stabilized mode we impose the
    # equivalent LMIs only on 1^perp, eliminating that facial degeneracy.
    Q = _ones_perp_basis(n) if numerical_stabilization else None
    if numerical_stabilization:
        constraints.append(
            Q.T @ (0.5 * I - X) @ Q >> 0
        )
    else:
        constraints.append(
            0.5 * I - X >> 0
        )

    # Optional centered lower spectral bound: on 1^perp this enforces
    # lambda_min(X) >= -1/4.  Since X 1 = (1/2)1, the unreduced matrix has
    # the all-ones vector as a forced zero eigenvector.
    if minus_quarter:
        if numerical_stabilization:
            constraints.append(
                Q.T @ (X + 0.25 * I) @ Q >> 0
            )
        else:
            constraints.append(
                X + 0.25 * I - (3.0 / (4.0 * n)) * J >> 0
            )

    pairs = unordered_pairs(n)
    pair_id = {p: a for a, p in enumerate(pairs)}

    def eid(a, b):
        if a > b:
            a, b = b, a
        return pair_id[(a, b)]

    for i, j in pairs:
        constraints += [
            X[i, j] >= x_min,
            X[i, j] <= x_max,
        ]

    Lambda = None
    H_expr = {}
    T_expr = {}

    if manifold == "entropy":
        taus = np.arange(2, n, dtype=float)  # 2, ..., n-1
        x_vals = np.array([2.0 ** (-t) for t in taus], dtype=float)
        h_vals = np.array([t * (2.0 ** (-t)) for t in taus], dtype=float)

        num_pairs = len(pairs)
        num_tau = len(taus)

        Lambda = cp.Variable((num_pairs, num_tau), nonneg=True)

        entropy_terms = []

        for a, (i, j) in enumerate(pairs):
            lam = Lambda[a, :]

            x_expr = lam @ x_vals
            h_expr = lam @ h_vals
            t_expr = lam @ taus

            constraints += [
                cp.sum(lam) == 1.0,
                X[i, j] == x_expr,
            ]

            H_expr[(i, j)] = h_expr
            T_expr[(i, j)] = t_expr

            entropy_terms.append(h_expr)

        # UBT-manifold condition:
        #
        # ordered sum:   sum_{i != j} tau_ij 2^{-tau_ij} = 2n - 3
        # unordered sum: sum_{i < j} tau_ij 2^{-tau_ij} = (2n - 3)/2
        #
        constraints.append(cp.sum(entropy_terms) == 0.5 * (2.0 * n - 3.0))

        if strong_triangle:
            for i in range(n):
                for j in range(i + 1, n):
                    for k in range(j + 1, n):
                        tij = T_expr[(min(i, j), max(i, j))]
                        tik = T_expr[(min(i, k), max(i, k))]
                        tjk = T_expr[(min(j, k), max(j, k))]

                        constraints += [
                            tij + tik - tjk >= 2.0,
                            tij + tjk - tik >= 2.0,
                            tik + tjk - tij >= 2.0,
                        ]

    if numerical_stabilization:
        # After projection, use the full symmetric inner product.  In ``upper``
        # mode the original i<j objective is exactly one half of the full one.
        objective_expr = objective_multiplier * cp.sum(cp.multiply(D_solver, X))
    elif objective_mode == "full":
        objective_expr = cp.sum(cp.multiply(D_solver, X))
    else:
        objective_expr = cp.sum(cp.multiply(np.triu(D_solver, 1), X))

    problem = cp.Problem(cp.Minimize(objective_expr), constraints)

    t0 = time.time()

    _solve_cvxpy_problem(
        problem,
        solver=solver,
        verbose=verbose,
        solver_verbose=solver_verbose,
        profile=solver_profile,
    )

    elapsed = time.time() - t0

    result = {
        "sdp_bound": _rescaled_problem_value(
            problem.value, objective_scale, objective_offset
        ),
        "sdp_time": elapsed,
        "sdp_status": problem.status,
        "objective_scale": objective_scale,
        "objective_offset": objective_offset,
        "numerical_stabilization": bool(numerical_stabilization),
        "solver_profile": solver_profile,
        "X": X.value,
        "Lambda": None if Lambda is None else Lambda.value,
    }

    return result

# ---------------------------------------------------------------------
# Skums / SDPTree relaxation
# ---------------------------------------------------------------------

def _row(v, n):
    return cp.reshape(v, (1, n), order="C")


def _col(v, n):
    return cp.reshape(v, (n, 1), order="C")


def skums_repo_sdp_bound(
    D,
    solver="CLARABEL",
    objective_mode="full",
    max_depth=None,
    minus_quarter=False,
    verbose=False,
    solver_verbose=False,
    solver_profile="default",
    numerical_stabilization=False,
):
    """
    CVXPY port of the public SDPTree solveSDPRelaxation.m model.

    The repo uses scaled matrices Yt^(k) = 2^k Y^(k) for conditioning.
    This function follows that scaled model, including the two extra
    depth/tree-feasibility families and the singleton-after-leaf constraints
    present in the public implementation.

    If ``numerical_stabilization`` is enabled, only exact reformulations are
    applied: facial reduction of PSD blocks with forced null directions;
    congruence scaling of the local 2x2 PSD blocks; elimination of the
    independent z variable and redundant bounds/PSD constraints; normalization
    and deduplication of selected linear inequalities; and orthogonal
    projection/scaling of the objective onto the subspace not fixed by the
    row-sum/diagonal equalities.  The projected feasible set and the reported
    SDP bound are unchanged.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    if D.shape != (n, n):
        raise ValueError("D must be square.")
    if n < 3:
        raise ValueError("BME instances require n >= 3.")
    if not np.allclose(D, D.T, atol=1e-8):
        D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)

    if objective_mode not in {"full", "upper"}:
        raise ValueError("objective_mode must be 'full' or 'upper'.")

    if numerical_stabilization:
        D_solver, objective_scale, objective_offset, objective_multiplier = (
            _projected_scaled_objective_data(
                D,
                row_sum=1.5,
                diagonal_value=1.0,
                objective_mode=objective_mode,
            )
        )
    else:
        D_solver, objective_scale = _scaled_objective_data(D)
        objective_offset = 0.0
        objective_multiplier = None

    # Smallest universal depth cap for an n-leaf unrooted binary tree
    # after choosing a suitable rooting edge.  This is the default because
    # it gives the strongest member of the implemented Skums depth-bounded
    # relaxation that remains a valid lower-bound relaxation for unrestricted
    # BMEP.  The smaller repository logarithmic depth is a heuristic restriction
    # and is deliberately NOT used here unless explicitly requested.
    valid_depth = int(math.ceil(n / 2.0))
    K = valid_depth if max_depth is None else int(max_depth)
    if K < 1:
        raise ValueError("max_depth must be at least 1.")

    one = np.ones(n)
    I = np.eye(n)
    J = np.ones((n, n))
    off_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    upper_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    depths = np.arange(1, K + 1, dtype=float)
    w = np.power(2.0, -depths)
    w2 = np.power(2.0, -2.0 * depths)

    # a_{i,d}: relaxed depth assignment.  In stabilized mode z is eliminated
    # as an independent variable and substituted exactly as z = a w, removing
    # n variables and n equality constraints.
    a = cp.Variable((n, K), name="a")
    if numerical_stabilization:
        z = a @ w
    else:
        z = cp.Variable(n, name="z")

    # Scaled level matrices from the public SDPTree implementation:
    #     Yt[k] = 2^k Y^(k).
    # We retain this balanced level scaling in both modes; the additional
    # stabilization acts on facial degeneracy, redundant constraints,
    # constraint normalization, and the objective representation.
    Yt = [
        cp.Variable((n, n), symmetric=True, name=f"Yt_{k}")
        for k in range(K + 1)
    ]

    # Global cap/product matrix used by the public implementation.
    Zprod = cp.Variable((n, n), symmetric=True, name="Zprod")

    # Bases used for exact facial reduction of PSD constraints with known,
    # algebraically forced null vectors.
    Q = _ones_perp_basis(n) if numerical_stabilization else None
    shor_null = np.concatenate((np.array([-1.0]), one))
    R_shor = (
        _orthogonal_complement_basis(shor_null)
        if numerical_stabilization else None
    )

    constraints = []

    # Depth assignment and Kraft.  In stabilized mode we drop the redundant
    # bounds a<=1 and 2^{-K}<=z<=1/2: they follow automatically from
    # a>=0, a1=1, and z=aw.
    constraints += [
        a >= 0,
        a @ np.ones(K) == one,
    ]
    if numerical_stabilization:
        constraints.append(cp.sum(z) == 1.0)
    else:
        constraints += [
            a <= 1,
            z == a @ w,
            cp.sum(z) == 1.0,
            z >= 2.0 ** (-K),
            z <= 0.5,
        ]

    # Level-wise PSD, nonnegativity, diagonal moments, balance, and
    # local Cauchy-Schwarz PSD blocks.
    z_active = []
    s_active = []
    q_active = []

    for k in range(K + 1):
        # MATLAB: activeDepths = max(1,k):L, with 1-based depth indices.
        # For k=0 and k=1, all depths are active.
        threshold = max(1, k)
        mask = (depths >= float(threshold)).astype(float)
        w_act = w * mask
        w2_act = w2 * mask

        zk = a @ w_act
        sk = a @ w2_act
        qk = a @ mask
        z_active.append(zk)
        s_active.append(sk)
        q_active.append(qk)

        # In YALMIP, symmetric-matrix >= 0 is PSD; (: ) >= 0 is entrywise.
        # In stabilized mode the k=0 PSD constraint is omitted because the
        # root Shor block (imposed below) already implies Yt[0] >=_PSD 0.
        if not (numerical_stabilization and k == 0):
            constraints.append(Yt[k] >> 0)
        constraints += [
            Yt[k] >= 0,
            cp.diag(Yt[k]) == (2.0 ** k) * sk,
            Yt[k] @ one == zk,
        ]

        for i in range(n):
            if numerical_stabilization:
                # Congruence-scale diag(1,2^k) * local * diag(1,2^k).
                # This is PSD-equivalent and keeps all entries O(1).
                zk_local = a[i, :] @ ((2.0 ** k) * w_act)
                sk_local = a[i, :] @ ((4.0 ** k) * w2_act)
                local = cp.bmat([
                    [cp.reshape(qk[i], (1, 1), order="C"),
                     cp.reshape(zk_local, (1, 1), order="C")],
                    [cp.reshape(zk_local, (1, 1), order="C"),
                     cp.reshape(sk_local, (1, 1), order="C")],
                ])
            else:
                local = cp.bmat([
                    [cp.reshape(qk[i], (1, 1), order="C"),
                     cp.reshape(zk[i], (1, 1), order="C")],
                    [cp.reshape(zk[i], (1, 1), order="C"),
                     cp.reshape(sk[i], (1, 1), order="C")],
                ])
            constraints.append(local >> 0)

    # Nestedness in the public scaled variables:
    # Y^(k+1) <= Y^(k)  <=>  Yt^(k+1) <= 2 Yt^(k).
    for k in range(K):
        constraints.append(Yt[k + 1] <= 2.0 * Yt[k])

    # Root Shor tightening [1 z'; z Y^(0)] >= 0.  The balance equations imply
    # that (-1,1,...,1) is always in its null space.  Stabilized mode performs
    # exact facial reduction onto the orthogonal complement of that vector.
    root_shor = cp.bmat([
        [np.ones((1, 1)), _row(z, n)],
        [_col(z, n), Yt[0]],
    ])
    if numerical_stabilization:
        constraints.append(R_shor.T @ root_shor @ R_shor >> 0)
    else:
        constraints.append(root_shor >> 0)

    # Zprod constraints from the public code.  In stabilized mode the
    # standalone Zprod PSD constraint is redundant because Zprod is a principal
    # submatrix of the (facially reduced but equivalent) Shor PSD block.
    if not numerical_stabilization:
        constraints.append(Zprod >> 0)
    constraints += [
        Zprod >= 0,
        Zprod @ one == z,
        cp.diag(Zprod) == a @ w2,
    ]

    zprod_shor = cp.bmat([
        [np.ones((1, 1)), _row(z, n)],
        [_col(z, n), Zprod],
    ])
    if numerical_stabilization:
        constraints.append(R_shor.T @ zprod_shor @ R_shor >> 0)
    else:
        constraints.append(zprod_shor >> 0)

    # Off-diagonal cap: Y^(k)_ij <= Zprod_ij, i.e.
    # Yt^(k)_ij <= 2^k Zprod_ij.  Stabilized mode removes the exact duplicate
    # constraints created by looping over both (i,j) and (j,i).
    for k in range(K + 1):
        scale = 2.0 ** k
        pairs_for_cap = upper_pairs if numerical_stabilization else off_pairs
        for i, j in pairs_for_cap:
            constraints.append(Yt[k][i, j] <= scale * Zprod[i, j])

    # McCormick envelope for Zprod_ij ~= z_i z_j,
    # ell = 2^{-K}, u = 1/2 when depth counts are not fixed.
    ell = 2.0 ** (-K)
    u = 0.5
    for i, j in upper_pairs:
        constraints += [
            Zprod[i, j] <= u * z[i] + ell * z[j] - u * ell,
            Zprod[i, j] <= ell * z[i] + u * z[j] - u * ell,
            Zprod[i, j] >= ell * z[i] + ell * z[j] - ell * ell,
            Zprod[i, j] >= u * z[i] + u * z[j] - u * u,
        ]

    # Extra t-based tree-feasibility inequalities present in the repo.
    # t_d = sum_i a_{i,d} is the relaxed number of leaves at depth d.
    t = cp.sum(a, axis=0)
    if numerical_stabilization:
        # Divide the first family by 2^kk:
        #     sum_{d<=kk} 2^{-d} t_d <= 1.
        # For kk=K this is exactly the Kraft equality sum_i z_i=1, hence the
        # final inequality is redundant and is omitted.
        for kk in range(1, K):
            lhs = 0
            for d in range(1, kk + 1):
                lhs = lhs + (2.0 ** (-d)) * t[d - 1]
            constraints.append(lhs <= 1.0)
    else:
        for kk in range(1, K + 1):
            lhs = 0
            for d in range(1, kk + 1):
                lhs = lhs + (2.0 ** (kk - d)) * t[d - 1]
            constraints.append(lhs <= 2.0 ** kk)

    for kk in range(1, K + 1):
        if n > 2.0 ** kk:
            if numerical_stabilization:
                rhs = 2.0 ** kk - 1.0
                constraints.append(cp.sum(t[:kk]) / rhs <= 1.0)
            else:
                constraints.append(cp.sum(t[:kk]) <= 2.0 ** kk - 1.0)

    # Extra singleton-after-leaf constraints present in the repo.
    # If a leaf has depth d, then it must have no off-diagonal co-membership
    # at level d.  Stabilized mode divides by the small factor 2^{-d},
    # yielding coefficient-balanced inequalities 2^d Yt[d]_ij <= 1-a_id.
    for d in range(1, K + 1):
        ai = a[:, d - 1]
        if numerical_stabilization:
            # Divide by the small right-hand-side scale 2^{-d}; this keeps the
            # residual of a potentially active constraint at O(1).  Symmetry
            # also lets us keep only one copy per unordered pair.
            scale = 2.0 ** d
            for i, j in upper_pairs:
                constraints += [
                    scale * Yt[d][i, j] <= 1.0 - ai[i],
                    scale * Yt[d][i, j] <= 1.0 - ai[j],
                ]
        else:
            M = 2.0 ** (-d)
            for i, j in off_pairs:
                constraints += [
                    Yt[d][i, j] <= M * (1.0 - ai[i]),
                    Yt[d][i, j] <= M * (1.0 - ai[j]),
                ]

    # Unrooted coefficients from SDPTree.
    beta = np.zeros(K + 1, dtype=float)
    beta[0] = 2.0
    if K >= 1:
        beta[1] = 2.0
    for k in range(2, K + 1):
        beta[k] = (4.0 ** k) - (4.0 ** (k - 1))

    # Delta reconstruction in the public scaled variables:
    #     Delta = sum_k beta_k / 2^k * Yt[k].
    Delta = beta[0] * Yt[0]
    for k in range(1, K + 1):
        Delta = Delta + (beta[k] / (2.0 ** k)) * Yt[k]

    # Experimental -1/4 cut.  Because Delta 1 = (3/2)1, the unreduced LMI
    # has 1 as an algebraically forced null vector.  Stabilized mode imposes
    # the exactly equivalent PSD constraint on 1^perp.
    if minus_quarter:
        if numerical_stabilization:
            constraints.append(
                Q.T @ (Delta - 0.75 * I) @ Q >> 0
            )
        else:
            constraints.append(
                Delta - 0.75 * I - (3.0 / (4.0 * n)) * J >> 0
            )

    if numerical_stabilization:
        objective_expr = objective_multiplier * cp.sum(
            cp.multiply(D_solver, Delta)
        )
    elif objective_mode == "full":
        objective_expr = cp.sum(cp.multiply(D_solver, Delta))
    else:
        objective_expr = cp.sum(cp.multiply(np.triu(D_solver, 1), Delta))

    problem = cp.Problem(cp.Minimize(objective_expr), constraints)
    t0 = time.time()
    _solve_cvxpy_problem(
        problem,
        solver=solver,
        verbose=verbose,
        solver_verbose=solver_verbose,
        profile=solver_profile,
    )
    elapsed = time.time() - t0

    Delta_value = None if Delta.value is None else np.asarray(Delta.value, dtype=float)

    result = {
        "sdp_bound": _rescaled_problem_value(
            problem.value, objective_scale, objective_offset
        ),
        "sdp_time": elapsed,
        "sdp_status": problem.status,
        "objective_scale": objective_scale,
        "objective_offset": objective_offset,
        "solver_profile": solver_profile,
        "numerical_stabilization": bool(numerical_stabilization),
        "level_matrix_scaling": "Yt_k=2^k Y^(k)",
        "Delta": Delta_value,
        "max_depth": K,
        "minus_quarter": bool(minus_quarter),
    }

    if Delta_value is not None and np.all(np.isfinite(Delta_value)):
        Delta_sym = 0.5 * (Delta_value + Delta_value.T)
        X_value = Delta_sym - I
        centered = X_value + 0.25 * I - (3.0 / (4.0 * n)) * J

        eig_X = np.linalg.eigvalsh(X_value)
        eig_Delta = np.linalg.eigvalsh(Delta_sym)
        eig_centered = np.linalg.eigvalsh(0.5 * (centered + centered.T))

        result.update({
            "lambda_min_X": float(eig_X[0]),
            "lambda_max_X": float(eig_X[-1]),
            "lambda_min_Delta": float(eig_Delta[0]),
            "lambda_max_Delta": float(eig_Delta[-1]),
            "lambda_min_centered_minus_quarter": float(eig_centered[0]),
            "minus_quarter_violation": float(max(0.0, -eig_centered[0])),
            "delta_diag_error": float(np.max(np.abs(np.diag(Delta_sym) - 1.0))),
            "delta_rowsum_error": float(np.max(np.abs(Delta_sym @ one - 1.5 * one))),
        })
    else:
        result.update({
            "lambda_min_X": None,
            "lambda_max_X": None,
            "lambda_min_Delta": None,
            "lambda_max_Delta": None,
            "lambda_min_centered_minus_quarter": None,
            "minus_quarter_violation": None,
            "delta_diag_error": None,
            "delta_rowsum_error": None,
        })

    return result



# ---------------------------------------------------------------------
# Synthetic instance generators
# ---------------------------------------------------------------------

# Keep every synthetic family that has been used in the experiments.
# ``--synthetic all`` expands to this complete list.
SYNTHETIC_KINDS = [
    # Original eight-family benchmark suite.
    "uniform",
    "exponential",
    "lognormal",
    "discrete",
    "euclidean2d",
    "euclidean10d",
    "clustered",
    "tree_metric",
    # Additional families added later.
    "random-integer",
    "euclidean",
    "hamming",
    "rdsm",
]


def _symmetric_iid_matrix(n, rng, sampler):
    """Return a symmetric zero-diagonal matrix with i.i.d. upper entries."""
    vals = np.asarray(sampler(n * (n - 1) // 2), dtype=float)
    D = np.zeros((n, n), dtype=float)
    iu = np.triu_indices(n, 1)
    D[iu] = vals
    D[(iu[1], iu[0])] = vals
    return D


def _euclidean_distance_matrix(X):
    X = np.asarray(X, dtype=float)
    sq = np.sum(X * X, axis=1)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    D = np.sqrt(np.maximum(dist2, 0.0))
    np.fill_diagonal(D, 0.0)
    return D


def _random_binary_tree_metric(n, rng):
    """Generate an additive metric from a random weighted unrooted binary tree."""
    if n < 3:
        raise ValueError("A binary phylogenetic tree requires n >= 3.")

    # Start with the unique three-leaf unrooted binary tree.  Internal-node
    # identifiers start at n so that leaf identifiers remain 0,...,n-1.
    center = n
    next_internal = n + 1
    edges = []  # mutable list of [u, v, weight]
    for leaf in range(3):
        edges.append([leaf, center, float(rng.exponential(1.0) + 0.1)])

    # Insert each new leaf by subdividing a uniformly selected existing edge.
    for leaf in range(3, n):
        idx = int(rng.integers(0, len(edges)))
        u, v, w = edges.pop(idx)
        x = next_internal
        next_internal += 1

        # Split the selected edge into two positive pieces and attach the new
        # leaf by a positive pendant edge.
        frac = float(rng.uniform(0.25, 0.75))
        edges.append([u, x, w * frac])
        edges.append([x, v, w * (1.0 - frac)])
        edges.append([x, leaf, float(rng.exponential(1.0) + 0.1)])

    adj = {}
    for u, v, w in edges:
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, w))

    D = np.zeros((n, n), dtype=float)
    for src in range(n):
        stack = [(src, -1, 0.0)]
        while stack:
            u, parent, dist = stack.pop()
            if 0 <= u < n:
                D[src, u] = dist
            for v, w in adj[u]:
                if v != parent:
                    stack.append((v, u, dist + w))
    return D


def generate_synthetic_distance_matrix(kind, n, rng, dim=1000, integer_max=100):
    """Generate a symmetric zero-diagonal synthetic dissimilarity matrix.

    ``--synthetic all`` uses every family in ``SYNTHETIC_KINDS``.  The
    generators are deliberately simple and reproducible; the later families
    (random-integer/euclidean/hamming/rdsm) are retained in addition to the
    original eight-family benchmark suite.
    """
    if n < 3:
        raise ValueError("Synthetic BME instances require n >= 3.")

    # Original eight-family benchmark suite.
    if kind == "uniform":
        return _symmetric_iid_matrix(n, rng, lambda m: rng.uniform(0.0, 1.0, m))

    if kind == "exponential":
        return _symmetric_iid_matrix(n, rng, lambda m: rng.exponential(1.0, m))

    if kind == "lognormal":
        return _symmetric_iid_matrix(n, rng, lambda m: rng.lognormal(0.0, 1.0, m))

    if kind == "discrete":
        return _symmetric_iid_matrix(n, rng, lambda m: rng.integers(1, 11, size=m))

    if kind == "euclidean2d":
        return _euclidean_distance_matrix(rng.uniform(0.0, 1.0, size=(n, 2)))

    if kind == "euclidean10d":
        return _euclidean_distance_matrix(rng.uniform(0.0, 1.0, size=(n, 10)))

    if kind == "clustered":
        # Three well-separated Gaussian clusters in R^2.
        centers = rng.normal(0.0, 4.0, size=(3, 2))
        labels = rng.integers(0, 3, size=n)
        X = centers[labels] + rng.normal(0.0, 0.5, size=(n, 2))
        return _euclidean_distance_matrix(X)

    if kind == "tree_metric":
        return _random_binary_tree_metric(n, rng)

    # Additional families introduced in the later unified script.
    if kind == "random-integer":
        A = rng.integers(1, integer_max + 1, size=(n, n)).astype(float)
        D = np.triu(A, 1)
        D = D + D.T
        return D

    if kind == "euclidean":
        if dim < 1:
            raise ValueError("--synthetic-dim must be at least 1.")
        X = rng.normal(size=(n, dim))
        return _euclidean_distance_matrix(X)

    if kind == "hamming":
        if dim < 1:
            raise ValueError("--synthetic-dim must be at least 1.")
        X = rng.integers(0, 2, size=(n, dim), dtype=np.int8)
        D = np.zeros((n, n), dtype=float)
        for i in range(n):
            D[i, i + 1:] = np.count_nonzero(X[i + 1:] != X[i], axis=1)
        D = D + D.T
        return D

    if kind == "rdsm":
        # Start from a positive zero-diagonal matrix, Sinkhorn-scale it to a
        # doubly stochastic matrix, then symmetrize. Symmetrization preserves
        # row/column sums because both B and B^T are doubly stochastic.
        A = rng.random((n, n)) + 1e-6
        np.fill_diagonal(A, 0.0)
        B = A.copy()
        for _ in range(10000):
            rs = B.sum(axis=1)
            if np.any(rs <= 0):
                raise ValueError("Failed to generate positive row sums for RDSM.")
            B = B / rs[:, None]
            cs = B.sum(axis=0)
            if np.any(cs <= 0):
                raise ValueError("Failed to generate positive column sums for RDSM.")
            B = B / cs[None, :]
            if (np.max(np.abs(B.sum(axis=1) - 1.0)) < 1e-10 and
                    np.max(np.abs(B.sum(axis=0) - 1.0)) < 1e-10):
                break
        D = 0.5 * (B + B.T)
        np.fill_diagonal(D, 0.0)
        return D

    raise ValueError(f"Unknown synthetic type: {kind}")


def build_synthetic_rows(kind, ns, count, seed, dim, integer_max, save_folder=None):
    """Generate synthetic rows and optionally persist exactly the matrices used.

    When ``save_folder`` is provided, matrices are stored in the structured tree

        SAVE_FOLDER / n<N> / <distribution> / synthetic_<distribution>_n<N>_<rep>.txt

    so that runs involving many sizes and distributions remain easy to inspect
    and reproduce.  The files contain the plain n x n matrix and can be read
    again by ``load_distance_matrix``.
    """
    if count < 1:
        raise ValueError("--synthetic-count must be at least 1.")
    # Intentionally restart from the same seed for every family. This makes an
    # explicit single-family run reproducible and identical to that family's
    # portion of a --synthetic all run.
    rng = np.random.default_rng(seed)
    rows = []
    base_folder = Path(save_folder) if save_folder is not None else None
    if base_folder is not None:
        base_folder.mkdir(parents=True, exist_ok=True)

    for n in ns:
        for rep in range(count):
            D = generate_synthetic_distance_matrix(
                kind, n, rng, dim=dim, integer_max=integer_max
            )
            instance = f"synthetic_{kind}_n{n}_{rep:04d}"
            row = {
                "instance": instance,
                "obj": None,
                "n": int(n),
                "synthetic_type": kind,
                "synthetic_rep": rep,
                "synthetic_seed": seed,
                "synthetic_dim": dim if kind in {"euclidean", "hamming"} else (2 if kind in {"euclidean2d", "clustered"} else (10 if kind == "euclidean10d" else None)),
                "synthetic_integer_max": integer_max if kind == "random-integer" else (10 if kind == "discrete" else None),
                "_D": D,
            }
            if base_folder is not None:
                target_folder = base_folder / f"n{n}" / kind
                target_folder.mkdir(parents=True, exist_ok=True)
                path = target_folder / f"{instance}.txt"
                # First line: matrix dimension. Remaining lines: n x n matrix.
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(f"{int(n)}\n")
                    np.savetxt(f, D, delimiter=" ", fmt="%.17g")
                row["instance_file"] = str(path)
            rows.append(row)
    return rows


def build_biological_rows(folder, ns):
    """Discover biological instance files for the requested sizes.

    For a selected value n, every .txt file whose filename ends exactly in
    ``n<n>.txt`` is included (for example ``Primates_n12.txt`` for n=12).
    The search is recursive below ``folder``.  These rows are tagged as
    ``biological instances`` and are later aggregated by n in compact
    comparison output.
    """
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Biological instance folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Biological instance path is not a folder: {root}")

    txt_files = sorted(p for p in root.rglob("*.txt") if p.is_file())
    rows = []

    for n in ns:
        pattern = re.compile(rf"n{int(n)}\.txt$", re.IGNORECASE)
        matches = [path for path in txt_files if pattern.search(path.name)]
        print(f"[biological instances] n={n}: found {len(matches)} file(s) in {root}")

        for rep, path in enumerate(matches):
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                relative = path.as_posix()

            # Use a stable synthetic identifier for pairing PLDM/Skums output,
            # while preserving the real source filename/path as metadata.
            instance = f"biological_n{int(n)}_{rep:04d}"
            rows.append({
                "instance": instance,
                "obj": None,
                "n": int(n),
                "distribution": "biological instances",
                "instance_group": "biological",
                "replicate_index": rep,
                "biological_instance": path.stem,
                "biological_relative_path": relative,
                "instance_file": str(path),
            })

    return rows


# ---------------------------------------------------------------------
# Unified output helpers
# ---------------------------------------------------------------------

def finite_number(x):
    try:
        # np.isfinite(...) returns numpy.bool_, which is not JSON serializable.
        # Normalize explicitly to a built-in bool because this helper is also
        # used in checkpoint records.
        return bool(x is not None and np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def add_gap(out, obj, bound, prefix):
    if finite_number(obj) and finite_number(bound):
        b = float(bound)
        objf = float(obj)
        abs_gap = objf - b
        out[f"{prefix}_abs_gap"] = abs_gap
        out[f"{prefix}_gap_pct"] = 100.0 * abs_gap / max(abs(objf), 1e-12)
    else:
        out[f"{prefix}_abs_gap"] = None
        out[f"{prefix}_gap_pct"] = None


def add_comparison_solution(out, sol, prefix):
    out[f"{prefix}_bound"] = (
        None if sol.get("sdp_bound") is None else float(sol["sdp_bound"])
    )
    out[f"{prefix}_time"] = sol.get("sdp_time")
    out[f"{prefix}_cpu_time"] = sol.get("cpu_time")
    out[f"{prefix}_status"] = sol.get("sdp_status")

    # Skums diagnostics and worker-failure diagnostics are included when available.
    for key in (
        "lambda_min_X",
        "lambda_max_X",
        "lambda_min_Delta",
        "lambda_max_Delta",
        "lambda_min_centered_minus_quarter",
        "minus_quarter_violation",
        "delta_diag_error",
        "delta_rowsum_error",
        "objective_scale",
        "objective_offset",
        "numerical_stabilization",
        "level_matrix_scaling",
        "solver_used",
        "accepted_inaccurate",
        "sdp_time_policy_wall",
        "residuals_ok",
        "worker_error",
        "worker_exitcode",
    ):
        if key in sol:
            out[f"{prefix}_{key}"] = sol[key]


def write_detailed_csv(path, rows):
    """Write the full diagnostic output used outside comparison mode."""
    if not rows:
        with open(path, "w", newline="", encoding="utf-8"):
            pass
        return

    preferred = [
        "instance", "n", "obj", "formulation", "comparison_mode",
        "synthetic_type", "synthetic_rep", "synthetic_seed",
        "synthetic_dim", "synthetic_integer_max",
        "distribution", "instance_group", "replicate_index",
        "biological_instance", "biological_relative_path",
        "objective_mode", "manifold", "strong_triangle",
        "numerical_stabilization",
        "max_depth", "depth_mode", "global_bound_safe_depth",
        "without_minus_quarter_bound", "with_minus_quarter_bound",
        "cut_improvement_pct",
        "without_minus_quarter_abs_gap", "with_minus_quarter_abs_gap",
        "without_minus_quarter_gap_pct", "with_minus_quarter_gap_pct",
        "without_minus_quarter_lambda_min_X",
        "without_minus_quarter_lambda_min_centered_minus_quarter",
        "without_minus_quarter_minus_quarter_violation",
        "with_minus_quarter_lambda_min_X",
        "with_minus_quarter_lambda_min_centered_minus_quarter",
        "without_minus_quarter_time", "with_minus_quarter_time",
        "without_minus_quarter_cpu_time", "with_minus_quarter_cpu_time",
        "cpu_time_gap_pct",
        "without_minus_quarter_status", "with_minus_quarter_status",
        "without_minus_quarter_solver_used", "with_minus_quarter_solver_used",
        "without_minus_quarter_accepted_inaccurate", "with_minus_quarter_accepted_inaccurate",
        "without_minus_quarter_worker_error", "with_minus_quarter_worker_error",
        "without_minus_quarter_worker_exitcode", "with_minus_quarter_worker_exitcode",
        "pldm_sdp_bound", "pldm_abs_gap", "pldm_gap_pct",
        "pldm_sdp_time", "pldm_cpu_time", "pldm_sdp_status",
        "skums_sdp_bound", "skums_abs_gap", "skums_gap_pct",
        "skums_sdp_time", "skums_cpu_time", "skums_sdp_status",
        "minus_quarter", "lambda_min_X", "lambda_max_X",
        "lambda_min_Delta", "lambda_max_Delta",
        "lambda_min_centered_minus_quarter", "minus_quarter_violation",
        "delta_diag_error", "delta_rowsum_error",
        "instance_file", "orig_rlx", "orig_gap", "orig_rlx_time",
        "bb_time", "nodes", "cuts", "error",
    ]

    keys = []
    seen = set()
    for key in preferred:
        if any(key in row for row in rows):
            keys.append(key)
            seen.add(key)
    for row in rows:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_comparison_csv(path, rows, formulation):
    """Write the compact with/without -1/4 comparison table.

    Ordinary synthetic/loaded instances remain one row per instance.  Biological
    instances are different: all successfully solved biological files of the
    same n are aggregated into one row labelled ``biological instances``.
    Their displayed bounds are arithmetic means over the files for that n, and
    the displayed percentage improvement is recomputed from those mean bounds:

        100 * (mean_with - mean_without) / mean_with.

    For --formulation both the output has exactly 8 columns.  For a single
    formulation it has exactly 5 columns.
    """
    if not rows:
        with open(path, "w", newline="", encoding="utf-8"):
            pass
        return

    def distribution_label(row):
        return (
            row.get("distribution")
            or row.get("synthetic_type")
            or row.get("instance")
            or ""
        )

    def rep_index(row):
        for key in ("replicate_index", "synthetic_rep"):
            value = row.get(key)
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
        return 0

    def is_biological(row):
        return (
            row.get("instance_group") == "biological"
            or distribution_label(row) == "biological instances"
        )

    def compact_values(row):
        return (
            row.get("without_minus_quarter_bound"),
            row.get("with_minus_quarter_bound"),
            row.get("cut_improvement_pct"),
        )

    def aggregate_for_formulation(form_name):
        """Return compact entries, aggregating biological rows by n."""
        entries = []
        bio_by_n = {}

        for row in rows:
            if row.get("formulation") != form_name:
                continue

            n = row.get("n")
            try:
                n_key = int(n)
            except (TypeError, ValueError):
                n_key = None

            if is_biological(row):
                bio_by_n.setdefault(n_key, []).append(row)
                continue

            without, with_cut, gap = compact_values(row)
            entries.append({
                "key": ("instance", str(row.get("instance", ""))),
                "instance": row.get("instance"),
                "n": n_key,
                "distribution": distribution_label(row),
                "rep": rep_index(row),
                "without": without,
                "with": with_cut,
                "gap": gap,
                "count": 1,
            })

        for n_key, group in bio_by_n.items():
            # Use only files for which both comparison solves returned finite
            # values.  This keeps the with/without averages paired.
            paired = []
            for row in group:
                without, with_cut, _ = compact_values(row)
                if finite_number(without) and finite_number(with_cut):
                    paired.append((float(without), float(with_cut)))

            if paired:
                mean_without = float(np.mean([x for x, _ in paired]))
                mean_with = float(np.mean([y for _, y in paired]))
                gap = (
                    100.0 * (mean_with - mean_without) / mean_with
                    if abs(mean_with) > 1e-12 else None
                )
            else:
                mean_without = None
                mean_with = None
                gap = None

            entries.append({
                "key": ("biological", n_key),
                "instance": f"biological_n{n_key}",
                "n": n_key,
                "distribution": "biological instances",
                "rep": 0,
                "without": mean_without,
                "with": mean_with,
                "gap": gap,
                "count": len(paired),
            })
            print(
                f"[biological instances] n={n_key}, {form_name}: "
                f"aggregated {len(paired)}/{len(group)} successfully paired file(s)"
            )

        entries.sort(key=lambda x: (
            x["n"] if x.get("n") is not None else 10**9,
            str(x.get("distribution", "")),
            int(x.get("rep", 0)),
            str(x.get("instance", "")),
        ))
        return entries

    if formulation == "both":
        skums_entries = {x["key"]: x for x in aggregate_for_formulation("skums")}
        pldm_entries = {x["key"]: x for x in aggregate_for_formulation("pldm")}
        all_keys = set(skums_entries) | set(pldm_entries)

        merged = []
        for key in all_keys:
            srow = skums_entries.get(key)
            prow = pldm_entries.get(key)
            base = srow or prow or {}
            merged.append({
                "key": key,
                "n": base.get("n"),
                "distribution": base.get("distribution", ""),
                "rep": base.get("rep", 0),
                "instance": base.get("instance", ""),
                "skums": srow,
                "pldm": prow,
            })

        merged.sort(key=lambda x: (
            x["n"] if x.get("n") is not None else 10**9,
            str(x.get("distribution", "")),
            int(x.get("rep", 0)),
            str(x.get("instance", "")),
        ))

        fieldnames = [
            "n",
            "distribution",
            "Skums without -1/4",
            "Skums with -1/4",
            "Skums gap (%)",
            "PLDM without -1/4",
            "PLDM with -1/4",
            "PLDM gap (%)",
        ]

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for item in merged:
                sr = item["skums"] or {}
                pr = item["pldm"] or {}
                writer.writerow({
                    "n": item["n"],
                    "distribution": item["distribution"],
                    "Skums without -1/4": sr.get("without"),
                    "Skums with -1/4": sr.get("with"),
                    "Skums gap (%)": sr.get("gap"),
                    "PLDM without -1/4": pr.get("without"),
                    "PLDM with -1/4": pr.get("with"),
                    "PLDM gap (%)": pr.get("gap"),
                })
        return

    entries = aggregate_for_formulation(formulation)
    label = "Skums" if formulation == "skums" else "PLDM"
    fieldnames = [
        "n",
        "distribution",
        f"{label} without -1/4",
        f"{label} with -1/4",
        f"{label} gap (%)",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in entries:
            writer.writerow({
                "n": item.get("n"),
                "distribution": item.get("distribution"),
                f"{label} without -1/4": item.get("without"),
                f"{label} with -1/4": item.get("with"),
                f"{label} gap (%)": item.get("gap"),
            })

# ---------------------------------------------------------------------
# Lightweight formatted XLSX output (standard library only)
# ---------------------------------------------------------------------

def _xlsx_col_name(index):
    """1-based column index -> Excel column name."""
    out = ""
    while index:
        index, rem = divmod(index - 1, 26)
        out = chr(65 + rem) + out
    return out


def _xlsx_numeric_value(value):
    """Return int/float for finite numeric CSV values, otherwise None."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    if not math.isfinite(x):
        return None
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    return x


def _distribution_label(row):
    return (
        row.get("distribution")
        or row.get("synthetic_type")
        or ("biological instances" if row.get("instance_group") == "biological" else None)
        or row.get("instance")
        or ""
    )


def _display_instance_name(row):
    """Human-readable instance label used in XLSX output.

    Biological rows keep their stable internal identifier (for checkpointing and
    formulation pairing), but are displayed using the actual source filename.
    Other rows keep their ordinary instance name.
    """
    if row.get("instance_group") == "biological" or _distribution_label(row) == "biological instances":
        source = row.get("biological_relative_path") or row.get("instance_file")
        source_name = _source_instance_name(source)
        if source_name:
            return source_name
        biological_name = row.get("biological_instance")
        if biological_name:
            return str(biological_name)
    return str(row.get("instance", ""))


def _rep_index(row):
    for key in ("replicate_index", "synthetic_rep"):
        value = row.get(key)
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    return 0


def _distribution_order(label):
    """Stable paper-oriented ordering: synthetic families first, biological last."""
    try:
        return (0, SYNTHETIC_KINDS.index(label))
    except ValueError:
        if label == "biological instances":
            return (1, 0)
        return (2, str(label))


def _safe_n(row):
    try:
        value = row.get("n")
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _mean_finite(values):
    vals = [float(v) for v in values if finite_number(v)]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _build_comparison_tables(rows, formulation):
    """Build detailed and summary tables for --compare-minus-quarter.

    Sheet 1 keeps every actual instance, including every biological instance.
    Sheet 2 has exactly one row for each (n, distribution). All numerical
    columns, including the reported cut-improvement gap and CPU-time gap, are
    arithmetic means of the individual finite instance values. In particular,
    the summary gaps are means of the per-instance percentage gaps; they are not
    recomputed from the mean bounds or mean CPU times.
    """
    if formulation == "both":
        by_instance = {}
        for row in rows:
            inst = str(row.get("instance", ""))
            by_instance.setdefault(inst, {})[row.get("formulation")] = row

        records = []
        for inst, forms in by_instance.items():
            base = forms.get("skums") or forms.get("pldm") or {}
            sr = forms.get("skums") or {}
            pr = forms.get("pldm") or {}
            records.append({
                "n": _safe_n(base),
                "distribution": _distribution_label(base),
                "instance": _display_instance_name(base),
                "rep": _rep_index(base),
                "values": [
                    sr.get("without_minus_quarter_bound"),
                    sr.get("with_minus_quarter_bound"),
                    pr.get("without_minus_quarter_bound"),
                    pr.get("with_minus_quarter_bound"),
                    sr.get("without_minus_quarter_cpu_time"),
                    sr.get("with_minus_quarter_cpu_time"),
                    pr.get("without_minus_quarter_cpu_time"),
                    pr.get("with_minus_quarter_cpu_time"),
                    sr.get("cut_improvement_pct"),
                    pr.get("cut_improvement_pct"),
                    sr.get("cpu_time_gap_pct"),
                    pr.get("cpu_time_gap_pct"),
                ],
            })

        value_headers = [
            "Skums without -1/4",
            "Skums with -1/4",
            "PLDM without -1/4",
            "PLDM with -1/4",
            "Skums without -1/4 CPU time (s)",
            "Skums with -1/4 CPU time (s)",
            "PLDM without -1/4 CPU time (s)",
            "PLDM with -1/4 CPU time (s)",
            "Skums gap (%)",
            "PLDM gap (%)",
            "Skums CPU time gap (%)",
            "PLDM CPU time gap (%)",
        ]
    else:
        form_name = formulation
        label = "Skums" if form_name == "skums" else "PLDM"
        records = []
        for row in rows:
            if row.get("formulation") != form_name:
                continue
            records.append({
                "n": _safe_n(row),
                "distribution": _distribution_label(row),
                "instance": _display_instance_name(row),
                "rep": _rep_index(row),
                "values": [
                    row.get("without_minus_quarter_bound"),
                    row.get("with_minus_quarter_bound"),
                    row.get("without_minus_quarter_cpu_time"),
                    row.get("with_minus_quarter_cpu_time"),
                    row.get("cut_improvement_pct"),
                    row.get("cpu_time_gap_pct"),
                ],
            })
        value_headers = [
            f"{label} without -1/4",
            f"{label} with -1/4",
            f"{label} without -1/4 CPU time (s)",
            f"{label} with -1/4 CPU time (s)",
            f"{label} gap (%)",
            f"{label} CPU time gap (%)",
        ]

    records.sort(key=lambda x: (
        x["n"] if x["n"] is not None else 10**9,
        _distribution_order(x["distribution"]),
        int(x.get("rep", 0)),
        x["instance"],
    ))

    detail = [["n", "distribution", "instance"] + value_headers]
    for rec in records:
        detail.append([rec["n"], rec["distribution"], rec["instance"]] + rec["values"])

    grouped = {}
    for rec in records:
        key = (rec["n"], rec["distribution"])
        grouped.setdefault(key, []).append(rec)

    summary_headers = ["n", "distribution", "instances"] + [f"Average {h}" for h in value_headers]
    summary = [summary_headers]
    for (n_key, distribution), group in sorted(
        grouped.items(),
        key=lambda kv: (
            kv[0][0] if kv[0][0] is not None else 10**9,
            _distribution_order(kv[0][1]),
        ),
    ):
        means = []
        for j in range(len(value_headers)):
            means.append(_mean_finite(rec["values"][j] for rec in group))
        summary.append([n_key, distribution, len(group)] + means)

    return detail, summary


def _build_single_mode_tables(rows, formulation):
    """Build detailed and summary tables when only one cut mode is solved."""
    if formulation == "both":
        by_instance = {}
        for row in rows:
            inst = str(row.get("instance", ""))
            by_instance.setdefault(inst, {})[row.get("formulation")] = row

        records = []
        for inst, forms in by_instance.items():
            base = forms.get("skums") or forms.get("pldm") or {}
            sr = forms.get("skums") or {}
            pr = forms.get("pldm") or {}
            records.append({
                "n": _safe_n(base),
                "distribution": _distribution_label(base),
                "instance": _display_instance_name(base),
                "rep": _rep_index(base),
                "values": [
                    sr.get("skums_sdp_bound"), pr.get("pldm_sdp_bound"),
                    sr.get("skums_cpu_time"), pr.get("pldm_cpu_time"),
                    sr.get("skums_gap_pct"), pr.get("pldm_gap_pct"),
                ],
                "statuses": [sr.get("skums_sdp_status"), pr.get("pldm_sdp_status")],
            })
        value_headers = [
            "Skums bound", "PLDM bound",
            "Skums CPU time (s)", "PLDM CPU time (s)",
            "Skums gap (%)", "PLDM gap (%)",
        ]
        status_headers = ["Skums status", "PLDM status"]
    else:
        label = "Skums" if formulation == "skums" else "PLDM"
        bound_key = "skums_sdp_bound" if formulation == "skums" else "pldm_sdp_bound"
        gap_key = "skums_gap_pct" if formulation == "skums" else "pldm_gap_pct"
        cpu_key = "skums_cpu_time" if formulation == "skums" else "pldm_cpu_time"
        status_key = "skums_sdp_status" if formulation == "skums" else "pldm_sdp_status"
        records = []
        for row in rows:
            if row.get("formulation") != formulation:
                continue
            records.append({
                "n": _safe_n(row),
                "distribution": _distribution_label(row),
                "instance": _display_instance_name(row),
                "rep": _rep_index(row),
                "values": [row.get(bound_key), row.get(cpu_key), row.get(gap_key)],
                "statuses": [row.get(status_key)],
            })
        value_headers = [f"{label} bound", f"{label} CPU time (s)", f"{label} gap (%)"]
        status_headers = [f"{label} status"]

    records.sort(key=lambda x: (
        x["n"] if x["n"] is not None else 10**9,
        _distribution_order(x["distribution"]),
        int(x.get("rep", 0)),
        x["instance"],
    ))

    detail = [["n", "distribution", "instance"] + value_headers + status_headers]
    for rec in records:
        detail.append([rec["n"], rec["distribution"], rec["instance"]] + rec["values"] + rec["statuses"])

    grouped = {}
    for rec in records:
        grouped.setdefault((rec["n"], rec["distribution"]), []).append(rec)

    summary = [["n", "distribution", "instances"] + [f"Average {h}" for h in value_headers]]
    for (n_key, distribution), group in sorted(
        grouped.items(),
        key=lambda kv: (
            kv[0][0] if kv[0][0] is not None else 10**9,
            _distribution_order(kv[0][1]),
        ),
    ):
        means = [_mean_finite(rec["values"][j] for rec in group) for j in range(len(value_headers))]
        summary.append([n_key, distribution, len(group)] + means)

    return detail, summary


def build_xlsx_tables(rows, formulation, comparison_mode):
    if comparison_mode == "both":
        return _build_comparison_tables(rows, formulation)
    return _build_single_mode_tables(rows, formulation)


def _worksheet_xml_from_table(table):
    """Build one formatted worksheet XML document from a 2-D table."""
    if not table:
        table = [["No results"]]
    table = [list(r) for r in table]
    headers = table[0]
    n_rows = len(table)
    n_cols = max(len(r) for r in table)
    for r in table:
        if len(r) < n_cols:
            r.extend([""] * (n_cols - len(r)))

    widths = []
    for j in range(n_cols):
        vals = [str(table[i][j]) if j < len(table[i]) and table[i][j] is not None else "" for i in range(n_rows)]
        max_len = max((len(v) for v in vals), default=8)
        header = str(headers[j]) if j < len(headers) else ""
        header_lower = header.lower()
        if header_lower == "n":
            width = 7
        elif header_lower == "instances":
            width = 10
        elif header_lower in {"distribution", "instance"}:
            width = min(max(max_len + 2, 16), 34)
        else:
            width = min(max(max_len + 2, 14), 26)
        widths.append(width)

    def cell_xml(row_idx, col_idx, raw):
        ref = f"{_xlsx_col_name(col_idx)}{row_idx}"
        if row_idx == 1:
            text_value = xml_escape("" if raw is None else str(raw))
            return f'<c r="{ref}" s="1" t="inlineStr"><is><t xml:space="preserve">{text_value}</t></is></c>'

        header = str(headers[col_idx - 1]) if col_idx - 1 < len(headers) else ""
        header_lower = header.lower()
        num = _xlsx_numeric_value(raw)
        if num is not None:
            if header_lower in {"n", "instances"}:
                style = 3
            elif "gap (%)" in header_lower:
                style = 4
            else:
                style = 2
            return f'<c r="{ref}" s="{style}"><v>{num}</v></c>'

        if raw is None or str(raw) == "":
            return f'<c r="{ref}"/>'
        text_value = xml_escape(str(raw))
        return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{text_value}</t></is></c>'

    cols_xml = "".join(
        f'<col min="{j}" max="{j}" width="{widths[j-1]:.2f}" customWidth="1"/>'
        for j in range(1, n_cols + 1)
    )
    rows_xml_parts = []
    for i, row in enumerate(table, start=1):
        cells = "".join(cell_xml(i, j, row[j - 1]) for j in range(1, n_cols + 1))
        height = ' ht="30" customHeight="1"' if i == 1 else ""
        rows_xml_parts.append(f'<row r="{i}"{height}>{cells}</row>')
    rows_xml = "".join(rows_xml_parts)

    end_ref = f"{_xlsx_col_name(n_cols)}{n_rows}"
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft" activeCell="A2" sqref="A2"/></sheetView></sheetViews>
  <sheetFormatPr defaultRowHeight="15"/>
  <cols>{cols_xml}</cols>
  <sheetData>{rows_xml}</sheetData>
  <autoFilter ref="A1:{end_ref}"/>
</worksheet>'''


def write_formatted_xlsx(xlsx_path, sheets):
    """Write a formatted multi-sheet XLSX using only the Python standard library."""
    if not sheets:
        sheets = [("Results", [["No results"]])]

    styles_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="2">
    <numFmt numFmtId="164" formatCode="0.000000"/>
    <numFmt numFmtId="165" formatCode="0.0000"/>
  </numFmts>
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/><family val="2"/></font>
    <font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/><family val="2"/></font>
  </fonts>
  <fills count="3">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border><left style="thin"><color rgb="FFD9E2F3"/></left><right style="thin"><color rgb="FFD9E2F3"/></right><top style="thin"><color rgb="FFD9E2F3"/></top><bottom style="thin"><color rgb="FFD9E2F3"/></bottom><diagonal/></border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="5">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFill="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
    <xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
    <xf numFmtId="1" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
    <xf numFmtId="165" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
  </cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>'''

    cleaned = []
    used_names = set()
    for idx, (name, table) in enumerate(sheets, start=1):
        safe = re.sub(r"[\\/*?:\[\]]", "_", str(name))[:31] or f"Sheet{idx}"
        base = safe
        suffix = 2
        while safe in used_names:
            tail = f"_{suffix}"
            safe = base[:31-len(tail)] + tail
            suffix += 1
        used_names.add(safe)
        cleaned.append((safe, table))

    sheet_nodes = "".join(
        f'<sheet name="{xml_escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, (name, _) in enumerate(cleaned, start=1)
    )
    workbook_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <bookViews><workbookView activeTab="0"/></bookViews>
  <sheets>{sheet_nodes}</sheets>
</workbook>'''

    rel_nodes = "".join(
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(cleaned) + 1)
    )
    rel_nodes += f'<Relationship Id="rId{len(cleaned)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    workbook_rels = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rel_nodes}</Relationships>'''

    root_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>'''

    overrides = ''.join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(cleaned) + 1)
    )
    content_types = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  {overrides}
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>'''

    xlsx_path = Path(xlsx_path)
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary workbook first and replace the destination only after
    # the ZIP archive is complete.  This keeps the last successfully written
    # workbook intact if the process is interrupted during an incremental save.
    tmp_path = xlsx_path.with_name(xlsx_path.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("xl/workbook.xml", workbook_xml)
            zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
            zf.writestr("xl/styles.xml", styles_xml)
            for i, (_, table) in enumerate(cleaned, start=1):
                zf.writestr(f"xl/worksheets/sheet{i}.xml", _worksheet_xml_from_table(table))
        os.replace(tmp_path, xlsx_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

# ---------------------------------------------------------------------
# Process isolation and resumable checkpoints
# ---------------------------------------------------------------------

MODEL_REVISION = "skums-pldm-isolated-2026-10-03-v5-exact-numerical-stabilization"


def _json_safe(value):
    """Recursively convert values to objects accepted by the stdlib JSON encoder."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if np is not None:
        if isinstance(value, np.generic):
            # np.bool_, np.int64, np.float64, etc. -> builtin Python scalar.
            return _json_safe(value.item())
        if isinstance(value, np.ndarray):
            # Recurse after tolist() as object arrays may still contain NumPy scalars.
            return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _json_default(value):
    """Fallback for json.dumps; specifically guards against NumPy scalar leakage."""
    safe = _json_safe(value)
    if safe is value:
        # This should be unreachable for unsupported objects because _json_safe
        # stringifies them, but keep the fallback total and deterministic.
        return str(value)
    return safe


def _solution_for_checkpoint(sol):
    """Keep all scalar diagnostics, but never put large matrices in JSONL."""
    out = {}
    for key, value in sol.items():
        if key in {"X", "Lambda", "Delta"}:
            continue
        out[key] = _json_safe(value)
    return out


def _matrix_sha256(D):
    arr = np.ascontiguousarray(np.asarray(D, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def _solve_checkpoint_key(
    D,
    formulation,
    use_cut,
    solver,
    objective_mode,
    max_depth=None,
    manifold="none",
    strong_triangle=False,
    numerical_stabilization=False,
):
    """Content-addressed key: changed matrix/model/settings => automatic miss."""
    payload = {
        "model_revision": MODEL_REVISION,
        "matrix_sha256": _matrix_sha256(D),
        "formulation": formulation,
        "minus_quarter": bool(use_cut),
        "solver": str(solver).upper(),
        "objective_mode": objective_mode,
        "max_depth": None if max_depth is None else int(max_depth),
        "manifold": manifold,
        "strong_triangle": bool(strong_triangle),
        "numerical_stabilization": bool(numerical_stabilization),
    }
    # Normalize the entire payload before hashing.  This is intentionally
    # redundant with the explicit bool/int conversions above: it prevents a
    # NumPy scalar introduced by a future option from breaking every solve.
    payload = _json_safe(payload)
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest(), payload


def _load_checkpoint(path):
    """Read a JSONL checkpoint; later records replace earlier records."""
    records = {}
    p = Path(path)
    if not p.exists():
        return records
    with open(p, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # A power loss can leave the last JSONL line truncated.  Ignore
                # that line rather than making the whole experiment unusable.
                print(f"[checkpoint] ignoring malformed line {lineno} in {p}")
                continue
            key = rec.get("key")
            if key:
                records[key] = rec
    return records


def _append_checkpoint(path, key, key_payload, instance, formulation, use_cut, sol):
    """Durably append one solve result immediately after it finishes."""
    rec = {
        "key": key,
        "key_payload": key_payload,
        "instance": instance,
        "formulation": formulation,
        "minus_quarter": bool(use_cut),
        "solution": _solution_for_checkpoint(sol),
        "finite_bound": finite_number(sol.get("sdp_bound")),
        "written_unix_time": time.time(),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", buffering=1) as f:
        # Apply the recursive converter to the complete record as a final
        # guard against NumPy scalar types leaking into checkpoint metadata.
        f.write(json.dumps(
            _json_safe(rec),
            sort_keys=True,
            default=_json_default,
        ) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _exit_code_text(exitcode):
    if exitcode is None:
        return "unknown"
    # Windows native exceptions are often reported as signed 32-bit integers.
    if exitcode < 0 or exitcode > 255:
        return f"{exitcode} (0x{exitcode & 0xffffffff:08X})"
    return str(exitcode)


def _isolated_solve_worker(conn, payload):
    """One fresh-process SDP solve.  Never let native solver state accumulate."""
    global cp, np
    try:
        import numpy as _np
        import cvxpy as _cp
        np = _np
        cp = _cp

        D = _np.asarray(payload["D"], dtype=float)
        formulation = payload["formulation"]
        cpu_t0 = time.process_time()
        if formulation == "pldm":
            sol = pldm_sdp_bound(
                D,
                solver=payload["solver"],
                objective_mode=payload["objective_mode"],
                manifold=payload["manifold"],
                strong_triangle=payload["strong_triangle"],
                minus_quarter=payload["minus_quarter"],
                verbose=payload["verbose"],
                solver_verbose=payload.get("solver_verbose", False),
                solver_profile=payload.get("solver_profile", "default"),
                numerical_stabilization=payload.get("numerical_stabilization", False),
            )
            if not payload.get("return_x", False):
                sol.pop("X", None)
            if not payload.get("return_lambda", False):
                sol.pop("Lambda", None)
        elif formulation == "skums":
            sol = skums_repo_sdp_bound(
                D,
                solver=payload["solver"],
                objective_mode=payload["objective_mode"],
                max_depth=payload["max_depth"],
                minus_quarter=payload["minus_quarter"],
                verbose=payload["verbose"],
                solver_verbose=payload.get("solver_verbose", False),
                solver_profile=payload.get("solver_profile", "default"),
                numerical_stabilization=payload.get("numerical_stabilization", False),
            )
            if not payload.get("return_delta", False):
                sol.pop("Delta", None)
        else:
            raise ValueError(f"Unknown formulation in worker: {formulation}")

        sol = dict(sol)
        sol["cpu_time"] = time.process_time() - cpu_t0
        conn.send({"ok": True, "solution": sol})
    except BaseException as exc:
        # Python-level errors can be reported cleanly.  A native access violation
        # or heap corruption bypasses this block; the parent detects exitcode.
        try:
            conn.send({
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "cpu_time": (time.process_time() - cpu_t0) if "cpu_t0" in locals() else None,
            })
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _solve_in_fresh_process(payload, retries=1):
    """Solve with a spawned child; retry native crashes without killing parent."""
    attempts = max(1, int(retries) + 1)
    last_error = None
    for attempt in range(1, attempts + 1):
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_isolated_solve_worker, args=(child_conn, payload))
        proc.start()
        child_conn.close()

        message = None
        try:
            try:
                message = parent_conn.recv()
            except EOFError:
                message = None
        finally:
            parent_conn.close()
            proc.join()

        if message is not None and message.get("ok") and proc.exitcode == 0:
            return message["solution"]

        if message is not None and not message.get("ok"):
            last_error = message.get("error", "worker Python exception")
            tb = message.get("traceback")
            # Never hide Python-level solver failures.  The previous version only
            # reported the generic status ``worker_python_error``, which made a
            # missing solver / bad solver option indistinguishable from a model
            # error.  Print the actual exception immediately; --verbose also
            # prints the full worker traceback.
            print(f"    worker Python error: {last_error}")
            if (payload.get("verbose") or payload.get("solver_verbose")) and tb:
                print(tb.rstrip())
            # Retrying Python/model errors is usually pointless; return a normal
            # failed-solve record so the experiment can continue.
            return {
                "sdp_bound": None,
                "sdp_time": None,
                "cpu_time": message.get("cpu_time"),
                "sdp_status": "worker_python_error",
                "worker_error": last_error,
                "worker_traceback": tb,
            }

        last_error = f"worker exited with code {_exit_code_text(proc.exitcode)}"
        if attempt < attempts:
            print(
                f"    worker native crash ({last_error}); retrying in a fresh process "
                f"[{attempt}/{attempts - 1}]..."
            )

    return {
        "sdp_bound": None,
        "sdp_time": None,
        "sdp_status": "worker_native_crash",
        "worker_error": last_error,
        "worker_exitcode": None if proc.exitcode is None else int(proc.exitcode),
    }



def _normalized_status(sol):
    return str(sol.get("sdp_status") or "").strip().lower()


def _solution_residuals_ok(sol, formulation, use_cut, tol=1.0e-6):
    """Check inexpensive primal diagnostics available after a solve.

    These checks do not replace the solver's full KKT tests, but they prevent a
    nominally successful Skums result with visibly violated defining equalities
    or the -1/4 LMI from being accepted without a retry.
    """
    if not finite_number(sol.get("sdp_bound")):
        return False
    if formulation != "skums":
        return True

    for key in ("delta_diag_error", "delta_rowsum_error"):
        value = sol.get(key)
        if not finite_number(value) or float(value) > tol:
            return False

    if use_cut:
        value = sol.get("minus_quarter_violation")
        if not finite_number(value) or float(value) > tol:
            return False
    return True


def _full_accuracy_solution(sol, formulation, use_cut):
    return (
        _normalized_status(sol) == "optimal"
        and _solution_residuals_ok(sol, formulation, use_cut)
    )


def _usable_solution(sol):
    return (
        finite_number(sol.get("sdp_bound"))
        and _normalized_status(sol) in {"optimal", "optimal_inaccurate"}
    )



def _solver_preflight_worker(conn, solver, verbose=False, solver_verbose=False):
    """Verify solver import, CVXPY registration, options, and one tiny SDP."""
    try:
        import numpy as _np
        import cvxpy as _cp

        solver_name = str(solver).upper()
        installed = list(_cp.installed_solvers())
        if solver_name not in installed:
            raise RuntimeError(
                f"CVXPY does not see solver {solver_name}. "
                f"Installed solvers: {installed}"
            )

        # A 2x2 SDP exercises the same PSD-cone interface and solver-option path
        # used by the BMEP models, but is essentially instantaneous.
        X = _cp.Variable((2, 2), symmetric=True)
        tiny = _cp.Problem(
            _cp.Minimize(_cp.trace(X)),
            [X - _np.eye(2) >> 0],
        )
        global cp, np
        cp, np = _cp, _np
        _solve_cvxpy_problem(
            tiny,
            solver=solver_name,
            verbose=verbose,
            solver_verbose=solver_verbose,
        )

        conn.send({
            "ok": True,
            "solver": solver_name,
            "installed_solvers": installed,
            "status": tiny.status,
            "value": None if tiny.value is None else float(tiny.value),
        })
    except BaseException as exc:
        try:
            conn.send({
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _run_solver_preflight(solver, verbose=False, solver_verbose=False):
    """Run a solver smoke test in a fresh process and return its report."""
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_solver_preflight_worker,
        args=(child_conn, solver, verbose, solver_verbose),
    )
    proc.start()
    child_conn.close()
    message = None
    try:
        try:
            message = parent_conn.recv()
        except EOFError:
            message = None
    finally:
        parent_conn.close()
        proc.join()

    if message is None:
        return {
            "ok": False,
            "error": f"preflight worker exited with code {_exit_code_text(proc.exitcode)}",
            "traceback": None,
        }
    if proc.exitcode != 0 and message.get("ok"):
        return {
            "ok": False,
            "error": f"preflight worker exited with code {_exit_code_text(proc.exitcode)}",
            "traceback": None,
        }
    return message


# ---------------------------------------------------------------------
# Unified CLI
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute PLDM or Skums/SDPTree SDP bounds.  The default Skums "
            "depth is the strongest implemented universally valid BMEP "
            "relaxation (K=ceil(n/2)); the repository logarithmic depth is "
            "available only as an explicit heuristic option.  The -1/4 cut can "
            "be enabled, disabled, or compared side by side."
        )
    )

    parser.add_argument(
        "results_file",
        nargs="?",
        default=None,
        help=(
            "File with columns: instance obj time nodes cuts rlx time gap. "
            "Omit this positional argument when using --synthetic."
        ),
    )
    parser.add_argument(
        "--instances",
        default="../data/instances/original",
        help="Folder containing original distance-matrix instances referenced by results_file.",
    )
    parser.add_argument(
        "--biological-instances",
        default=None,
        metavar="FOLDER",
        help=(
            "Recursively search FOLDER for biological .txt instances whose "
            "filenames end in nX.txt for each selected n.  These instances are "
            "added to the run and aggregated by n under the tag 'biological "
            "instances' in compact comparison output."
        ),
    )
    parser.add_argument(
        "--synthetic",
        choices=SYNTHETIC_KINDS + ["all"],
        default=None,
        help=(
            "Generate synthetic distance matrices in memory instead of reading "
            "a results/instance pair. Use 'all' to run every available synthetic "
            "family in one invocation."
        ),
    )
    parser.add_argument(
        "--n-values", "--synthetic-n",
        dest="n_values",
        nargs="+",
        type=int,
        default=None,
        help=(
            "One or more explicit selected instance sizes, e.g. --n-values "
            "8 10 12.  Applies to synthetic generation, biological-instance "
            "search, and (when supplied) filtering of results_file.  "
            "--synthetic-n is retained as a backward-compatible alias."
        ),
    )
    parser.add_argument(
        "--n-start",
        type=int,
        default=None,
        help=(
            "First selected instance size in an inclusive range. "
            "Must be used together with --n-end."
        ),
    )
    parser.add_argument(
        "--n-end",
        type=int,
        default=None,
        help=(
            "Last selected instance size in an inclusive range. "
            "Must be used together with --n-start."
        ),
    )
    parser.add_argument(
        "--synthetic-count",
        type=int,
        default=10,
        help="Synthetic mode: number of instances generated for each n (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Synthetic mode: RNG seed (default: 1).",
    )
    parser.add_argument(
        "--synthetic-dim",
        type=int,
        default=1000,
        help="Synthetic Euclidean/Hamming dimension or sequence length (default: 1000).",
    )
    parser.add_argument(
        "--synthetic-integer-max",
        type=int,
        default=100,
        help="Synthetic random-integer mode: largest off-diagonal value (default: 100).",
    )
    parser.add_argument(
        "--synthetic-output-folder", "--save-synthetic",
        dest="synthetic_output_folder",
        default=None,
        metavar="FOLDER",
        help=(
            "Synthetic mode: save every generated matrix actually used by the run "
            "under FOLDER/n<N>/<distribution>/. --save-synthetic is retained as "
            "a backward-compatible alias."
        ),
    )
    parser.add_argument(
        "--out",
        default="pldm_sdp_bounds.xlsx",
        help=(
            "Output XLSX workbook. If a different suffix is supplied (for example "
            "an old .csv filename), it is automatically replaced by .xlsx. No CSV "
            "result file is written."
        ),
    )
    parser.add_argument(
        "--xlsx-out",
        default=None,
        help=(
            "Backward-compatible alias for the XLSX output path. When supplied, "
            "it overrides --out. No CSV result file is written."
        ),
    )
    parser.add_argument(
        "--solutions-folder",
        default=None,
        metavar="FOLDER",
        help=(
            "Folder for relaxed-solution outputs. Default: a 'relaxed_solutions' "
            "folder next to this script. Individual files contain only the result "
            "matrix and are organized by formulation and with/without -1/4; scalar "
            "metadata for every solve is stored in relaxed_solutions/summary.csv."
        ),
    )
    parser.add_argument(
        "--solver",
        default="CLARABEL",
        help=(
            "CVXPY SDP solver (default: CLARABEL). The script performs one solve "
            "per model and accepts both optimal and optimal_inaccurate statuses."
        ),
    )
    parser.add_argument(
        "--numerical-stabilization", "--stabilized",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable the exact numerically stabilized formulation.  For Skums "
            "this adds facial reduction of forced-null PSD blocks, normalized "
            "and deduplicated constraints, elimination of redundant variables/bounds, "
            "and objective projection/scaling.  For PLDM it facially reduces the "
            "spectral LMIs and uses the same exact objective projection/scaling. "
            "Use --no-numerical-stabilization for the baseline formulation."
        ),
    )

    parser.add_argument(
        "--objective",
        choices=["full", "upper"],
        default="full",
        help=(
            "full = sum over all ordered off-diagonal pairs; "
            "upper = sum over i<j."
        ),
    )
    parser.add_argument(
        "--formulation",
        choices=["pldm", "skums", "both"],
        default="pldm",
        help=(
            "Choose the SDP formulation. 'pldm' is the original direct PLDM "
            "relaxation; 'skums' is the lifted SDPTree/Skums relaxation; "
            "'both' runs both formulations on the same instances."
        ),
    )

    # PLDM-only options.
    parser.add_argument(
        "--manifold",
        choices=["none", "entropy"],
        default="none",
        help=(
            "PLDM only: none = basic PLDM SDP; entropy = add the convexified "
            "UBT manifold equality."
        ),
    )
    parser.add_argument(
        "--strong-triangle",
        action="store_true",
        help=(
            "PLDM only: with --manifold entropy, add convexified strong "
            "triangle inequalities."
        ),
    )

    # Skums-only depth options.
    depth_group = parser.add_mutually_exclusive_group()
    depth_group.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help=(
            "Skums only: fixed rooted depth K. By default K=ceil(n/2), the "
            "strongest universally valid depth choice of the implemented Skums "
            "BMEP relaxation.  Leave this unset for the fair lower-bound model."
        ),
    )
    depth_group.add_argument(
        "--repo-log-depth",
        action="store_true",
        help=(
            "Skums only: use K=min(ceil(2 log2 n), ceil(n/2)), matching the "
            "public SDPTree heuristic depth rule.  This is NOT the default BMEP "
            "lower-bound relaxation: whenever it is smaller than ceil(n/2), it "
            "restricts the admissible tree class."
        ),
    )

    # Common -1/4 experiment mode. Default preserves the behavior of the
    # original PLDM script: the cut is ON unless explicitly disabled/compared.
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--minus-quarter",
        dest="mode",
        action="store_const",
        const="with",
        help="Solve only WITH the centered -1/4 spectral cut (default).",
    )
    mode.add_argument(
        "--no-minus-quarter",
        dest="mode",
        action="store_const",
        const="without",
        help="Solve only WITHOUT the centered -1/4 spectral cut.",
    )
    mode.add_argument(
        "--compare-minus-quarter",
        dest="mode",
        action="store_const",
        const="both",
        help=(
            "Solve every instance twice, WITHOUT and WITH the -1/4 cut, and "
            "write the two bounds side by side. Works with both formulations."
        ),
    )
    parser.set_defaults(mode="with")

    parser.add_argument(
        "--max-n",
        type=int,
        default=None,
        help="Optional maximum n to process.",
    )

    # Saving PLDM variables.
    parser.add_argument(
        "--save-x",
        action="store_true",
        help="PLDM only: save each optimal X matrix as .npy.",
    )
    parser.add_argument(
        "--save-lambda",
        action="store_true",
        help="PLDM only: save Lambda matrices from --manifold entropy.",
    )
    parser.add_argument(
        "--x-folder",
        default="sdp_X",
        help="PLDM only: folder for saved X/Lambda matrices.",
    )

    # Saving Skums variables.
    parser.add_argument(
        "--save-delta",
        action="store_true",
        help="Skums only: save optimal Delta matrices as .npy.",
    )
    parser.add_argument(
        "--matrix-folder",
        default="skums_matrices",
        help="Skums only: folder for --save-delta.",
    )

    parser.add_argument(
        "--verbose", "--cvxpy-verbose",
        dest="verbose",
        action="store_true",
        help=(
            "Verbose CVXPY mode: print CVXPY compilation diagnostics and the "
            "native solver log. --cvxpy-verbose is an explicit alias."
        ),
    )
    parser.add_argument(
        "--solver-verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Print only the selected solver's native iteration/termination log. "
            "CVXPY dispatches this correctly to MOSEK, CLARABEL, SCS, SDPA, "
            "CVXOPT, and other compatible backends. Use --no-solver-verbose "
            "to disable it."
        ),
    )

    # Robust long-run execution.  Isolation is ON by default: every SDP solve
    # gets a fresh Python process, so native solver memory/DLL state cannot
    # accumulate across hundreds of solves.
    parser.add_argument(
        "--direct-solves",
        action="store_true",
        help=(
            "Disable per-solve process isolation and solve directly in the main "
            "process. Faster startup, but less robust for long Windows runs."
        ),
    )
    parser.add_argument(
        "--retry-crashed-solves",
        type=int,
        default=1,
        metavar="N",
        help=(
            "When an isolated worker dies in native code, retry that solve N "
            "times in fresh processes before recording failure (default: 1)."
        ),
    )
    parser.add_argument(
        "--checkpoint-file",
        default=None,
        metavar="PATH",
        help=(
            "JSONL checkpoint file. Default: <out>.checkpoint.jsonl. One record "
            "is flushed to disk after every with/without-cut solve."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Reuse successful solves from the checkpoint. Keys include a SHA-256 "
            "hash of the actual distance matrix and all relevant model settings; "
            "failed/crashed solves are retried."
        ),
    )

    args = parser.parse_args()

    # The script now produces one workbook only. Preserve old command lines
    # such as --out results.csv by transparently changing the suffix to .xlsx.
    requested_output = args.xlsx_out if args.xlsx_out is not None else args.out
    xlsx_path_obj = Path(requested_output)
    if xlsx_path_obj.suffix.lower() != ".xlsx":
        xlsx_path_obj = xlsx_path_obj.with_suffix(".xlsx")
    xlsx_path = str(xlsx_path_obj)

    script_dir = Path(__file__).resolve().parent
    solutions_root = (
        Path(args.solutions_folder).expanduser().resolve()
        if args.solutions_folder is not None
        else script_dir / "relaxed_solutions"
    )
    solutions_root.mkdir(parents=True, exist_ok=True)
    relaxed_summary_path = solutions_root / "summary.csv"
    # A fresh run starts a fresh scalar summary; --resume preserves and upserts it.
    if not args.resume and relaxed_summary_path.exists():
        relaxed_summary_path.unlink()

    if args.synthetic is None and args.results_file is None and args.biological_instances is None:
        parser.error(
            "provide results_file, use --synthetic, and/or provide --biological-instances"
        )
    if args.synthetic is not None and args.results_file is not None:
        parser.error("results_file and --synthetic are alternative primary input modes; use only one")

    range_requested = args.n_start is not None or args.n_end is not None
    if range_requested and (args.n_start is None or args.n_end is None):
        parser.error("--n-start and --n-end must be used together")
    if args.n_values is not None and range_requested:
        parser.error("use either --n-values or --n-start/--n-end, not both")

    if range_requested:
        if args.n_start < 3 or args.n_end < 3:
            parser.error("BME/UBT sizes must satisfy n >= 3")
        if args.n_start > args.n_end:
            parser.error("--n-start must be <= --n-end")
        selected_ns = list(range(args.n_start, args.n_end + 1))
    else:
        selected_ns = args.n_values
        if selected_ns is not None:
            if any(n < 3 for n in selected_ns):
                parser.error("BME/UBT sizes must satisfy n >= 3")
            # Preserve the order requested on the CLI while removing duplicates.
            selected_ns = list(dict.fromkeys(int(n) for n in selected_ns))

    if args.synthetic is not None and selected_ns is None:
        parser.error("--synthetic requires --n-values or --n-start/--n-end")
    if args.biological_instances is not None and selected_ns is None:
        parser.error(
            "--biological-instances requires --n-values or --n-start/--n-end "
            "so the script knows which nX.txt files to search for"
        )

    if args.synthetic is None and args.synthetic_output_folder is not None:
        parser.error("--synthetic-output-folder/--save-synthetic requires --synthetic")
    if args.synthetic_integer_max < 1:
        parser.error("--synthetic-integer-max must be at least 1")
    if args.retry_crashed_solves < 0:
        parser.error("--retry-crashed-solves must be >= 0")

    # Catch options that would otherwise be silently ignored. In --formulation both,
    # PLDM-specific options are applied to the PLDM run and Skums-specific options
    # are applied to the Skums run.
    if args.formulation == "skums":
        if args.manifold != "none" or args.strong_triangle:
            parser.error("--manifold/--strong-triangle apply only to PLDM runs")
        if args.save_x or args.save_lambda:
            parser.error("--save-x/--save-lambda apply only to PLDM runs")
    elif args.formulation == "pldm":
        if args.max_depth is not None or args.repo_log_depth:
            parser.error("--max-depth/--repo-log-depth apply only to Skums runs")
        if args.save_delta:
            parser.error("--save-delta applies only to Skums runs")

    if args.formulation in {"pldm", "both"} and args.strong_triangle and args.manifold != "entropy":
        parser.error("--strong-triangle requires --manifold entropy")

    if args.save_x or args.save_lambda:
        os.makedirs(args.x_folder, exist_ok=True)
    if args.save_delta:
        os.makedirs(args.matrix_folder, exist_ok=True)

    # Import NumPy in the parent only after CLI validation.  CVXPY is normally
    # imported only inside one-shot worker processes.  --direct-solves restores
    # the old in-process behavior for debugging/performance comparisons.
    global cp, np
    try:
        import numpy as np
    except Exception as e:
        parser.error(f"could not import NumPy: {e}")

    if args.direct_solves:
        try:
            import cvxpy as cp
        except Exception as e:
            parser.error(f"could not import CVXPY for --direct-solves: {e}")

    checkpoint_path = args.checkpoint_file
    if checkpoint_path is None:
        checkpoint_path = str(Path(xlsx_path).with_suffix(Path(xlsx_path).suffix + ".checkpoint.jsonl"))

    if args.resume:
        checkpoint_records = _load_checkpoint(checkpoint_path)
        if checkpoint_records:
            print(f"[checkpoint] loaded {len(checkpoint_records)} record(s) from {checkpoint_path}")
        else:
            print(f"[checkpoint] no reusable checkpoint records found in {checkpoint_path}")
    else:
        checkpoint_records = {}
        # Starting a fresh run should not silently append to an old checkpoint.
        cp_path = Path(checkpoint_path)
        cp_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cp_path, "w", encoding="utf-8"):
            pass
        print(f"[checkpoint] fresh checkpoint: {checkpoint_path}")

    if args.direct_solves:
        print("[solver isolation] OFF (--direct-solves): SDP solves run in the main process")
    else:
        print("[solver isolation] ON: every SDP solve runs in a fresh child process")

    print(
        "[numerical formulation] "
        + ("STABILIZED (exact reformulations enabled)"
           if args.numerical_stabilization
           else "BASELINE (use --numerical-stabilization to enable exact stabilizers)")
    )
    print(
        "[solver logging] "
        + (
            "CVXPY + native solver output (--verbose)"
            if args.verbose
            else "native solver output only (--solver-verbose)"
            if args.solver_verbose
            else "quiet"
        )
    )
    print(f"[relaxed solutions] writing matrix-only files under {solutions_root}")
    print(f"[relaxed solutions] scalar metadata CSV: {relaxed_summary_path}")

    # The selected solver is mandatory.  The default is Clarabel and each model
    # is solved exactly once; optimal_inaccurate is accepted and recorded.
    primary_solver = str(args.solver).upper()

    print(f"[solver preflight] testing {primary_solver} on a 2x2 SDP...")
    preflight = _run_solver_preflight(
        primary_solver,
        verbose=args.verbose,
        solver_verbose=args.solver_verbose,
    )
    if not preflight.get("ok"):
        print(f"[solver preflight] FAILED: {preflight.get('error')}")
        if preflight.get("traceback"):
            print(preflight["traceback"].rstrip())
        print("No BMEP instances were solved. Fix the solver installation/configuration and rerun.")
        return 2
    print(
        f"[solver preflight] OK: solver={preflight.get('solver')}, "
        f"status={preflight.get('status')}, value={preflight.get('value')}; "
        f"CVXPY sees {preflight.get('installed_solvers')}"
    )
    if primary_solver == "CLARABEL":
        print(
            "[solver policy] CLARABEL single-pass mode: optimal_inaccurate is accepted; "
            "no strict retry and no fallback solver"
        )

    rows = []

    if args.synthetic is not None:
        synthetic_kinds = (
            list(SYNTHETIC_KINDS)
            if args.synthetic == "all" else [args.synthetic]
        )
        for kind in synthetic_kinds:
            rows.extend(build_synthetic_rows(
                kind,
                selected_ns,
                args.synthetic_count,
                args.seed,
                args.synthetic_dim,
                args.synthetic_integer_max,
                save_folder=args.synthetic_output_folder,
            ))
        if args.synthetic_output_folder is not None:
            print(
                f"Saved generated synthetic matrices under "
                f"{Path(args.synthetic_output_folder).resolve()}"
            )
    elif args.results_file is not None:
        rows.extend(parse_results_file(args.results_file))

    if args.biological_instances is not None:
        rows.extend(build_biological_rows(args.biological_instances, selected_ns))

    formulations = ["pldm", "skums"] if args.formulation == "both" else [args.formulation]
    output_rows = []

    def resolved_input_n(row):
        """Resolve n before solving so rows can be processed in complete n-blocks."""
        value = row.get("n")
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
        return infer_n_from_name(str(row.get("instance", "")))

    # Filter once, then group all input rows by n.  Synthetic generation is
    # organized by distribution, so without this reordering an n-block would
    # remain unfinished until almost the end of a multi-n experiment.
    selected_n_set = None if selected_ns is None else set(selected_ns)
    filtered_rows = []
    for row in rows:
        rn = resolved_input_n(row)
        if selected_n_set is not None and rn is not None and rn not in selected_n_set:
            continue
        if args.max_n is not None and rn is not None and rn > args.max_n:
            continue
        filtered_rows.append(row)

    if selected_ns is not None:
        requested_n_order = {int(n): i for i, n in enumerate(selected_ns)}
    else:
        requested_n_order = {}

    def input_sort_key(row):
        rn = resolved_input_n(row)
        n_key = (
            requested_n_order.get(rn, len(requested_n_order) + (rn if rn is not None else 10**9))
            if requested_n_order
            else (rn if rn is not None else 10**9)
        )
        return (
            n_key,
            _distribution_order(_distribution_label(row)),
            _rep_index(row),
            str(row.get("instance", "")),
        )

    rows = sorted(filtered_rows, key=input_sort_key)

    def write_progress_workbook(completed_n=None, final=False):
        """Persist all results accumulated so far to the two-sheet workbook."""
        detail_table, summary_table = build_xlsx_tables(
            output_rows, args.formulation, args.mode
        )
        try:
            write_formatted_xlsx(
                xlsx_path,
                [
                    ("All instances", detail_table),
                    ("Summary", summary_table),
                ],
            )
        except Exception as exc:
            # An intermediate save (for example because the workbook is open in
            # Excel on Windows) should not abort a long SDP experiment.
            if not final:
                print(
                    f"[xlsx] WARNING: could not save results after n={completed_n}: {exc}"
                )
                return False
            raise

        if final:
            print(f"\nSaved XLSX results to {xlsx_path}")
        else:
            print(
                f"[xlsx] completed n={completed_n}; saved {len(output_rows)} result row(s) "
                f"to {xlsx_path}"
            )
        return True

    for row_index, row in enumerate(rows):
        instance = row["instance"]
        obj = row.get("obj")
        obj = float(obj) if finite_number(obj) else None
        n_from_name = infer_n_from_name(instance)
        row_n = row.get("n")
        try:
            row_n = int(row_n) if row_n is not None else n_from_name
        except (TypeError, ValueError):
            row_n = n_from_name

        next_n = (
            resolved_input_n(rows[row_index + 1])
            if row_index + 1 < len(rows)
            else None
        )
        completes_n_block = row_n is not None and next_n != row_n

        if "_D" in row:
            print(f"[{instance}] using generated synthetic instance...")
        elif row.get("instance_group") == "biological":
            print(
                f"[{instance}] loading biological instance "
                f"{row.get('biological_relative_path', row.get('instance_file'))}..."
            )
        else:
            print(f"[{instance}] loading instance...")

        try:
            if "_D" in row:
                D = np.asarray(row["_D"], dtype=float)
                n = D.shape[0]
                inst_path = row.get("instance_file")
            elif row.get("instance_file"):
                inst_path = Path(row["instance_file"])
                D = load_distance_matrix(inst_path, expected_n=row_n)
                n = D.shape[0]
            else:
                inst_path = locate_instance_file(instance, args.instances)
                D = load_distance_matrix(inst_path, expected_n=row_n)
                n = D.shape[0]
        except Exception as e:
            for formulation in formulations:
                out = {k: v for k, v in row.items() if k != "_D"}
                out.update({
                    "n": row_n,
                    "instance_file": None,
                    "formulation": formulation,
                    "objective_mode": args.objective,
                    "comparison_mode": args.mode,
                    "error": str(e),
                })
                output_rows.append(out)
            print(f"[{instance}] ERROR loading instance: {e}")
            if completes_n_block:
                write_progress_workbook(completed_n=row_n, final=False)
            continue

        for formulation in formulations:
            try:
                out = {k: v for k, v in row.items() if k != "_D"}
                out.update({
                    "n": n,
                    "instance_file": None if inst_path is None else str(inst_path),
                    "formulation": formulation,
                    "objective_mode": args.objective,
                    "comparison_mode": args.mode,
                    "numerical_stabilization": bool(args.numerical_stabilization),
                })

                if formulation == "skums":
                    if args.repo_log_depth:
                        K = min(
                            int(math.ceil(2.0 * math.log2(n))),
                            int(math.ceil(n / 2.0)),
                        )
                        depth_mode = "repo-log"
                    elif args.max_depth is not None:
                        K = int(args.max_depth)
                        depth_mode = "fixed"
                    else:
                        K = int(math.ceil(n / 2.0))
                        depth_mode = "best-valid-relaxation"

                    if K < 1:
                        raise ValueError("Resolved max depth K must be at least 1.")

                    out.update({
                        "max_depth": K,
                        "depth_mode": depth_mode,
                        "global_bound_safe_depth": bool(K >= int(math.ceil(n / 2.0))),
                    })

                    valid_depth = int(math.ceil(n / 2.0))
                    if K < valid_depth:
                        print(
                            f"[{instance}] WARNING: K={K} < ceil(n/2)={valid_depth}. "
                            "This is a restricted-depth model, not a guaranteed "
                            "lower bound for unrestricted BMEP."
                        )
                else:
                    K = None
                    out.update({
                        "manifold": args.manifold,
                        "strong_triangle": args.strong_triangle,
                    })

                relaxed_instance_name = _display_instance_name(row)

                def expected_saved_artifacts_exist(use_cut):
                    suffix = "with_minus_quarter" if use_cut else "without_minus_quarter"
                    if not _relaxed_solution_path(
                        solutions_root, relaxed_instance_name, formulation, use_cut
                    ).exists():
                        return False
                    if formulation == "pldm":
                        if args.save_x and not (Path(args.x_folder) / f"{instance}_X_{suffix}.npy").exists():
                            return False
                        if args.save_lambda and args.manifold == "entropy" and not (Path(args.x_folder) / f"{instance}_Lambda_{suffix}.npy").exists():
                            return False
                    elif args.save_delta and not (Path(args.matrix_folder) / f"{instance}_Delta_{suffix}.npy").exists():
                        return False
                    return True

                def solve_direct(use_cut, solver_name, profile="default"):
                    if formulation == "pldm":
                        return pldm_sdp_bound(
                            D,
                            solver=solver_name,
                            objective_mode=args.objective,
                            manifold=args.manifold,
                            strong_triangle=args.strong_triangle,
                            minus_quarter=use_cut,
                            verbose=args.verbose,
                            solver_verbose=args.solver_verbose,
                            solver_profile=profile,
                            numerical_stabilization=args.numerical_stabilization,
                        )
                    return skums_repo_sdp_bound(
                        D,
                        solver=solver_name,
                        objective_mode=args.objective,
                        max_depth=K,
                        minus_quarter=use_cut,
                        verbose=args.verbose,
                        solver_verbose=args.solver_verbose,
                        solver_profile=profile,
                        numerical_stabilization=args.numerical_stabilization,
                    )

                def solve_once(use_cut, solver_name, profile="default"):
                    if args.direct_solves:
                        cpu_t0 = time.process_time()
                        direct_sol = dict(solve_direct(use_cut, solver_name, profile=profile))
                        direct_sol["cpu_time"] = time.process_time() - cpu_t0
                        return direct_sol
                    payload = {
                        "D": D,
                        "formulation": formulation,
                        "solver": solver_name,
                        "solver_profile": profile,
                        "numerical_stabilization": bool(args.numerical_stabilization),
                        "objective_mode": args.objective,
                        "manifold": args.manifold,
                        "strong_triangle": args.strong_triangle,
                        "max_depth": K,
                        "minus_quarter": bool(use_cut),
                        "verbose": args.verbose,
                        "solver_verbose": bool(args.solver_verbose),
                        # X/Delta are always returned so every individual relaxed
                        # solution can be written to its human-readable text file.
                        "return_x": bool(formulation == "pldm"),
                        "return_lambda": bool(args.save_lambda and formulation == "pldm"),
                        "return_delta": bool(formulation == "skums"),
                    }
                    return _solve_in_fresh_process(
                        payload, retries=args.retry_crashed_solves
                    )

                def solve(use_cut):
                    key, key_payload = _solve_checkpoint_key(
                        D,
                        formulation=formulation,
                        use_cut=use_cut,
                        solver=primary_solver,
                        objective_mode=args.objective,
                        max_depth=K,
                        manifold=args.manifold if formulation == "pldm" else "none",
                        strong_triangle=args.strong_triangle if formulation == "pldm" else False,
                        numerical_stabilization=args.numerical_stabilization,
                    )

                    if args.resume:
                        rec = checkpoint_records.get(key)
                        rec_sol = None if rec is None else dict(rec.get("solution", {}))
                        if (rec is not None and rec.get("finite_bound") and
                                _usable_solution(rec_sol) and
                                finite_number(rec_sol.get("cpu_time")) and
                                expected_saved_artifacts_exist(use_cut)):
                            print(
                                f"    [resume] reusing checkpointed {formulation.upper()} "
                                f"{'WITH' if use_cut else 'WITHOUT'} -1/4 solve "
                                f"(status={rec_sol.get('sdp_status')})"
                            )
                            rec_sol["_resumed_from_checkpoint"] = True
                            return rec_sol

                    policy_t0 = time.time()
                    sol = solve_once(use_cut, primary_solver, profile="default")
                    sol = dict(sol)
                    sol.update({
                        "solver_used": primary_solver,
                        "accepted_inaccurate": _normalized_status(sol) == "optimal_inaccurate",
                        "sdp_time_policy_wall": time.time() - policy_t0,
                        "residuals_ok": _solution_residuals_ok(sol, formulation, use_cut),
                    })

                    if sol["accepted_inaccurate"]:
                        print(
                            f"    [solver] accepting {primary_solver} status=optimal_inaccurate "
                            f"for this solve"
                        )

                    _append_checkpoint(
                        checkpoint_path, key, key_payload, instance, formulation, use_cut, sol
                    )
                    checkpoint_records[key] = {
                        "key": key,
                        "key_payload": key_payload,
                        "instance": instance,
                        "formulation": formulation,
                        "minus_quarter": bool(use_cut),
                        "solution": _solution_for_checkpoint(sol),
                        "finite_bound": finite_number(sol.get("sdp_bound")),
                    }
                    return sol

                def save_solution(sol, use_cut):
                    suffix = "with_minus_quarter" if use_cut else "without_minus_quarter"
                    source_instance = row.get("biological_relative_path") or row.get("instance_file")
                    relaxed_path = _write_relaxed_solution_file(
                        solutions_root, relaxed_instance_name, formulation, use_cut, sol
                    )
                    summary_path = _write_relaxed_solution_summary(
                        solutions_root, instance, formulation, use_cut, sol,
                        n=n, K=K, source_instance=source_instance,
                    )
                    sol["relaxed_solution_file"] = (
                        None if relaxed_path is None else str(relaxed_path)
                    )
                    sol["relaxed_solution_summary_file"] = str(summary_path)
                    if formulation == "pldm":
                        if args.save_x and sol.get("X") is not None:
                            np.save(
                                Path(args.x_folder) / f"{instance}_X_{suffix}.npy",
                                sol["X"],
                            )
                        if args.save_lambda and sol.get("Lambda") is not None:
                            np.save(
                                Path(args.x_folder) / f"{instance}_Lambda_{suffix}.npy",
                                sol["Lambda"],
                            )
                    elif args.save_delta and sol.get("Delta") is not None:
                        np.save(
                            Path(args.matrix_folder) / f"{instance}_Delta_{suffix}.npy",
                            sol["Delta"],
                        )

                if args.mode == "both":
                    _print_solve_start(
                        instance, formulation, False, n, K=K
                    )
                    sol0 = solve(False)

                    _print_solve_start(
                        instance, formulation, True, n, K=K
                    )
                    sol1 = solve(True)

                    add_comparison_solution(out, sol0, "without_minus_quarter")
                    add_comparison_solution(out, sol1, "with_minus_quarter")
                    add_gap(out, obj, sol0.get("sdp_bound"), "without_minus_quarter")
                    add_gap(out, obj, sol1.get("sdp_bound"), "with_minus_quarter")

                    # Use the same relative-gap convention as for the objective:
                    #     100 * (WITH - WITHOUT) / WITH.
                    # Positive values mean that the WITH -1/4 solve consumed more
                    # CPU time; negative values mean that it was faster.
                    cpu0 = sol0.get("cpu_time")
                    cpu1 = sol1.get("cpu_time")
                    if finite_number(cpu0) and finite_number(cpu1) and abs(float(cpu1)) > 1e-12:
                        out["cpu_time_gap_pct"] = (
                            100.0 * (float(cpu1) - float(cpu0)) / float(cpu1)
                        )
                    else:
                        out["cpu_time_gap_pct"] = None

                    if finite_number(sol0.get("sdp_bound")) and finite_number(sol1.get("sdp_bound")):
                        X = float(sol0["sdp_bound"])  # without -1/4
                        Y = float(sol1["sdp_bound"])  # with -1/4
                        improvement_pct = (
                            100.0 * (Y - X) / Y
                            if abs(Y) > 1e-12 else None
                        )
                        out["cut_improvement_pct"] = improvement_pct
                        if improvement_pct is not None:
                            msg = (
                                f"[{instance}] {formulation}: "
                                f"without={X:.12g}, with={Y:.12g}, "
                                f"improvement={improvement_pct:.6g}%"
                            )
                        else:
                            msg = (
                                f"[{instance}] {formulation}: "
                                f"without={X:.12g}, with={Y:.12g}, "
                                "improvement=undefined (with-cut bound is zero)"
                            )
                        if finite_number(out.get("cpu_time_gap_pct")):
                            msg += (
                                f", cpu_without={float(cpu0):.6g}s"
                                f", cpu_with={float(cpu1):.6g}s"
                                f", cpu_gap={float(out['cpu_time_gap_pct']):.6g}%"
                            )
                        if sol0.get("lambda_min_centered_minus_quarter") is not None:
                            msg += (
                                ", baseline min centered eig="
                                f"{sol0['lambda_min_centered_minus_quarter']:.12g}"
                            )
                        print(msg)
                    else:
                        out["cut_improvement_pct"] = None
                        status_msg = (
                            f"[{instance}] {formulation} statuses: "
                            f"without={sol0.get('sdp_status')}, "
                            f"with={sol1.get('sdp_status')}"
                        )
                        if finite_number(out.get("cpu_time_gap_pct")):
                            status_msg += (
                                f", cpu_without={float(cpu0):.6g}s"
                                f", cpu_with={float(cpu1):.6g}s"
                                f", cpu_gap={float(out['cpu_time_gap_pct']):.6g}%"
                            )
                        print(status_msg)

                    save_solution(sol0, False)
                    save_solution(sol1, True)

                else:
                    use_cut = args.mode == "with"
                    _print_solve_start(
                        instance, formulation, use_cut, n, K=K
                    )
                    sol = solve(use_cut)
                    bound = sol.get("sdp_bound")

                    if formulation == "pldm":
                        out.update({
                            "pldm_sdp_bound": None if bound is None else float(bound),
                            "pldm_sdp_time": sol.get("sdp_time"),
                            "pldm_cpu_time": sol.get("cpu_time"),
                            "pldm_sdp_status": sol.get("sdp_status"),
                            "minus_quarter": use_cut,
                        })
                        add_gap(out, obj, bound, "pldm")
                    else:
                        out.update({
                            "skums_sdp_bound": None if bound is None else float(bound),
                            "skums_sdp_time": sol.get("sdp_time"),
                            "skums_cpu_time": sol.get("cpu_time"),
                            "skums_sdp_status": sol.get("sdp_status"),
                            "minus_quarter": use_cut,
                        })
                        add_gap(out, obj, bound, "skums")
                        for key in (
                            "lambda_min_X", "lambda_max_X",
                            "lambda_min_Delta", "lambda_max_Delta",
                            "lambda_min_centered_minus_quarter",
                            "minus_quarter_violation",
                            "delta_diag_error", "delta_rowsum_error",
                            "objective_scale", "objective_offset",
                            "numerical_stabilization", "level_matrix_scaling",
                            "solver_used",
                            "accepted_inaccurate", "cpu_time", "sdp_time_policy_wall",
                            "residuals_ok",
                        ):
                            out[key] = sol.get(key)

                    if finite_number(bound):
                        gap_key = "pldm_gap_pct" if formulation == "pldm" else "skums_gap_pct"
                        if finite_number(obj):
                            print(
                                f"[{instance}] {formulation}: obj={obj:.12g}, bound={float(bound):.12g}, "
                                f"gap={out[gap_key]:.6g}%"
                            )
                        else:
                            print(f"[{instance}] {formulation}: bound={float(bound):.12g}")
                    else:
                        print(
                            f"[{instance}] {formulation}: status={sol.get('sdp_status')}, "
                            "no finite bound returned."
                        )

                    save_solution(sol, use_cut)

                output_rows.append(out)

            except Exception as e:
                out = {k: v for k, v in row.items() if k != "_D"}
                out.update({
                    "n": n,
                    "instance_file": None if inst_path is None else str(inst_path),
                    "formulation": formulation,
                    "objective_mode": args.objective,
                    "comparison_mode": args.mode,
                    "error": str(e),
                })
                output_rows.append(out)
                print(f"[{instance}] {formulation.upper()} ERROR: {e}")
                if args.verbose or args.solver_verbose:
                    traceback.print_exc()

        if completes_n_block:
            write_progress_workbook(completed_n=row_n, final=False)

    # Final write is retained even though the last completed n-block has normally
    # just been saved.  It also covers inputs for which n could not be inferred.
    write_progress_workbook(final=True)

    print(
        "Workbook sheets: 'All instances' (one row per solved input instance, including CPU times) "
        "and 'Summary' (one row per n and distribution, with arithmetic means including CPU times). "
        "The workbook is refreshed after every completely processed n-block. "
        f"Individual matrix-only relaxed solutions are under {solutions_root}; "
        f"their scalar metadata are in {relaxed_summary_path}."
    )


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
