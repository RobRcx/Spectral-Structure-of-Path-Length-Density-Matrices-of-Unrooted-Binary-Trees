#!/usr/bin/env python3
"""
Generate all unrooted binary tree *shapes* on n leaves, assign arbitrary
leaf labels, compute eigenvalues of the shifted path-length density matrices
A = K - I (with K_ij = 2^{-M_ij}), and detect cospectral shapes.

This version is resume-friendly, parallelizable, and reports progress.

Resume behavior
---------------
- It does NOT overwrite output files at startup.
- It writes headers only if the files do not exist or are empty.
- It reads the counts file to detect which values of n were already completed.
- It skips completed n values automatically.
- For each n, it writes the representative matrix block first and the counts
  row last, so a counts row means that n was fully processed.

Parallelization
---------------
Parallelism is optional and defaults to single-thread/single-process behavior.

Process-based parallel stages:
- shape generation / extension:
    --shape-gen-workers
- distance matrix + histogram computation:
    --analysis-workers
- spectrum computation:
    --spectrum-workers
- exact pair confirmation inside spectrum buckets:
    --paircheck-workers

Native threaded linear algebra controls (set before NumPy import):
- --omp-num-threads
- --openblas-num-threads
- --mkl-num-threads
- --numexpr-num-threads
- --veclib-max-threads
- --blis-num-threads

Progress reporting
------------------
Progress printing is enabled by default. You can disable it with:
    --no-progress

You can tune it with:
    --progress-every
    --progress-min-seconds

Usage examples
--------------
Single-thread / single-process:
    python3 script.py 12

Resume from n = 8:
    python3 script.py 12 --start 8

Parallel example:
    python3 script.py 14 \
        --shape-gen-workers 4 \
        --analysis-workers 8 \
        --spectrum-workers 8 \
        --paircheck-workers 4

If you also want threaded BLAS/LAPACK:
    python3 script.py 14 \
        --analysis-workers 8 \
        --spectrum-workers 8 \
        --omp-num-threads 1 \
        --openblas-num-threads 1
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


# ======================================================================
# Early parse of native threading parameters, BEFORE importing NumPy
# ======================================================================

_preparser = argparse.ArgumentParser(add_help=False)
_preparser.add_argument("--omp-num-threads", type=int, default=1)
_preparser.add_argument("--openblas-num-threads", type=int, default=1)
_preparser.add_argument("--mkl-num-threads", type=int, default=1)
_preparser.add_argument("--numexpr-num-threads", type=int, default=1)
_preparser.add_argument("--veclib-max-threads", type=int, default=1)
_preparser.add_argument("--blis-num-threads", type=int, default=1)

_preargs, _unknown = _preparser.parse_known_args()

os.environ["OMP_NUM_THREADS"] = str(_preargs.omp_num_threads)
os.environ["OPENBLAS_NUM_THREADS"] = str(_preargs.openblas_num_threads)
os.environ["MKL_NUM_THREADS"] = str(_preargs.mkl_num_threads)
os.environ["NUMEXPR_NUM_THREADS"] = str(_preargs.numexpr_num_threads)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(_preargs.veclib_max_threads)
os.environ["BLIS_NUM_THREADS"] = str(_preargs.blis_num_threads)

import numpy as np


# ======================================================================
# Durable file writing helpers
# ======================================================================

def write_text_fresh(path: str | Path, text: str) -> None:
    """
    Overwrite 'path' with 'text', then flush and fsync.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def append_text_durably(path: str | Path, text: str) -> None:
    """
    Append 'text' to 'path', then flush and fsync, then close immediately.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def ensure_file_has_header(path: str | Path, header_text: str) -> None:
    """
    Create file with header if it does not exist or is empty.
    Otherwise leave it untouched.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if (not path.exists()) or path.stat().st_size == 0:
        write_text_fresh(path, header_text)


def read_completed_n_values(counts_filename: str | Path) -> set[int]:
    """
    Read the counts file and return the set of n values already completed.

    Expected data rows:
        n<TAB>cospectral_pairs<TAB>total_shapes

    Lines beginning with '#' and blank lines are ignored.
    Malformed non-comment lines are ignored.
    """
    path = Path(counts_filename)
    completed: set[int] = set()

    if not path.exists():
        return completed

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue

            parts = s.split()
            if not parts:
                continue

            try:
                n_val = int(parts[0])
            except ValueError:
                continue

            completed.add(n_val)

    return completed


# ======================================================================
# Progress helper
# ======================================================================

class ProgressPrinter:
    """
    Lightweight progress reporter that prints only occasionally.
    """

    def __init__(
        self,
        label: str,
        total: int,
        *,
        enabled: bool = True,
        every: int = 1000,
        min_seconds: float = 2.0,
    ):
        self.label = label
        self.total = max(0, int(total))
        self.enabled = enabled
        self.every = max(1, int(every))
        self.min_seconds = max(0.0, float(min_seconds))

        self.count = 0
        self.start_time = time.perf_counter()
        self.last_print_time = self.start_time
        self.last_print_count = 0

        if self.enabled:
            print(f"[{self.label}] start: 0/{self.total}")

    def update(self, inc: int = 1) -> None:
        if not self.enabled:
            return

        self.count += inc
        now = time.perf_counter()

        should_print = False
        if self.count >= self.total:
            should_print = True
        elif self.count - self.last_print_count >= self.every:
            if now - self.last_print_time >= self.min_seconds:
                should_print = True

        if should_print:
            self._print(now)

    def finish(self) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        if self.count < self.total:
            self.count = self.total
        self._print(now, force=True)

    def _print(self, now: float, force: bool = False) -> None:
        elapsed = now - self.start_time
        pct = 100.0 * self.count / self.total if self.total > 0 else 100.0
        rate = self.count / elapsed if elapsed > 0 else 0.0

        if self.count < self.total and rate > 0:
            remaining = (self.total - self.count) / rate
            eta_str = f", eta {remaining:.1f}s"
        else:
            eta_str = ""

        print(
            f"[{self.label}] {self.count}/{self.total} "
            f"({pct:.1f}%), elapsed {elapsed:.1f}s{eta_str}"
        )
        self.last_print_time = now
        self.last_print_count = self.count


# ======================================================================
# Shape representation (unlabeled tree)
# ======================================================================

class ShapeTree:
    """
    Unlabeled unrooted binary tree shape.

    - Stored as an adjacency dict: node -> set(neighbors).
    - Leaves are nodes with degree 1; internal nodes have degree 3.
    - Node IDs are arbitrary integers; only the adjacency structure matters.
    """

    def __init__(self, adjacency: dict[int, set[int]]):
        self.adj = {u: set(vs) for u, vs in adjacency.items()}

    def edges(self) -> list[tuple[int, int]]:
        """
        Return list of undirected edges as (u, v) with u < v.
        """
        eds: list[tuple[int, int]] = []
        for u, nbrs in self.adj.items():
            for v in nbrs:
                if u < v:
                    eds.append((u, v))
        return eds

    def add_leaf_on_edge(self, edge: tuple[int, int]) -> "ShapeTree":
        """
        Produce a new ShapeTree by subdividing edge (u, v) with a new internal
        node, then attaching a new leaf to that internal node.
        """
        u, v = edge
        adjacency = {x: set(nbrs) for x, nbrs in self.adj.items()}

        m = max(adjacency.keys())
        new_internal = m + 1
        new_leaf = m + 2

        adjacency[u].remove(v)
        adjacency[v].remove(u)

        adjacency[new_internal] = {u, v, new_leaf}
        adjacency[u].add(new_internal)
        adjacency[v].add(new_internal)
        adjacency[new_leaf] = {new_internal}

        return ShapeTree(adjacency)

    def _tree_centers(self) -> list[int]:
        """
        Find center(s) of the tree by leaf peeling.
        """
        adj = {u: set(vs) for u, vs in self.adj.items()}
        n = len(adj)
        if n == 0:
            return []

        deg = {u: len(vs) for u, vs in adj.items()}
        leaves = [u for u, d in deg.items() if d <= 1]
        removed = len(leaves)

        while removed < n:
            new_leaves = []
            for u in leaves:
                for v in list(adj[u]):
                    adj[v].remove(u)
                    deg[v] -= 1
                    if deg[v] == 1:
                        new_leaves.append(v)
                deg[u] = 0
                adj[u].clear()

            removed += len(new_leaves)
            if removed >= n:
                return new_leaves or leaves
            leaves = new_leaves

        return leaves

    def _rooted_canonical_form(self, root: int, parent: int | None = None) -> str:
        """
        AHU-style canonical form for a rooted unlabeled tree.
        """
        child_codes = []
        for v in self.adj[root]:
            if v == parent:
                continue
            child_codes.append(self._rooted_canonical_form(v, root))
        child_codes.sort()
        return "(" + "".join(child_codes) + ")"

    def canonical_shape_code(self) -> str:
        """
        Canonical encoding for the unrooted unlabeled tree shape.
        """
        centers = self._tree_centers()

        if len(centers) == 1:
            return self._rooted_canonical_form(centers[0], None)

        if len(centers) == 2:
            c1, c2 = centers
            code1 = self._rooted_canonical_form(c1, c2)
            code2 = self._rooted_canonical_form(c2, c1)
            if code1 < code2:
                return "(" + code1 + code2 + ")"
            return "(" + code2 + code1 + ")"

        codes = [self._rooted_canonical_form(c, None) for c in centers]
        return min(codes)


def initial_shapes(n_leaves: int) -> list[ShapeTree]:
    """
    Return the list of shapes for a given number of leaves n_leaves (>= 3).
    """
    if n_leaves < 3:
        raise ValueError("n_leaves must be at least 3.")

    shapes = [ShapeTree({0: {3}, 1: {3}, 2: {3}, 3: {0, 1, 2}})]

    for _ in range(4, n_leaves + 1):
        shapes = extend_shapes_by_one_leaf(shapes)

    return shapes


# ======================================================================
# Distance matrix / spectrum utilities
# ======================================================================

def _bfs_distances_from_adjacency(adj: dict[int, set[int]], start: int) -> dict[int, int]:
    """
    BFS distances from 'start' to all nodes in a tree represented by adjacency.
    """
    dist = {start: 0}
    q = deque([start])

    while q:
        u = q.popleft()
        du = dist[u]
        for v in adj[u]:
            if v not in dist:
                dist[v] = du + 1
                q.append(v)

    return dist


def leaf_distance_matrix_from_shape(shape: ShapeTree, n_leaves: int) -> np.ndarray:
    """
    Compute the n_leaves x n_leaves matrix M of leaf-to-leaf distances directly
    from the unlabeled shape by using the sorted leaves as an arbitrary labeling.
    """
    adj = shape.adj
    leaves = sorted(u for u, nbrs in adj.items() if len(nbrs) == 1)

    if len(leaves) != n_leaves:
        raise ValueError("Shape does not have the expected number of leaves.")

    M = np.zeros((n_leaves, n_leaves), dtype=np.int16)

    for i, leaf in enumerate(leaves):
        distances = _bfs_distances_from_adjacency(adj, leaf)
        for j, other in enumerate(leaves):
            M[i, j] = distances[other]

    return M


def distance_histogram_key(M: np.ndarray, n_leaves: int, max_possible_dist: int) -> tuple[int, ...]:
    """
    Histogram of off-diagonal leaf-leaf distances.
    """
    counts = [0] * (max_possible_dist + 1)
    for i in range(n_leaves):
        row = M[i]
        for j in range(i + 1, n_leaves):
            counts[int(row[j])] += 1
    return tuple(counts)


def eigenvalues_equal(
    evals1: np.ndarray,
    evals2: np.ndarray,
    atol: float = 1e-8,
    rtol: float = 1e-8,
) -> bool:
    """
    Compare two eigenvalue arrays up to numerical tolerance.
    """
    a = np.sort(np.asarray(evals1, dtype=float))
    b = np.sort(np.asarray(evals2, dtype=float))
    if a.shape != b.shape:
        return False
    return np.allclose(a, b, atol=atol, rtol=rtol)


def spectrum_from_distance_matrix(M: np.ndarray) -> np.ndarray:
    """
    Given a leaf-leaf distance matrix M, construct A = K - I with
    K_ij = 2^{-M_ij}, and return the sorted eigenvalues of A.
    """
    n = M.shape[0]
    K = np.power(2.0, -M.astype(float))
    A = K - np.eye(n)
    vals = np.linalg.eigvalsh(A)
    return np.sort(vals)


def A_from_distance_matrix(M: np.ndarray) -> np.ndarray:
    """
    Given a leaf-leaf distance matrix M, construct A = K - I with K_ij = 2^{-M_ij}.
    """
    n = M.shape[0]
    K = np.power(2.0, -M.astype(float))
    return K - np.eye(n)


# ======================================================================
# Worker functions for multiprocessing
# ======================================================================

def _extend_one_shape_worker(shape: ShapeTree) -> list[tuple[str, dict[int, set[int]]]]:
    """
    For one input shape, generate all one-leaf extensions and return
    (canonical_code, adjacency) pairs.
    """
    out: list[tuple[str, dict[int, set[int]]]] = []
    for edge in shape.edges():
        cand = shape.add_leaf_on_edge(edge)
        out.append((cand.canonical_shape_code(), cand.adj))
    return out


def _shape_matrix_hist_worker(task: tuple[int, ShapeTree, int, int]) -> tuple[int, np.ndarray, tuple[int, ...]]:
    """
    Worker to compute:
    - leaf distance matrix M
    - histogram key
    """
    idx, shape, n_leaves, max_possible_dist = task
    M = leaf_distance_matrix_from_shape(shape, n_leaves)
    hist_key = distance_histogram_key(M, n_leaves, max_possible_dist)
    return idx, M, hist_key


def _spectrum_worker(task: tuple[int, np.ndarray]) -> tuple[int, np.ndarray]:
    """
    Worker to compute the spectrum from a distance matrix.
    """
    idx, M = task
    return idx, spectrum_from_distance_matrix(M)


def _paircheck_worker(task: tuple[list[tuple[int, np.ndarray]], float, float]) -> list[tuple[int, int]]:
    """
    Worker to confirm cospectrality inside one quantized spectrum group.
    """
    entries, atol, rtol = task
    out: list[tuple[int, int]] = []

    for a in range(len(entries)):
        i, spec_i = entries[a]
        for b in range(a + 1, len(entries)):
            j, spec_j = entries[b]
            ii, jj = (i, j) if i < j else (j, i)
            if eigenvalues_equal(spec_i, spec_j, atol=atol, rtol=rtol):
                out.append((ii, jj))

    return out


# ======================================================================
# Parallel-capable shape extension
# ======================================================================

def extend_shapes_by_one_leaf(
    shapes: list[ShapeTree],
    executor: ProcessPoolExecutor | None = None,
    chunksize: int = 1,
    *,
    progress: bool = True,
    progress_every: int = 1000,
    progress_min_seconds: float = 2.0,
    progress_label: str | None = None,
) -> list[ShapeTree]:
    """
    Given shapes with n leaves, produce shapes with n+1 leaves by subdividing
    each edge and adding a leaf, deduplicating via canonical shape codes.

    If executor is provided, process shapes in parallel.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1.")

    new_shapes: list[ShapeTree] = []
    seen_codes: set[str] = set()

    label = progress_label or "shape-extension"
    prog = ProgressPrinter(
        label,
        len(shapes),
        enabled=progress,
        every=progress_every,
        min_seconds=progress_min_seconds,
    )

    if executor is None:
        generated_iter = map(_extend_one_shape_worker, shapes)
    else:
        generated_iter = executor.map(_extend_one_shape_worker, shapes, chunksize=chunksize)

    for generated in generated_iter:
        for code, adjacency in generated:
            if code not in seen_codes:
                seen_codes.add(code)
                new_shapes.append(ShapeTree(adjacency))
        prog.update()

    prog.finish()
    return new_shapes


# ======================================================================
# Main analysis for a fixed n and given shapes
# ======================================================================

def analyze_cospectral_for_n(
    n_leaves: int,
    shapes: list[ShapeTree],
    counts_filename: str | Path | None = None,
    matrices_filename: str | Path | None = None,
    atol: float = 1e-8,
    rtol: float = 1e-8,
    analysis_executor: ProcessPoolExecutor | None = None,
    analysis_chunksize: int = 1,
    spectrum_executor: ProcessPoolExecutor | None = None,
    spectrum_chunksize: int = 1,
    paircheck_executor: ProcessPoolExecutor | None = None,
    paircheck_chunksize: int = 1,
    *,
    progress: bool = True,
    progress_every: int = 1000,
    progress_min_seconds: float = 2.0,
) -> None:
    """
    For a fixed n and its list of shapes:
    - Compute leaf distance matrices M for all shapes.
    - Group shapes by distance histogram.
    - Within each histogram group, compute eigenvalues lazily, group by
      quantized spectra, and confirm cospectral pairs.
    - Durably append the representative matrices block first (if any),
      then append the counts row last.

    Writing the counts row last makes the counts file a reliable indicator
    that processing for this n completed successfully.
    """
    if analysis_chunksize < 1:
        raise ValueError("analysis_chunksize must be at least 1.")
    if spectrum_chunksize < 1:
        raise ValueError("spectrum_chunksize must be at least 1.")
    if paircheck_chunksize < 1:
        raise ValueError("paircheck_chunksize must be at least 1.")

    num_shapes = len(shapes)

    print(f"Number of leaves n = {n_leaves}")
    print(f"Number of distinct unlabeled shapes   : {num_shapes}")

    max_possible_dist = 2 * (n_leaves - 1)

    # ------------------------------------------------------------------
    # First stage: compute M and histogram key for every shape
    # ------------------------------------------------------------------
    M_mats: list[np.ndarray | None] = [None] * num_shapes
    dist_groups: dict[tuple[int, ...], list[int]] = {}

    tasks = ((idx, shape, n_leaves, max_possible_dist) for idx, shape in enumerate(shapes))

    analysis_prog = ProgressPrinter(
        f"n={n_leaves} matrix+hist",
        num_shapes,
        enabled=progress,
        every=progress_every,
        min_seconds=progress_min_seconds,
    )

    if analysis_executor is None:
        results_iter = map(_shape_matrix_hist_worker, tasks)
    else:
        results_iter = analysis_executor.map(
            _shape_matrix_hist_worker,
            tasks,
            chunksize=analysis_chunksize,
        )

    for idx, M, hist_key in results_iter:
        M_mats[idx] = M
        dist_groups.setdefault(hist_key, []).append(idx)
        analysis_prog.update()

    analysis_prog.finish()

    # Typing cleanup
    M_mats = [M for M in M_mats]  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Identify shapes that need spectra
    # ------------------------------------------------------------------
    candidate_idxs: list[int] = []
    for group_idxs in dist_groups.values():
        if len(group_idxs) >= 2:
            candidate_idxs.extend(group_idxs)

    candidate_idxs = sorted(set(candidate_idxs))

    print(f"Shapes requiring spectrum computation : {len(candidate_idxs)}")

    # ------------------------------------------------------------------
    # Second stage: compute spectra only for candidate shapes
    # ------------------------------------------------------------------
    quant_step = max(atol, 1e-15)
    spectra_cache: dict[int, np.ndarray] = {}

    spectrum_tasks = ((idx, M_mats[idx]) for idx in candidate_idxs)

    spectrum_prog = ProgressPrinter(
        f"n={n_leaves} spectra",
        len(candidate_idxs),
        enabled=progress,
        every=progress_every,
        min_seconds=progress_min_seconds,
    )

    if spectrum_executor is None:
        spectrum_results_iter = map(_spectrum_worker, spectrum_tasks)
    else:
        spectrum_results_iter = spectrum_executor.map(
            _spectrum_worker,
            spectrum_tasks,
            chunksize=spectrum_chunksize,
        )

    for idx, spec in spectrum_results_iter:
        spectra_cache[idx] = spec
        spectrum_prog.update()

    spectrum_prog.finish()

    # ------------------------------------------------------------------
    # Third stage: group by quantized spectrum inside each histogram class
    # ------------------------------------------------------------------
    spec_groups_to_confirm: list[list[tuple[int, np.ndarray]]] = []

    for group_idxs in dist_groups.values():
        if len(group_idxs) < 2:
            continue

        spec_groups: dict[tuple[int, ...], list[tuple[int, np.ndarray]]] = {}

        for idx in group_idxs:
            spec = spectra_cache[idx]
            spec_key = tuple(np.round(spec / quant_step).astype(int))
            spec_groups.setdefault(spec_key, []).append((idx, spec))

        for entries in spec_groups.values():
            if len(entries) >= 2:
                spec_groups_to_confirm.append(entries)

    print(f"Quantized spectrum groups to confirm  : {len(spec_groups_to_confirm)}")

    # ------------------------------------------------------------------
    # Fourth stage: exact pair confirmation
    # ------------------------------------------------------------------
    cospectral_pairs_set: set[tuple[int, int]] = set()
    pair_tasks = ((entries, atol, rtol) for entries in spec_groups_to_confirm)

    pair_prog = ProgressPrinter(
        f"n={n_leaves} pair-check",
        len(spec_groups_to_confirm),
        enabled=progress,
        every=max(1, min(progress_every, 100)),
        min_seconds=progress_min_seconds,
    )

    if paircheck_executor is None:
        pair_results_iter = map(_paircheck_worker, pair_tasks)
    else:
        pair_results_iter = paircheck_executor.map(
            _paircheck_worker,
            pair_tasks,
            chunksize=paircheck_chunksize,
        )

    for pairs in pair_results_iter:
        for pair in pairs:
            cospectral_pairs_set.add(pair)
        pair_prog.update()

    pair_prog.finish()

    cospectral_pairs = sorted(cospectral_pairs_set)
    num_pairs = len(cospectral_pairs)

    shapes_in_cospectral = set()
    for i, j in cospectral_pairs:
        shapes_in_cospectral.add(i)
        shapes_in_cospectral.add(j)
    num_shapes_in_cospectral = len(shapes_in_cospectral)

    print(f"Number of cospectral shape pairs      : {num_pairs}")
    print(f"Number of shapes in cospectral classes: {num_shapes_in_cospectral}")
    print()

    if num_pairs > 0:
        print(
            f"Found {num_pairs} cospectral pairs of distinct shapes "
            f"(with A = K - I, K_ij = 2^(-M_ij))."
        )
        print("Cospectral shape index pairs:")
        for i, j in cospectral_pairs:
            print(f"  ({i}, {j})")
        print()

        i0, j0 = cospectral_pairs[0]
        Ai0 = A_from_distance_matrix(M_mats[i0])
        Aj0 = A_from_distance_matrix(M_mats[j0])
        spec0 = spectra_cache[i0]

        if matrices_filename is not None:
            block = []
            block.append(
                f"===== n = {n_leaves}, {num_pairs} cospectral pairs "
                f"(showing one representative pair) =====\n\n"
            )
            block.append(f"Representative pair: shapes ({i0}, {j0})\n")
            block.append("Matrix A_i:\n")
            block.append(np.array2string(Ai0, precision=12) + "\n\n")
            block.append("Matrix A_j:\n")
            block.append(np.array2string(Aj0, precision=12) + "\n\n")
            block.append("Common eigenvalues of A_i and A_j:\n")
            block.append(np.array2string(spec0, precision=12) + "\n\n\n")

            append_text_durably(matrices_filename, "".join(block))

        print(f"Example cospectral pair: ({i0}, {j0})")
        print("Matrix A_i:")
        print(np.array2string(Ai0, precision=12))
        print()
        print("Matrix A_j:")
        print(np.array2string(Aj0, precision=12))
        print()
        print("Common eigenvalues of A_i and A_j:")
        print(np.array2string(spec0, precision=12))
        print()
    else:
        print("No cospectral shapes found (with A = K - I, K_ij = 2^(-M_ij)).")
        print()

    # Write the counts row LAST so it marks successful completion of n
    if counts_filename is not None:
        append_text_durably(
            counts_filename,
            f"{n_leaves}\t{num_pairs}\t{num_shapes}\n",
        )


# ======================================================================
# Executor helper
# ======================================================================

def maybe_make_executor(
    max_workers: int,
    mp_context: mp.context.BaseContext | None,
) -> ProcessPoolExecutor | None:
    """
    Return a ProcessPoolExecutor if max_workers > 1, else None.
    """
    if max_workers <= 1:
        return None
    return ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context)


# ======================================================================
# Main
# ======================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        parents=[_preparser],
        description=(
            "Generate all unrooted binary tree shapes on n leaves, assign "
            "arbitrary leaf labels, compute eigenvalues of A = K - I with "
            "K_ij = 2^{-M_ij}, and report cospectral counts for each "
            "n in [start, n_end]. Output files are updated durably after "
            "each completed n, and existing runs are resumed automatically."
        ),
    )

    parser.add_argument(
        "n_end",
        type=int,
        help="Ending number of leaves (inclusive).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=3,
        help="Starting number of leaves (inclusive, default: 3).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-8,
        help="Absolute tolerance for eigenvalue comparison (default: 1e-8).",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-8,
        help="Relative tolerance for eigenvalue comparison (default: 1e-8).",
    )
    parser.add_argument(
        "--counts-file",
        default="out/cospectral_pair_counts_pldm.txt",
        help="Output file for counts (default: out/cospectral_pair_counts_pldm.txt).",
    )
    parser.add_argument(
        "--matrices-file",
        default="out/cospectral_matrices_pldm.txt",
        help="Output file for representative pairs (default: out/cospectral_matrices_pldm.txt).",
    )

    # Process-based parallelism parameters (default: single-process)
    parser.add_argument(
        "--shape-gen-workers",
        type=int,
        default=1,
        help="Workers for shape extension generation (default: 1).",
    )
    parser.add_argument(
        "--analysis-workers",
        type=int,
        default=1,
        help="Workers for distance-matrix and histogram computation (default: 1).",
    )
    parser.add_argument(
        "--spectrum-workers",
        type=int,
        default=1,
        help="Workers for spectrum computation (default: 1).",
    )
    parser.add_argument(
        "--paircheck-workers",
        type=int,
        default=1,
        help="Workers for exact pair confirmation (default: 1).",
    )

    # Optional parallel scheduling parameters
    parser.add_argument(
        "--shape-gen-chunksize",
        type=int,
        default=1,
        help="Chunksize for shape generation tasks (default: 1).",
    )
    parser.add_argument(
        "--analysis-chunksize",
        type=int,
        default=1,
        help="Chunksize for analysis tasks (default: 1).",
    )
    parser.add_argument(
        "--spectrum-chunksize",
        type=int,
        default=1,
        help="Chunksize for spectrum tasks (default: 1).",
    )
    parser.add_argument(
        "--paircheck-chunksize",
        type=int,
        default=1,
        help="Chunksize for pair-check tasks (default: 1).",
    )

    parser.add_argument(
        "--mp-start-method",
        choices=mp.get_all_start_methods(),
        default=None,
        help="Optional multiprocessing start method. Default: platform default.",
    )

    # Progress parameters
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress printing.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Try to print progress every this many completed tasks (default: 1000).",
    )
    parser.add_argument(
        "--progress-min-seconds",
        type=float,
        default=2.0,
        help="Minimum seconds between progress prints for a stage (default: 2.0).",
    )

    args = parser.parse_args()

    if args.start < 3:
        parser.error("--start must be at least 3.")
    if args.n_end < args.start:
        parser.error("n_end must be >= start.")

    for name in (
        "shape_gen_workers",
        "analysis_workers",
        "spectrum_workers",
        "paircheck_workers",
        "shape_gen_chunksize",
        "analysis_chunksize",
        "spectrum_chunksize",
        "paircheck_chunksize",
        "omp_num_threads",
        "openblas_num_threads",
        "mkl_num_threads",
        "numexpr_num_threads",
        "veclib_max_threads",
        "blis_num_threads",
        "progress_every",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1.")

    if args.progress_min_seconds < 0:
        parser.error("--progress-min-seconds must be nonnegative.")

    progress_enabled = not args.no_progress

    ensure_file_has_header(
        args.counts_file,
        "# n\tcospectral_pairs\ttotal_shapes\n",
    )
    ensure_file_has_header(
        args.matrices_file,
        "# Representative cospectral matrix pairs for unrooted binary tree shapes\n\n",
    )

    completed_n = read_completed_n_values(args.counts_file)
    target_n_values = list(range(args.start, args.n_end + 1))
    missing_n_values = [n for n in target_n_values if n not in completed_n]

    if not missing_n_values:
        print("All requested n values are already present in the counts file.")
        print(f"Counts file   : {args.counts_file}")
        print(f"Matrices file : {args.matrices_file}")
        return

    print(f"Already completed n values found in counts file: {sorted(completed_n)}")
    print(f"Will process n values: {missing_n_values}")
    print()

    mp_context = None
    if args.mp_start_method is not None:
        mp_context = mp.get_context(args.mp_start_method)

    try:
        with maybe_make_executor(args.shape_gen_workers, mp_context) as shape_gen_executor, \
             maybe_make_executor(args.analysis_workers, mp_context) as analysis_executor, \
             maybe_make_executor(args.spectrum_workers, mp_context) as spectrum_executor, \
             maybe_make_executor(args.paircheck_workers, mp_context) as paircheck_executor:

            # Shapes must still be built sequentially in n, but each extension step
            # can itself be parallelized.
            shapes = initial_shapes(args.start)

            for n_leaves in range(args.start, args.n_end + 1):
                if n_leaves > args.start:
                    print(f"Extending shapes from n = {n_leaves - 1} to n = {n_leaves}")
                    shapes = extend_shapes_by_one_leaf(
                        shapes,
                        executor=shape_gen_executor,
                        chunksize=args.shape_gen_chunksize,
                        progress=progress_enabled,
                        progress_every=args.progress_every,
                        progress_min_seconds=args.progress_min_seconds,
                        progress_label=f"extend to n={n_leaves}",
                    )
                    print(f"Done extending to n = {n_leaves}; shapes = {len(shapes)}")
                    print()

                if n_leaves in completed_n:
                    print(f"Skipping n = {n_leaves} (already completed)")
                    print()
                    continue

                analyze_cospectral_for_n(
                    n_leaves,
                    shapes,
                    counts_filename=args.counts_file,
                    matrices_filename=args.matrices_file,
                    atol=args.atol,
                    rtol=args.rtol,
                    analysis_executor=analysis_executor,
                    analysis_chunksize=args.analysis_chunksize,
                    spectrum_executor=spectrum_executor,
                    spectrum_chunksize=args.spectrum_chunksize,
                    paircheck_executor=paircheck_executor,
                    paircheck_chunksize=args.paircheck_chunksize,
                    progress=progress_enabled,
                    progress_every=args.progress_every,
                    progress_min_seconds=args.progress_min_seconds,
                )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        print("All n values already written to the counts file are fully completed.")

    print(f"Cospectral pair counts written to: {args.counts_file}")
    print(f"Cospectral matrices written to   : {args.matrices_file}")


if __name__ == "__main__":
    main()