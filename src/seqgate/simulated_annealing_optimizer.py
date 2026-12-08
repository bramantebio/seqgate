"""Deterministic simulated annealing optimizer for high-fidelity Golden Gate overhang sets."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from seqgate.annealing_data import get_annealing_matrix
from seqgate.overhang_selector import OverhangCandidate, OverhangsSelector
from seqgate.utils.biotools import gc_content, get_distinct_overhangs, is_palindromic, memo_reverse_complement
from seqgate.utils.data_utils import calculate_set_fidelity, standardize_overhang

logger = logging.getLogger(__name__)


class _FastFidelityScorer:
    """Array-backed evaluator matching :func:`calculate_set_fidelity` bit-for-bit."""

    def __init__(self, matrix: pd.DataFrame) -> None:
        labels = [str(oh) for oh in matrix.index]
        self.oh_to_idx: dict[str, int] = {oh: i for i, oh in enumerate(labels)}
        self.rc_idx: list[int] = [self.oh_to_idx[memo_reverse_complement(oh)] for oh in labels]
        self.values = matrix.loc[labels, labels].to_numpy(dtype=np.float64)

    def score_indices(self, indices: Sequence[int]) -> float:
        """Compute exact orientation-invariant multiset junction fidelity for ``indices``."""
        if not indices:
            return 1.0
        pool: list[int] = []
        for idx in indices:
            pool.append(idx)
            pool.append(self.rc_idx[idx])
        pool_arr = np.asarray(pool, dtype=np.intp)
        fidelity = 1.0
        for idx in indices:
            rc = self.rc_idx[idx]
            correct = float(self.values[idx, rc] + self.values[rc, idx])
            total = float(self.values[idx, pool_arr].sum() + self.values[rc, pool_arr].sum())
            prob = correct / total if total > 0.0 else 0.0
            fidelity *= prob
        return fidelity

    def score_overhangs(self, overhangs: Sequence[str]) -> float:
        return self.score_indices([self.oh_to_idx[oh] for oh in overhangs])


class SimulatedAnnealingOptimizer:
    """Simulated Annealing optimizer for selecting high-fidelity overhang sets.

    Uses an isolated :class:`numpy.random.Generator` seeded with ``random_seed`` and sorted
    candidate lists so repeated runs with the same seed are completely deterministic.
    """

    def __init__(
        self,
        selector: OverhangsSelector,
        initial_temperature: float = 1.0,
        iterations: int = 10000,
        calibration_moves: int = 1000,
        target_acceptance_rate: float = 0.05,
        random_seed: int | None = None,
    ) -> None:
        self.selector = selector
        self.initial_temperature = initial_temperature
        self.iterations = iterations
        self.calibration_moves = calibration_moves
        self.target_acceptance_rate = target_acceptance_rate
        self.random_seed = random_seed

        self.rng: np.random.Generator = np.random.default_rng(random_seed)

        self.temperature: float = initial_temperature
        self.annealing_data: pd.DataFrame = pd.DataFrame()
        self.intervals: list[tuple[int, int]] = []
        self.sets_list: list[dict[str, OverhangCandidate]] = []
        self.external_overhangs: list[str] = []
        self.set_size: int = 0
        self.initial_set: list[OverhangCandidate] = []
        self.current_set: list[OverhangCandidate] = []
        self.best_set: list[OverhangCandidate] = []
        self.best_fidelity: float = 0.0
        self.current_fidelity: float = 0.0
        self.fidelity_trajectory: list[float] = []
        self._scorer: _FastFidelityScorer | None = None
        self._mutable_indices: list[int] = []
        self.reverse_complement_cache: dict[str, str] = {}

    def _initialize_optimizer(self) -> None:
        """Initialize optimizer attributes from the selector."""
        if not self.selector.intervals or not self.selector.sets_list or not self.selector.solution:
            raise ValueError("Selector must have intervals, sets_list, and solution defined before optimization.")

        self.annealing_data = self.selector.annealing_data
        self.intervals = list(self.selector.intervals)
        self.sets_list = self.selector.sets_list
        self.external_overhangs = sorted(self.selector.external_overhangs)
        self.initial_set = list(self.selector.solution)
        self.current_set = list(self.initial_set)
        self.set_size = len(self.initial_set)
        self._scorer = _FastFidelityScorer(self.annealing_data)
        self._mutable_indices = [idx for idx, s in enumerate(self.sets_list) if len(s) > 1]
        self._initialize_sets_and_fidelities()

    def _evaluate_candidate_set(self, candidate_set: Sequence[OverhangCandidate]) -> float:
        seqs = [str(o["sequence"]).upper() for o in candidate_set]
        if self.external_overhangs:
            seqs = [*seqs, *self.external_overhangs]
        assert self._scorer is not None
        return self._scorer.score_overhangs(seqs)

    def _initialize_sets_and_fidelities(self) -> None:
        self.best_set = list(self.current_set)
        self.best_fidelity = self._evaluate_candidate_set(self.best_set)
        self.current_fidelity = self.best_fidelity
        self.fidelity_trajectory = [self.best_fidelity]
        logger.debug("Initial fidelity: %.6f", self.best_fidelity)

    def memo_reverse_complement_cached(self, sequence: str) -> str:
        """Return cached reverse complement of ``sequence``."""
        upper = sequence.upper()
        cached = self.reverse_complement_cache.get(upper)
        if cached is None:
            cached = memo_reverse_complement(upper)
            self.reverse_complement_cache[upper] = cached
        return cached

    def _valid_replacements(
        self,
        candidate_set: Sequence[OverhangCandidate],
        interval_index: int,
    ) -> list[OverhangCandidate]:
        """Return deterministically sorted valid replacement entries for ``interval_index``."""
        current_seq = str(candidate_set[interval_index]["sequence"]).upper()
        used_sequences: set[str] = set()
        for idx, oh in enumerate(candidate_set):
            if idx != interval_index:
                seq = str(oh["sequence"]).upper()
                used_sequences.add(seq)
                used_sequences.add(self.memo_reverse_complement_cached(seq))
        for ext in self.external_overhangs:
            used_sequences.add(ext)
            used_sequences.add(self.memo_reverse_complement_cached(ext))

        replacements: list[tuple[str, OverhangCandidate]] = []
        for std_key in sorted(self.sets_list[interval_index]):
            entry = self.sets_list[interval_index][std_key]
            seq = str(entry["sequence"]).upper()
            if seq == current_seq:
                continue
            if is_palindromic(seq):
                continue
            if seq in used_sequences or self.memo_reverse_complement_cached(seq) in used_sequences:
                continue
            replacements.append((seq, entry))

        replacements.sort(key=lambda item: item[0])
        return [entry for _, entry in replacements]

    def calibrate_temperature(self) -> None:
        """Calibrate initial temperature to achieve ``target_acceptance_rate`` for unfavorable moves."""
        if not self._mutable_indices:
            self.temperature = 1e-6
            return

        delta_e_list: list[float] = []
        current_set = list(self.current_set)
        current_fidelity = self._evaluate_candidate_set(current_set)

        for _ in range(self.calibration_moves):
            interval_index = int(self._mutable_indices[int(self.rng.integers(0, len(self._mutable_indices)))])
            valid_entries = self._valid_replacements(current_set, interval_index)
            if not valid_entries:
                continue

            chosen_entry = valid_entries[int(self.rng.integers(0, len(valid_entries)))]
            candidate_set = list(current_set)
            candidate_set[interval_index] = chosen_entry
            candidate_fidelity = self._evaluate_candidate_set(candidate_set)

            delta = candidate_fidelity - current_fidelity
            if delta < 0.0:
                delta_e_list.append(-delta)

        if delta_e_list:
            average_delta_e = float(np.mean(delta_e_list))
            self.temperature = -average_delta_e / float(np.log(self.target_acceptance_rate))
            total_unfavorable = len(delta_e_list)
            for _ in range(10):
                accepted_unfavorable = sum(
                    float(self.rng.random()) < float(np.exp(-delta_e / max(self.temperature, 1e-12)))
                    for delta_e in delta_e_list
                )
                acceptance_rate = accepted_unfavorable / total_unfavorable
                if abs(acceptance_rate - self.target_acceptance_rate) < 0.01:
                    break
                if acceptance_rate > 0.0:
                    self.temperature *= self.target_acceptance_rate / acceptance_rate
                else:
                    self.temperature *= 2.0
        else:
            self.temperature = self.initial_temperature

        self.temperature = max(float(self.temperature), 1e-6)

    def optimize(self) -> tuple[list[OverhangCandidate], float]:
        """Run simulated annealing and return ``(best_set, best_fidelity)``."""
        self.rng = np.random.default_rng(self.random_seed)
        self._initialize_optimizer()
        self.calibrate_temperature()

        if not self._mutable_indices or self.iterations <= 0:
            return list(self.best_set), self.best_fidelity

        start_temp = self.temperature
        end_temp = max(start_temp * 0.01, 1e-6)
        cooling_ratio = (end_temp / start_temp) ** (1.0 / max(self.iterations, 1))
        temp = start_temp

        processed_iterations = 0
        consecutive_skips = 0
        max_consecutive_skips = max(len(self._mutable_indices) * 10, 50)

        while processed_iterations < self.iterations:
            interval_index = int(self._mutable_indices[int(self.rng.integers(0, len(self._mutable_indices)))])
            valid_entries = self._valid_replacements(self.current_set, interval_index)
            if not valid_entries:
                consecutive_skips += 1
                if consecutive_skips >= max_consecutive_skips:
                    logger.debug("No valid replacement moves available; stopping early.")
                    break
                continue
            consecutive_skips = 0

            chosen_entry = valid_entries[int(self.rng.integers(0, len(valid_entries)))]
            candidate_set = list(self.current_set)
            candidate_set[interval_index] = chosen_entry

            candidate_fidelity = self._evaluate_candidate_set(candidate_set)
            delta = candidate_fidelity - self.current_fidelity

            if delta >= 0.0 or float(self.rng.random()) < float(np.exp(delta / temp)):
                self.current_set = candidate_set
                self.current_fidelity = candidate_fidelity
                if candidate_fidelity > self.best_fidelity:
                    self.best_set = list(candidate_set)
                    self.best_fidelity = candidate_fidelity

            self.fidelity_trajectory.append(self.best_fidelity)
            processed_iterations += 1
            temp = max(temp * cooling_ratio, 1e-6)

        self.temperature = temp
        return list(self.best_set), self.best_fidelity


def optimize_overhang_set(
    n_overhangs: int,
    *,
    enzyme: str = "BsaI",
    temperature: str = "37C",
    fixed_overhangs: Sequence[str] = (),
    forbidden_overhangs: Sequence[str] = (),
    gc_min: float = 0.0,
    gc_max: float = 1.0,
    iterations: int = 5000,
    calibration_moves: int = 500,
    target_acceptance_rate: float = 0.05,
    random_seed: int | None = None,
) -> tuple[list[str], float]:
    """Optimize a high-fidelity set of ``n_overhangs`` directly via simulated annealing.

    Works out-of-the-box with zero optional dependencies (no OR-Tools required) for both
    4-bp enzymes (BsaI, BsmBI, BbsI, Esp3I, T4) and 3-bp SapI.

    Parameters
    ----------
    n_overhangs : int
        Total number of overhangs to select (including ``fixed_overhangs``).
    enzyme : str
        Enzyme or condition key (e.g. ``"BsaI"``, ``"BsmBI"``, ``"BbsI"``, ``"Esp3I"``,
        ``"SapI"``, ``"01h"``, ``"18h"``).
    temperature : str
        Reaction temperature key (``"37C"`` or ``"25C"``).
    fixed_overhangs : Sequence[str]
        Mandatory overhangs strictly preserved in the returned set (in their provided orientation).
    forbidden_overhangs : Sequence[str]
        Overhangs (and their reverse complements) excluded from the candidate pool.
    gc_min, gc_max : float
        Allowed GC fraction bounds for newly selected overhangs.
    iterations : int
        Number of simulated annealing iterations.
    calibration_moves : int
        Number of random moves used to calibrate initial annealing temperature.
    target_acceptance_rate : float
        Initial acceptance rate for unfavorable moves during calibration.
    random_seed : int | None
        Seed for deterministic optimization.

    Returns
    -------
    tuple[list[str], float]
        ``(best_overhangs, best_fidelity)`` with all ``fixed_overhangs`` first, followed by
        the optimized overhangs, and their exact set fidelity under ``calculate_set_fidelity``.
    """
    if n_overhangs <= 0:
        raise ValueError(f"n_overhangs must be positive, got {n_overhangs}")

    matrix = get_annealing_matrix(enzyme=enzyme, temperature=temperature)
    oh_size = len(str(matrix.index[0]))

    fixed_list = [oh.upper() for oh in fixed_overhangs]
    if len(fixed_list) > n_overhangs:
        raise ValueError(f"fixed_overhangs ({len(fixed_list)}) exceeds n_overhangs ({n_overhangs}).")

    forbidden_set: set[str] = set()
    for oh in forbidden_overhangs:
        upper = oh.upper()
        forbidden_set.add(upper)
        forbidden_set.add(memo_reverse_complement(upper))

    fixed_canonical: set[str] = set()
    for oh in fixed_list:
        if len(oh) != oh_size:
            raise ValueError(f"Fixed overhang {oh!r} has length {len(oh)}, expected {oh_size} for {enzyme!r}.")
        if is_palindromic(oh):
            raise ValueError(f"Fixed overhang {oh!r} is palindromic and cannot be used.")
        if oh in forbidden_set:
            raise ValueError(f"Fixed overhang {oh!r} is also listed in forbidden_overhangs.")
        std = standardize_overhang(oh)
        if std in fixed_canonical:
            raise ValueError(f"Fixed overhangs contain duplicate or reverse-complement collision involving {oh!r}.")
        fixed_canonical.add(std)

    n_free = n_overhangs - len(fixed_list)
    if n_free == 0:
        exact_fid, _ = calculate_set_fidelity(matrix, fixed_list)
        return fixed_list, exact_fid

    pool = [
        oh
        for oh in get_distinct_overhangs(oh_size)
        if oh not in forbidden_set
        and standardize_overhang(oh) not in fixed_canonical
        and gc_min <= gc_content(oh) <= gc_max
    ]
    if len(pool) < n_free:
        raise ValueError(
            f"Only {len(pool)} candidate overhangs satisfy constraints, but {n_free} additional overhangs are required."
        )

    rng = np.random.default_rng(random_seed)
    scorer = _FastFidelityScorer(matrix)

    fixed_indices = [scorer.oh_to_idx[oh] for oh in fixed_list]
    pool_indices = [scorer.oh_to_idx[oh] for oh in pool]
    idx_to_oh = {scorer.oh_to_idx[oh]: oh for oh in [*fixed_list, *pool]}

    # Start from a deterministic random subset of the pool.
    initial_perm = rng.permutation(len(pool_indices))
    chosen_free = [pool_indices[int(i)] for i in initial_perm[:n_free]]
    available = [pool_indices[int(i)] for i in initial_perm[n_free:]]

    current_indices = [*fixed_indices, *chosen_free]
    current_fidelity = scorer.score_indices(current_indices)
    best_indices = list(current_indices)
    best_fidelity = current_fidelity

    if not available or iterations <= 0:
        best_overhangs = [idx_to_oh[i] for i in best_indices]
        exact_fid, _ = calculate_set_fidelity(matrix, best_overhangs)
        return best_overhangs, exact_fid

    # Calibrate initial temperature.
    delta_e_list: list[float] = []
    n_fixed = len(fixed_indices)
    for _ in range(calibration_moves):
        slot = int(rng.integers(0, n_free))
        cand_pos = int(rng.integers(0, len(available)))
        trial = list(current_indices)
        trial[n_fixed + slot] = available[cand_pos]
        trial_fid = scorer.score_indices(trial)
        delta = trial_fid - current_fidelity
        if delta < 0.0:
            delta_e_list.append(-delta)

    if delta_e_list:
        avg_delta_e = float(np.mean(delta_e_list))
        start_temp = max(-avg_delta_e / float(np.log(target_acceptance_rate)), 1e-6)
    else:
        start_temp = 0.05

    end_temp = max(start_temp * 0.01, 1e-6)
    cooling_ratio = (end_temp / start_temp) ** (1.0 / max(iterations, 1))
    temp = start_temp

    for _ in range(iterations):
        slot = int(rng.integers(0, n_free))
        cand_pos = int(rng.integers(0, len(available)))
        old_idx = current_indices[n_fixed + slot]
        new_idx = available[cand_pos]

        current_indices[n_fixed + slot] = new_idx
        candidate_fidelity = scorer.score_indices(current_indices)
        delta = candidate_fidelity - current_fidelity

        if delta >= 0.0 or float(rng.random()) < float(np.exp(delta / temp)):
            available[cand_pos] = old_idx
            current_fidelity = candidate_fidelity
            if candidate_fidelity > best_fidelity:
                best_fidelity = candidate_fidelity
                best_indices = list(current_indices)
        else:
            current_indices[n_fixed + slot] = old_idx

        temp = max(temp * cooling_ratio, 1e-6)

    best_overhangs = [idx_to_oh[i] for i in best_indices]
    exact_fid, _ = calculate_set_fidelity(matrix, best_overhangs)
    return best_overhangs, exact_fid
