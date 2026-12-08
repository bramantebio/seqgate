"""Golden Gate overhang selector (derived in part from Edinburgh Genome Foundry goldenhinges).

Supports built-in backtracking, graph-clique search, and optional OR-Tools CP-SAT solving.
"""

from __future__ import annotations

import itertools as itt
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal, TypedDict

import pandas as pd

from seqgate.annealing_data import annealing_data as full_annealing_data
from seqgate.utils.biotools import (
    gc_content,
    get_distinct_overhangs,
    is_palindromic,
    list_overhangs,
    memo_reverse_complement,
    sequences_differences,
)
from seqgate.utils.clique_methods import find_compatible_overhangs
from seqgate.utils.data_utils import (
    calculate_set_fidelity,
    cross_annealings,
    relative_self_annealings,
)

logger = logging.getLogger(__name__)

try:
    from ortools.sat.python import cp_model

    ORTOOLS_AVAILABLE = True
except ImportError:
    cp_model = None
    ORTOOLS_AVAILABLE = False


class OverhangCandidate(TypedDict, total=False):
    """Metadata describing a candidate overhang within an interval or sequence."""

    sequence: str
    location: int
    position_score: int


SolverMode = Literal["auto", "backtrack", "cpsat"]


def _expand_forbidden_pairs(pairs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
    """Symmetrize and reverse-complement-expand forbidden overhang pairs across all strand orientations."""
    expanded: set[tuple[str, str]] = set()
    for raw_a, raw_b in pairs:
        a = raw_a.upper()
        b = raw_b.upper()
        a_rc = memo_reverse_complement(a)
        b_rc = memo_reverse_complement(b)
        for x in (a, a_rc):
            for y in (b, b_rc):
                expanded.add((x, y))
                expanded.add((y, x))
    return expanded


class OverhangsSelector:
    """Selector of compatible overhangs for Golden Gate assembly and related applications."""

    _full_annealing_data: dict[str, dict[str, pd.DataFrame]] | None = None

    @classmethod
    def load_annealing_data(cls) -> dict[str, dict[str, pd.DataFrame]]:
        """Load and cache the bundled empirical ligation fidelity datasets."""
        if cls._full_annealing_data is None:
            cls._full_annealing_data = full_annealing_data
        return cls._full_annealing_data

    def __init__(
        self,
        gc_min: float = 0.0,
        gc_max: float = 1.0,
        differences: int = 1,
        time_limit: float | None = None,
        weak_self_annealing_threshold: float = 0.4,
        high_cross_annealing_threshold: float = 0.05,
    ) -> None:
        self.gc_min = gc_min
        self.gc_max = gc_max
        self.differences = differences
        self.time_limit = time_limit
        self.weak_self_annealing_threshold = weak_self_annealing_threshold
        self.high_cross_annealing_threshold = high_cross_annealing_threshold

        self.load_annealing_data()

        # Attributes populated by initialize() and cut_*() methods
        self.overhangs_size: int = 4
        self.enzyme: str = "BsaI"
        self.temperature: str = "37C"
        self.annealing_data: pd.DataFrame = pd.DataFrame()
        self.distinct_overhangs: list[str] = []
        self.self_annealings: dict[str, float] = {}
        self.weak_self_annealing_overhangs: list[str] = []
        self.cross_annealing_data: dict[tuple[str, str], float] = {}
        self.high_cross_annealing_pairs: list[tuple[str, str]] = []
        self.forbidden_overhangs: set[str] = set()
        self.forbidden_pairs: set[tuple[str, str]] = set()
        self.external_overhangs: set[str] = set()
        self.all_overhangs: set[str] = set()
        self.standard_overhangs: set[str] = set()
        self.overhang_to_number: dict[str, int] = {}
        self.number_to_overhang: dict[int, str] = {}
        self._compatible_overhang_pairs_memo: list[tuple[int, int]] | None = None

        self._base_forbidden_overhangs: set[str] = set()
        self._base_forbidden_pairs: list[tuple[str, str]] = []
        self._possible_overhangs: set[str] | None = None
        self._strict_distinct_overhangs: bool = False

        self.sequence: str = ""
        self.sequences: list[str] = []
        self.overhangs_dict: dict[str, OverhangCandidate] = {}
        self.sets_list: list[dict[str, OverhangCandidate]] = []
        self.intervals: list[tuple[int, int]] = []
        self.solution: list[OverhangCandidate] = []
        self.selected_overhangs: list[str] = []
        self.fidelity: float = 0.0

        logger.debug(
            "Initialized OverhangsSelector with gc_min=%s, gc_max=%s, differences=%s",
            self.gc_min,
            self.gc_max,
            self.differences,
        )

    def initialize(
        self,
        temperature: str = "37C",
        enzyme: str = "BsaI",
        overhangs_size: int | None = None,
        forbidden_overhangs: Sequence[str] | None = None,
        forbidden_pairs: Sequence[tuple[str, str]] | None = None,
        possible_overhangs: Sequence[str] | None = None,
        external_overhangs: Sequence[str] | None = None,
        strict_distinct_overhangs: bool = False,
    ) -> None:
        """Initialize the selector for a specific enzyme/condition and overhang constraints.

        If ``overhangs_size`` is omitted, it is inferred automatically from the selected
        enzyme's ligation matrix (``3`` for SapI, ``4`` for BsaI/BsmBI/BbsI/Esp3I/T4).
        When ``strict_distinct_overhangs=True``, only canonical non-palindromic sense-strand
        overhangs from ``self.distinct_overhangs`` (where ``oh < reverse_complement(oh)``)
        are permitted; palindromes and reverse-complement orientations are forbidden.
        """
        datasets = self.load_annealing_data()
        if temperature not in datasets:
            raise ValueError(f"Invalid temperature: {temperature!r}")
        if enzyme not in datasets[temperature]:
            raise ValueError(f"Invalid enzyme: {enzyme!r}")

        self.temperature = temperature
        self.enzyme = enzyme
        self.annealing_data = datasets[temperature][enzyme]

        matrix_oh_size = len(str(self.annealing_data.index[0]))
        if overhangs_size is None:
            self.overhangs_size = matrix_oh_size
        else:
            if overhangs_size != matrix_oh_size:
                raise ValueError(
                    f"overhangs_size={overhangs_size} does not match {enzyme!r} matrix overhang length {matrix_oh_size}"
                )
            self.overhangs_size = overhangs_size

        self.distinct_overhangs = get_distinct_overhangs(self.overhangs_size)
        self.all_overhangs = set(list_overhangs(self.overhangs_size))
        self.external_overhangs = {oh.upper() for oh in (external_overhangs or ())}

        self._base_forbidden_overhangs = {oh.upper() for oh in (forbidden_overhangs or ())}
        self._base_forbidden_pairs = [(a.upper(), b.upper()) for a, b in (forbidden_pairs or ())]
        self._possible_overhangs = {oh.upper() for oh in possible_overhangs} if possible_overhangs is not None else None
        self._strict_distinct_overhangs = strict_distinct_overhangs

        self.calculate_annealing_metrics()
        self._rebuild_constraints()

        logger.debug(
            "Initialized OverhangsSelector (%s/%s, %d-bp): %d standard overhangs, %d forbidden",
            self.enzyme,
            self.temperature,
            self.overhangs_size,
            len(self.standard_overhangs),
            len(self.forbidden_overhangs),
        )

    def _rebuild_constraints(self) -> None:
        """Rebuild forbidden overhangs, forbidden pairs, and precomputed standard overhangs."""
        self.forbidden_pairs = _expand_forbidden_pairs([*self._base_forbidden_pairs, *self.high_cross_annealing_pairs])

        forbidden: set[str] = set(self._base_forbidden_overhangs)
        forbidden.update(self.weak_self_annealing_overhangs)
        forbidden.update(memo_reverse_complement(o) for o in list(forbidden))

        if self._possible_overhangs is not None:
            if self._strict_distinct_overhangs:
                allowed_possible = self._possible_overhangs
            else:
                allowed_possible = self._possible_overhangs | {
                    memo_reverse_complement(o) for o in self._possible_overhangs
                }
            forbidden.update(o for o in self.all_overhangs if o not in allowed_possible)

        incompatible_with_external = {
            o1
            for o1 in self.all_overhangs
            for o2 in self.external_overhangs
            if (
                o1 == o2
                or memo_reverse_complement(o1) == o2
                or sequences_differences(o1, o2) < self.differences
                or sequences_differences(memo_reverse_complement(o1), o2) < self.differences
                or (o1, o2) in self.forbidden_pairs
            )
        }
        forbidden.update(incompatible_with_external)
        forbidden.update(memo_reverse_complement(o) for o in incompatible_with_external)

        if self._strict_distinct_overhangs:
            distinct_set = set(self.distinct_overhangs)
            forbidden.update(o for o in self.all_overhangs if o not in distinct_set)

        self.forbidden_overhangs = forbidden
        self._compatible_overhang_pairs_memo = None
        self._precompute_standard_overhangs()

    def calculate_annealing_metrics(self) -> None:
        """Calculate relative self-annealing and pairwise cross-annealing metrics."""
        self.self_annealings = relative_self_annealings(self.annealing_data)
        self.weak_self_annealing_overhangs = [
            overhang
            for overhang, self_annealing in self.self_annealings.items()
            if self_annealing < self.weak_self_annealing_threshold
        ]
        self.cross_annealing_data = cross_annealings(self.annealing_data)
        self.high_cross_annealing_pairs = [
            overhang_pair
            for overhang_pair, cross_annealing in self.cross_annealing_data.items()
            if cross_annealing > self.high_cross_annealing_threshold
        ]

    def update_annealing_thresholds(
        self,
        weak_self_annealing_threshold: float | None = None,
        high_cross_annealing_threshold: float | None = None,
    ) -> None:
        """Update annealing thresholds, recalculate metrics, and refresh allowed overhangs/pairs."""
        if weak_self_annealing_threshold is not None:
            self.weak_self_annealing_threshold = weak_self_annealing_threshold
        if high_cross_annealing_threshold is not None:
            self.high_cross_annealing_threshold = high_cross_annealing_threshold

        self.calculate_annealing_metrics()
        self._rebuild_constraints()

    def _precompute_standard_overhangs(self) -> None:
        """Precompute canonical non-palindromic allowed overhangs satisfying GC and difference rules."""
        self.standard_overhangs = set()
        self.overhang_to_number = {}
        self.number_to_overhang = {}

        for index, overhang in enumerate(sorted(self.all_overhangs)):
            reverse = memo_reverse_complement(overhang)
            reverse_allowed = self._strict_distinct_overhangs or (reverse not in self.forbidden_overhangs)
            if (
                not is_palindromic(overhang)
                and reverse not in self.standard_overhangs
                and self.gc_min <= gc_content(overhang) <= self.gc_max
                and sequences_differences(overhang, reverse) >= self.differences
                and overhang not in self.forbidden_overhangs
                and reverse_allowed
            ):
                self.standard_overhangs.add(overhang)
                self.overhang_to_number[overhang] = index
                self.number_to_overhang[index] = overhang

    def _standardize_overhang(self, overhang: str) -> str | None:
        """Return the canonical allowed overhang matching ``overhang`` (or its reverse complement unless strict)."""
        upper = overhang.upper()
        if upper in self.standard_overhangs:
            return upper
        if not self._strict_distinct_overhangs:
            reverse = memo_reverse_complement(upper)
            if reverse in self.standard_overhangs:
                return reverse
        return None

    def _compatible_overhangs_pairs(self, two_sided: bool = False) -> list[tuple[int, int]]:
        """Return all compatible canonical overhang index pairs."""
        if self._compatible_overhang_pairs_memo is None:
            compatible_pairs = [
                (self.overhang_to_number[o1], self.overhang_to_number[o2])
                for o1, o2 in itt.combinations(sorted(self.standard_overhangs), 2)
                if (
                    (o1, o2) not in self.forbidden_pairs
                    and sequences_differences(o1, o2) >= self.differences
                    and sequences_differences(o1, memo_reverse_complement(o2)) >= self.differences
                )
            ]
            self._compatible_overhang_pairs_memo = compatible_pairs

        result = self._compatible_overhang_pairs_memo.copy()
        if two_sided:
            result += [(o2, o1) for o1, o2 in self._compatible_overhang_pairs_memo]
        return result

    def _solve_backtrack(
        self,
        sets_list: Sequence[dict[str, OverhangCandidate]],
        optimize_score: bool,
    ) -> list[str] | None:
        """Pure-Python backtracking / branch-and-bound solver (requires no optional dependencies)."""
        n_vars = len(sets_list)
        all_diff_only = self.differences == 1 and not self.forbidden_pairs

        compat_adj: dict[int, set[int]] = {}
        if not all_diff_only:
            for a, b in self._compatible_overhangs_pairs(two_sided=True):
                compat_adj.setdefault(a, set()).add(b)

        # Build domains: list of (overhang_num, score) sorted by lowest position_score first.
        domains: list[list[tuple[int, int]]] = []
        for overhang_set in sets_list:
            entries: list[tuple[int, int]] = []
            for oh, meta in overhang_set.items():
                if oh not in self.overhang_to_number:
                    continue
                score = int(meta.get("position_score", 0)) if optimize_score else 0
                entries.append((self.overhang_to_number[oh], score))
            if not entries:
                return None
            entries.sort(key=lambda item: (item[1], item[0]))
            domains.append(entries)

        # Minimum-remaining-values (MRV) variable ordering for fast pruning.
        order = sorted(range(n_vars), key=lambda idx: (len(domains[idx]), idx))
        min_remaining_score = [0] * (n_vars + 1)
        if optimize_score:
            for pos in range(n_vars - 1, -1, -1):
                min_remaining_score[pos] = min_remaining_score[pos + 1] + domains[order[pos]][0][1]

        deadline = (time.monotonic() + self.time_limit) if self.time_limit is not None else None
        assignment: list[int] = [-1] * n_vars
        best_assignment: list[int] | None = None
        best_score: int | None = None
        chosen_nums: list[int] = []
        timed_out = False

        def search(pos: int, current_score: int) -> bool:
            nonlocal best_assignment, best_score, timed_out
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                return False
            if pos == n_vars:
                if not optimize_score:
                    best_assignment = assignment.copy()
                    return True
                if best_score is None or current_score < best_score:
                    best_score = current_score
                    best_assignment = assignment.copy()
                return False

            if optimize_score and best_score is not None and current_score + min_remaining_score[pos] >= best_score:
                return False

            var_idx = order[pos]
            for num, score in domains[var_idx]:
                if all_diff_only:
                    if num in chosen_nums:
                        continue
                else:
                    neighbors = compat_adj.get(num)
                    if neighbors is None or any(prev not in neighbors for prev in chosen_nums):
                        continue

                assignment[var_idx] = num
                chosen_nums.append(num)
                stop = search(pos + 1, current_score + score)
                chosen_nums.pop()
                assignment[var_idx] = -1
                if stop or timed_out:
                    return stop
            return False

        search(0, 0)
        if best_assignment is None:
            return None
        return [self.number_to_overhang[num] for num in best_assignment]

    def _solve_cpsat(
        self,
        sets_list: Sequence[dict[str, OverhangCandidate]],
        optimize_score: bool,
    ) -> list[str] | None:
        """OR-Tools CP-SAT solver (requires ``seqgate[cpsat]``)."""
        if not ORTOOLS_AVAILABLE or cp_model is None:
            raise ImportError("Install ortools (`pip install seqgate[cpsat]`) to use solver='cpsat'.")

        model = cp_model.CpModel()
        variables: list[Any] = []
        for idx, overhang_set in enumerate(sets_list):
            domain = [self.overhang_to_number[o] for o in overhang_set if o in self.overhang_to_number]
            if not domain:
                return None
            var = model.NewIntVarFromDomain(cp_model.Domain.FromValues(domain), f"overhang_{idx}")
            variables.append(var)

        if self.differences == 1 and not self.forbidden_pairs and len(variables) > 1:
            model.AddAllDifferent(variables)
        else:
            possible_pairs = self._compatible_overhangs_pairs(two_sided=True)
            for v1, v2 in itt.combinations(variables, 2):
                model.AddAllowedAssignments([v1, v2], possible_pairs)

        if optimize_score:
            position_score_vars: list[Any] = []
            for overhang_set, var in zip(sets_list, variables, strict=True):
                valid_items = [(o, o_data) for o, o_data in overhang_set.items() if o in self.overhang_to_number]
                max_score = max(int(o_data.get("position_score", 0)) for _, o_data in valid_items)
                score_var = model.NewIntVar(0, max_score, f"position_score_{var.Name()}")
                tuples = [
                    (self.overhang_to_number[o], int(o_data.get("position_score", 0))) for o, o_data in valid_items
                ]
                model.AddAllowedAssignments([var, score_var], tuples)
                position_score_vars.append(score_var)

            total_position_score = model.NewIntVar(
                0,
                sum(int(var.Proto().domain[-1]) for var in position_score_vars),
                "total_position_score",
            )
            model.Add(total_position_score == sum(position_score_vars))
            model.Minimize(total_position_score)

        solver = cp_model.CpSolver()
        if self.time_limit is not None:
            solver.parameters.max_time_in_seconds = self.time_limit

        status = solver.Solve(model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return [self.number_to_overhang[int(solver.Value(var))] for var in variables]
        return None

    def select_from_sets(
        self,
        sets_list: Sequence[dict[str, OverhangCandidate]],
        optimize_score: bool = True,
        solver: SolverMode = "auto",
    ) -> tuple[list[str], float] | None:
        """Find compatible overhangs, picking one from each provided set."""
        if not sets_list:
            logger.warning("No sets provided to select from.")
            return None

        if len(sets_list) == 1:
            valid = [o for o in sets_list[0] if o in self.overhang_to_number]
            if not valid:
                return None
            if optimize_score:
                selected = min(
                    valid,
                    key=lambda o: (int(sets_list[0][o].get("position_score", 0)), o),
                )
            else:
                selected = min(valid)
            fidelity, _ = calculate_set_fidelity(self.annealing_data, [selected])
            return [selected], fidelity

        if solver == "cpsat":
            selected_overhangs = self._solve_cpsat(sets_list, optimize_score=optimize_score)
        elif solver == "backtrack":
            selected_overhangs = self._solve_backtrack(sets_list, optimize_score=optimize_score)
        elif solver == "auto":
            if ORTOOLS_AVAILABLE:
                selected_overhangs = self._solve_cpsat(sets_list, optimize_score=optimize_score)
            else:
                selected_overhangs = self._solve_backtrack(sets_list, optimize_score=optimize_score)
        else:
            raise ValueError(f"Unknown solver mode {solver!r}; expected 'auto', 'backtrack', or 'cpsat'.")

        if selected_overhangs is None:
            return None
        fidelity, _ = calculate_set_fidelity(self.annealing_data, selected_overhangs)
        return selected_overhangs, fidelity

    def _list_overhangs_in_sequence(self, zone: tuple[int, int], sequence: str) -> Iterator[OverhangCandidate]:
        """Yield all subsequences of ``self.overhangs_size`` within ``zone``."""
        start, end = zone
        oh_size = self.overhangs_size
        upper_seq = sequence.upper()
        for i in range(start, end - oh_size + 1):
            yield {"sequence": upper_seq[i : i + oh_size], "location": i}

    def cut_sequence(
        self,
        sequence: str,
        intervals: Sequence[tuple[int, int]],
        include_extremities: bool = True,
        optimize_score: bool = True,
        solver: SolverMode = "auto",
    ) -> tuple[list[OverhangCandidate], float] | None:
        """Select compatible overhang cut locations, one in each interval."""
        resolved_intervals = list(intervals)
        if include_extremities:
            resolved_intervals = [
                (0, self.overhangs_size),
                *resolved_intervals,
                (len(sequence) - self.overhangs_size, len(sequence)),
            ]

        sets_list: list[dict[str, OverhangCandidate]] = []
        last_overhangs_dict: dict[str, OverhangCandidate] = {}
        for start, end in resolved_intervals:
            overhangs_dict: dict[str, OverhangCandidate] = {}
            middle_location = (start + end) // 2
            for candidate in self._list_overhangs_in_sequence(zone=(start, end), sequence=sequence):
                seq = candidate["sequence"]
                loc = candidate["location"]
                std_o = self._standardize_overhang(seq)
                if std_o is None:
                    continue
                position_score = abs(loc - middle_location)
                existing = overhangs_dict.get(std_o)
                if existing is None or position_score < existing["position_score"]:
                    overhangs_dict[std_o] = {
                        "sequence": seq,
                        "location": loc,
                        "position_score": position_score,
                    }
            if not overhangs_dict:
                logger.warning("No valid overhangs found in interval (%d, %d).", start, end)
                return None
            sets_list.append(overhangs_dict)
            last_overhangs_dict = overhangs_dict

        result = self.select_from_sets(sets_list=sets_list, optimize_score=optimize_score, solver=solver)
        if result is None:
            return None

        selected_overhangs, fidelity = result
        solution = [sets_list[idx][overhang] for idx, overhang in enumerate(selected_overhangs)]

        self.sequence = sequence
        self.overhangs_dict = last_overhangs_dict
        self.sets_list = sets_list
        self.intervals = resolved_intervals
        self.solution = solution
        self.selected_overhangs = selected_overhangs
        self.fidelity = fidelity
        return solution, fidelity

    def generate_overhangs_set(
        self,
        n_overhangs: int | None = None,
        mandatory_overhangs: Sequence[str] | None = None,
        start_at: int = 2,
        step: int = 2,
        n_cliques: int | None = None,
        solver: SolverMode = "auto",
    ) -> set[str] | None:
        """Generate a set of mutually compatible overhangs.

        All ``mandatory_overhangs`` are strictly validated (non-palindromic, not forbidden,
        no duplicate or reverse-complement collisions) and preserved in their requested
        strand orientation in the returned set.
        """
        mandatory_raw = [oh.upper() for oh in (mandatory_overhangs or ())]

        if n_overhangs is not None:
            if n_overhangs <= 0:
                raise ValueError(f"n_overhangs must be positive, got {n_overhangs}")
            if n_overhangs < len(mandatory_raw):
                raise ValueError(
                    f"n_overhangs ({n_overhangs}) cannot be smaller than "
                    f"len(mandatory_overhangs) ({len(mandatory_raw)})"
                )

        # Validate and standardize mandatory overhangs, keeping user strand orientation.
        std_to_user_mandatory: dict[str, str] = {}
        for oh in mandatory_raw:
            if len(oh) != self.overhangs_size:
                raise ValueError(f"Mandatory overhang {oh!r} has length {len(oh)}, expected {self.overhangs_size}")
            if is_palindromic(oh):
                raise ValueError(f"Mandatory overhang {oh!r} is palindromic and cannot be used.")
            std_oh = self._standardize_overhang(oh)
            if std_oh is None:
                return None
            if std_oh in std_to_user_mandatory:
                raise ValueError(
                    f"Mandatory overhangs {std_to_user_mandatory[std_oh]!r} and {oh!r} "
                    "are duplicates or reverse complements."
                )
            std_to_user_mandatory[std_oh] = oh

        if n_cliques is not None:
            if n_cliques <= 0:
                raise ValueError(f"n_cliques must be positive, got {n_cliques}")
            for oh1, oh2 in itt.combinations(mandatory_raw, 2):
                if (
                    (oh1, oh2) in self.forbidden_pairs
                    or sequences_differences(oh1, oh2) < self.differences
                    or sequences_differences(oh1, memo_reverse_complement(oh2)) < self.differences
                ):
                    return None

            forbidden_pairs = self.forbidden_pairs
            compat_conditions: list[Callable[[str, str], bool]] = [
                lambda e1, e2: e1 != e2 and e1 != memo_reverse_complement(e2),
            ]
            if forbidden_pairs:
                compat_conditions.append(lambda e1, e2: (e1, e2) not in forbidden_pairs)

            validity_conditions: list[Callable[[list[str]], bool]] = []
            if n_overhangs is not None:
                target_size = n_overhangs
                validity_conditions.append(lambda subset: len(subset) >= target_size)

            compatible = find_compatible_overhangs(
                overhangs_size=self.overhangs_size,
                mandatory_overhangs=mandatory_raw,
                forbidden_overhangs=self.forbidden_overhangs,
                min_gc_content=self.gc_min,
                max_gc_content=self.gc_max,
                min_overhangs_differences=self.differences,
                min_reverse_overhangs_differences=self.differences,
                elements_filters=[lambda e: not is_palindromic(e)],
                compatibility_conditions=compat_conditions,
                solution_validity_conditions=validity_conditions,
                n_solutions_considered=n_cliques,
                score="subset_size",
                progress_bar=False,
            )
            if not compatible:
                return None
            if n_overhangs is not None and len(compatible) > n_overhangs:
                mandatory_set = set(mandatory_raw)
                extras = sorted(
                    (oh for oh in compatible if oh not in mandatory_set),
                    key=lambda oh: (-self.self_annealings.get(oh, 0.0), oh),
                )
                return mandatory_set | set(extras[: n_overhangs - len(mandatory_set)])
            return set(compatible)

        if n_overhangs is None:
            target = max(start_at, 2, len(mandatory_raw) + 1)
            result: set[str] | None = None
            while True:
                solution = self.generate_overhangs_set(
                    n_overhangs=target,
                    mandatory_overhangs=mandatory_raw,
                    solver=solver,
                )
                if solution is None:
                    for n in range(target - 1, max(target - step, len(mandatory_raw) - 1, 0), -1):
                        temp_solution = self.generate_overhangs_set(
                            n_overhangs=n,
                            mandatory_overhangs=mandatory_raw,
                            solver=solver,
                        )
                        if temp_solution is not None:
                            result = temp_solution
                            break
                    break
                result = solution
                target += step
            return result

        standardized_mandatory = list(std_to_user_mandatory.keys())
        remaining_overhangs = sorted(self.standard_overhangs - set(standardized_mandatory))
        needed_additional = n_overhangs - len(standardized_mandatory)
        if len(remaining_overhangs) < needed_additional:
            return None

        mandatory_sets: list[dict[str, OverhangCandidate]] = [
            {std_oh: OverhangCandidate(sequence=std_to_user_mandatory[std_oh])} for std_oh in standardized_mandatory
        ]
        free_sets: list[dict[str, OverhangCandidate]] = [
            {o: OverhangCandidate(sequence=o) for o in remaining_overhangs} for _ in range(needed_additional)
        ]
        sets_list: list[dict[str, OverhangCandidate]] = [*mandatory_sets, *free_sets]

        selected = self.select_from_sets(sets_list=sets_list, optimize_score=False, solver=solver)
        if selected is None:
            return None

        selected_std = selected[0]
        return {std_to_user_mandatory.get(std_oh, std_oh) for std_oh in selected_std}

    def cut_sequences(
        self,
        sequences: Sequence[str],
        include_extremities: bool = False,
        optimize_score: bool = True,
        solver: SolverMode = "auto",
    ) -> tuple[list[OverhangCandidate], float] | None:
        """Select compatible overhangs from multiple sequences, one per sequence.

        When ``include_extremities=False`` (default), overhangs at the exact 5' and 3' ends
        (``location == 0`` and ``location == len(sequence) - overhangs_size``) are excluded
        so only interior cut positions are considered. When ``include_extremities=True``,
        both extremities and interior positions are eligible.
        """
        sets_list: list[dict[str, OverhangCandidate]] = []
        self.intervals = []

        for seq_idx, sequence in enumerate(sequences):
            zone = (0, len(sequence)) if include_extremities else (1, len(sequence) - 1)
            self.intervals.append(zone)

            overhangs_dict: dict[str, OverhangCandidate] = {}
            start, end = zone
            middle_location = (start + end) // 2
            for candidate in self._list_overhangs_in_sequence(zone=zone, sequence=sequence):
                seq = candidate["sequence"]
                loc = candidate["location"]
                std_o = self._standardize_overhang(seq)
                if std_o is None:
                    continue
                position_score = abs(loc - middle_location)
                existing = overhangs_dict.get(std_o)
                if existing is None or position_score < existing["position_score"]:
                    overhangs_dict[std_o] = {
                        "sequence": seq,
                        "location": loc,
                        "position_score": position_score,
                    }

            if not overhangs_dict:
                logger.warning("No valid overhangs found in sequence index %d.", seq_idx)
                return None

            sets_list.append(overhangs_dict)

        result = self.select_from_sets(sets_list=sets_list, optimize_score=optimize_score, solver=solver)
        if result is None:
            return None

        selected_overhangs, fidelity = result
        solution = [sets_list[idx][overhang] for idx, overhang in enumerate(selected_overhangs)]

        self.selected_overhangs = selected_overhangs
        self.fidelity = fidelity
        self.sets_list = sets_list
        self.sequences = list(sequences)
        self.solution = solution
        return solution, fidelity
