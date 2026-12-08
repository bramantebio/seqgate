"""Tests for OverhangsSelector, SimulatedAnnealingOptimizer, and optimize_overhang_set."""

from collections.abc import Iterable
from typing import Any, cast

import numpy as np
import pytest

from seqgate import (
    OverhangsSelector,
    SimulatedAnnealingOptimizer,
    calculate_set_fidelity,
    get_annealing_matrix,
    is_palindromic,
    optimize_overhang_set,
    reverse_complement,
)
from seqgate import overhang_selector as overhang_selector_mod
from seqgate.overhang_selector import OverhangCandidate, SolverMode
from seqgate.simulated_annealing_optimizer import _FastFidelityScorer
from seqgate.utils import clique_methods
from seqgate.utils.clique_methods import find_compatible_overhangs, find_large_compatible_subset


def test_selector_infers_sapi_3bp_and_rejects_length_mismatch() -> None:
    selector = OverhangsSelector(weak_self_annealing_threshold=0.2, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="SapI")
    assert selector.overhangs_size == 3
    assert len(selector.distinct_overhangs) == 32
    assert all(len(oh) == 3 for oh in selector.standard_overhangs)

    with pytest.raises(ValueError, match="does not match"):
        selector.initialize(temperature="37C", enzyme="SapI", overhangs_size=4)


def test_selector_applies_weak_self_annealing_threshold_and_updates() -> None:
    """Regression test: weak_self_annealing_overhangs must actually be excluded from standard_overhangs."""
    selector = OverhangsSelector(weak_self_annealing_threshold=0.6, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="BsaI")
    assert len(selector.weak_self_annealing_overhangs) > 0
    for weak in selector.weak_self_annealing_overhangs:
        assert weak in selector.forbidden_overhangs
        assert weak not in selector.standard_overhangs

    strict_count = len(selector.standard_overhangs)
    # Relaxing threshold must restore previously excluded overhangs and refresh memos.
    selector.update_annealing_thresholds(weak_self_annealing_threshold=0.1)
    assert len(selector.standard_overhangs) > strict_count


def test_selector_forbidden_pairs_symmetric_across_strand_orientations() -> None:
    """Forbidden pairs must block both orderings and reverse-complement orientations."""
    selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector.initialize(
        temperature="37C",
        enzyme="BsaI",
        forbidden_pairs=[("TCCT", "CCTG")],  # reverse complements of AGGA and CAGG
    )
    assert ("AGGA", "CAGG") in selector.forbidden_pairs
    assert ("CAGG", "AGGA") in selector.forbidden_pairs

    # Asking to pick AGGA and CAGG together must be infeasible.
    result = selector.select_from_sets(
        [{"AGGA": {"sequence": "AGGA"}}, {"CAGG": {"sequence": "CAGG"}}],
        optimize_score=False,
        solver="backtrack",
    )
    assert result is None


def test_selector_generate_overhangs_set_preserves_all_mandatory_overhangs() -> None:
    """Regression test: multiple mandatory overhangs must ALL appear in the returned set."""
    selector = OverhangsSelector(weak_self_annealing_threshold=0.2, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="BsaI")

    mandatory = ["AGGA", "GTGG", "CAGG"]
    generated = selector.generate_overhangs_set(
        n_overhangs=6,
        mandatory_overhangs=mandatory,
        solver="backtrack",
    )
    assert generated is not None
    assert len(generated) == 6
    assert set(mandatory).issubset(generated)
    for oh in generated:
        assert not is_palindromic(oh)
        assert reverse_complement(oh) not in generated


def test_selector_generate_overhangs_set_rejects_palindrome_and_rc_mandatory() -> None:
    selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector.initialize(temperature="37C", enzyme="BsaI")

    with pytest.raises(ValueError, match="palindromic"):
        selector.generate_overhangs_set(n_overhangs=4, mandatory_overhangs=["AATT"], solver="backtrack")

    with pytest.raises(ValueError, match="duplicates or reverse complements"):
        selector.generate_overhangs_set(n_overhangs=4, mandatory_overhangs=["AATG", "CATT"], solver="backtrack")


def test_selector_generate_overhangs_set_clique_mode() -> None:
    selector = OverhangsSelector(differences=2, weak_self_annealing_threshold=0.3, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="BsaI")

    clique_set = selector.generate_overhangs_set(mandatory_overhangs=["AGGA"], n_cliques=50)
    assert clique_set is not None
    assert "AGGA" in clique_set
    assert len(clique_set) >= 2
    # Every pair in the returned clique must respect forbidden_pairs (including high_cross_annealing_pairs).
    clique_list = sorted(clique_set)
    for idx, oh1 in enumerate(clique_list):
        for oh2 in clique_list[idx + 1 :]:
            assert (oh1, oh2) not in selector.forbidden_pairs

    # Clique mode respects n_overhangs and explicit forbidden_pairs.
    constrained = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    constrained.initialize(
        temperature="37C",
        enzyme="BsaI",
        possible_overhangs=["AGGA", "GTGG", "CAGG", "ATCC"],
        forbidden_pairs=[("AGGA", "GTGG")],
    )
    # No 4-clique exists because AGGA and GTGG (and their RCs) are forbidden together.
    assert constrained.generate_overhangs_set(n_overhangs=4, n_cliques=50) is None
    # Requesting 3 overhangs succeeds without pairing AGGA and GTGG/CCAC.
    three = constrained.generate_overhangs_set(n_overhangs=3, mandatory_overhangs=["AGGA"], n_cliques=50)
    assert three is not None
    assert len(three) == 3
    assert "AGGA" in three
    assert "GTGG" not in three
    assert "CCAC" not in three
    # Requesting fewer overhangs than the maximal clique trims deterministically while keeping mandatory overhangs.
    two = constrained.generate_overhangs_set(n_overhangs=2, mandatory_overhangs=["AGGA"], n_cliques=50)
    assert two is not None
    assert len(two) == 2
    assert "AGGA" in two
    # Incompatible mandatory pair returns None cleanly in clique mode.
    assert constrained.generate_overhangs_set(n_overhangs=2, mandatory_overhangs=["AGGA", "GTGG"], n_cliques=50) is None
    with pytest.raises(ValueError, match="n_cliques must be positive"):
        constrained.generate_overhangs_set(n_overhangs=2, n_cliques=0)


def test_clique_methods_default_tuple_filters_works() -> None:
    """Regression test: calling find_compatible_overhangs with default elements_filters=() must not raise TypeError."""
    overhangs = find_compatible_overhangs(
        overhangs_size=4,
        mandatory_overhangs=["AGGA"],
        min_gc_content=0.25,
        max_gc_content=0.75,
        n_solutions_considered=25,
    )
    assert "AGGA" in overhangs
    assert len(overhangs) >= 2


def test_cut_sequence_and_simulated_annealing_deterministic() -> None:
    """cut_sequence + SimulatedAnnealingOptimizer run cleanly without OR-Tools and are bit-for-bit deterministic."""
    sequence = "AGGACTGCGTGGTCCACAGGAATCGATCGCTAGCAGTAGCTAGCTGACGTGGATCCTGAACAGGTTGCATGCTACGATCGTTAGCCATGGAACTCGATCC"
    intervals = [(0, 24), (26, 52), (54, 80)]

    selector = OverhangsSelector(gc_min=0.25, gc_max=0.75, differences=1, weak_self_annealing_threshold=0.2)
    selector.initialize(temperature="37C", enzyme="BsaI")

    cut_result = selector.cut_sequence(
        sequence=sequence,
        intervals=intervals,
        include_extremities=False,
        optimize_score=True,
        solver="backtrack",
    )
    assert cut_result is not None
    solution, init_fid = cut_result
    assert len(solution) == 3
    assert 0.0 < init_fid <= 1.0

    # Global np.random state must remain untouched by SimulatedAnnealingOptimizer.
    np.random.seed(999)
    expected_global_draw = float(np.random.random())
    np.random.seed(999)

    opt1 = SimulatedAnnealingOptimizer(selector, iterations=300, calibration_moves=50, random_seed=12345)
    best1, fid1 = opt1.optimize()

    assert float(np.random.random()) == expected_global_draw

    opt2 = SimulatedAnnealingOptimizer(selector, iterations=300, calibration_moves=50, random_seed=12345)
    best2, fid2 = opt2.optimize()

    assert best1 == best2
    assert fid1 == fid2
    assert opt1.fidelity_trajectory == opt2.fidelity_trajectory
    assert fid1 >= init_fid

    # Verify zero palindromes and zero RC collisions in final solution.
    final_seqs = [str(item["sequence"]) for item in best1]
    assert len(set(final_seqs)) == 3
    for seq in final_seqs:
        assert not is_palindromic(seq)
        assert reverse_complement(seq) not in final_seqs


def test_simulated_annealing_does_not_hang_with_fixed_single_option_intervals() -> None:
    """Regression test: SA must terminate immediately when all intervals have only 1 candidate."""
    selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector.initialize(temperature="37C", enzyme="BsaI")
    selector.intervals = [(0, 4), (4, 8)]
    selector.sets_list = [
        {"AGGA": {"sequence": "AGGA", "location": 0, "position_score": 0}},
        {"GTGG": {"sequence": "GTGG", "location": 4, "position_score": 0}},
    ]
    selector.solution = [
        {"sequence": "AGGA", "location": 0, "position_score": 0},
        {"sequence": "GTGG", "location": 4, "position_score": 0},
    ]

    optimizer = SimulatedAnnealingOptimizer(selector, iterations=500, calibration_moves=20, random_seed=1)
    best_set, best_fid = optimizer.optimize()
    assert [entry["sequence"] for entry in best_set] == ["AGGA", "GTGG"]
    assert best_fid == pytest.approx(1.0)


def test_cut_sequences_works_for_sapi_3bp() -> None:
    selector = OverhangsSelector(differences=1, weak_self_annealing_threshold=0.2, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="SapI")

    result = selector.cut_sequences(
        ["AAAGGCCTT", "GGACCGTAA", "TCAACGGTC"],
        include_extremities=False,
        optimize_score=True,
        solver="backtrack",
    )
    assert result is not None
    solution, fidelity = result
    assert len(solution) == 3
    assert all(len(str(item["sequence"])) == 3 for item in solution)
    assert fidelity > 0.9


def test_optimize_overhang_set_deterministic_and_preserves_fixed() -> None:
    fixed = ["GGAG", "CGCT", "AATG"]
    ohs1, fid1 = optimize_overhang_set(
        n_overhangs=10,
        enzyme="BsaI",
        fixed_overhangs=fixed,
        forbidden_overhangs=["AAAA"],
        iterations=1000,
        random_seed=2026,
    )
    ohs2, fid2 = optimize_overhang_set(
        n_overhangs=10,
        enzyme="BsaI",
        fixed_overhangs=fixed,
        forbidden_overhangs=["AAAA"],
        iterations=1000,
        random_seed=2026,
    )
    assert ohs1 == ohs2
    assert fid1 == fid2
    assert ohs1[: len(fixed)] == fixed
    assert "AAAA" not in ohs1
    assert "TTTT" not in ohs1
    assert fid1 > 0.97

    rechecked, _ = calculate_set_fidelity(get_annealing_matrix("BsaI", "37C"), ohs1)
    assert fid1 == pytest.approx(rechecked, abs=1e-12)


def test_optimize_overhang_set_rejects_invalid_fixed_overhangs() -> None:
    with pytest.raises(ValueError, match="palindromic"):
        optimize_overhang_set(n_overhangs=5, fixed_overhangs=["GATC"], random_seed=1)

    with pytest.raises(ValueError, match="reverse-complement collision"):
        optimize_overhang_set(n_overhangs=5, fixed_overhangs=["AATG", "CATT"], random_seed=1)

    with pytest.raises(ValueError, match="expected 3"):
        optimize_overhang_set(n_overhangs=5, enzyme="SapI", fixed_overhangs=["AGGA"], random_seed=1)


def test_cpsat_optional_dependency_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    selector = OverhangsSelector(weak_self_annealing_threshold=0.2, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="BsaI")
    sets_list: list[dict[str, OverhangCandidate]] = [
        {"AGGA": {"sequence": "AGGA", "position_score": 0}},
        {"GTGG": {"sequence": "GTGG", "position_score": 0}},
    ]
    monkeypatch.setattr(overhang_selector_mod, "ORTOOLS_AVAILABLE", False)
    monkeypatch.setattr(overhang_selector_mod, "cp_model", None)
    with pytest.raises(ImportError, match=r"seqgate\[cpsat\]"):
        selector.select_from_sets(sets_list, solver="cpsat")


def test_selector_initialize_validation_and_constraint_options() -> None:
    selector = OverhangsSelector(differences=2, weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    with pytest.raises(ValueError, match="Invalid temperature"):
        selector.initialize(temperature="99C", enzyme="BsaI")
    with pytest.raises(ValueError, match="Invalid enzyme"):
        selector.initialize(temperature="37C", enzyme="EcoRI")

    # Explicit matching overhangs_size for SapI succeeds.
    selector.initialize(temperature="37C", enzyme="SapI", overhangs_size=3)
    assert selector.overhangs_size == 3
    assert len(selector.standard_overhangs) > 0

    # possible_overhangs accepts either strand orientation (CCTG is RC of CAGG).
    selector_possible = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector_possible.initialize(
        temperature="37C",
        enzyme="BsaI",
        possible_overhangs=["AGGA", "CCTG"],
    )
    assert selector_possible.standard_overhangs == {"AGGA", "CAGG"}

    # strict_distinct_overhangs=True restricts allowed overhangs to canonical sense-strand
    # representatives (oh < rc(oh)), excluding palindromes and reverse-complement strands.
    selector_non_strict = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector_non_strict.initialize(temperature="37C", enzyme="BsaI", strict_distinct_overhangs=False)
    selector_strict = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector_strict.initialize(temperature="37C", enzyme="BsaI", strict_distinct_overhangs=True)
    for pal in ("AATT", "GATC", "ACGT", "GCGC"):
        assert pal in selector_strict.forbidden_overhangs
        assert pal not in selector_strict.standard_overhangs
    # "AGGA" < rc("AGGA") == "TCCT": non-strict accepts both strands, strict accepts only canonical "AGGA".
    assert "TCCT" not in selector_non_strict.forbidden_overhangs
    assert "TCCT" in selector_strict.forbidden_overhangs
    assert "AGGA" in selector_strict.standard_overhangs
    assert selector_non_strict.cut_sequence("TCCT", intervals=[(0, 4)], include_extremities=False) is not None
    assert selector_strict.cut_sequence("TCCT", intervals=[(0, 4)], include_extremities=False) is None
    assert selector_strict.cut_sequence("AGGA", intervals=[(0, 4)], include_extremities=False) is not None
    assert (
        selector_non_strict.generate_overhangs_set(n_overhangs=2, mandatory_overhangs=["TCCT"], solver="backtrack")
        is not None
    )
    assert (
        selector_strict.generate_overhangs_set(n_overhangs=2, mandatory_overhangs=["TCCT"], solver="backtrack") is None
    )
    # Verify strict_distinct_overhangs also differentiates 3-bp SapI ("AAA" < rc("AAA") == "TTT").
    sapi_non_strict = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    sapi_non_strict.initialize(temperature="37C", enzyme="SapI", strict_distinct_overhangs=False)
    sapi_strict = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    sapi_strict.initialize(temperature="37C", enzyme="SapI", strict_distinct_overhangs=True)
    assert "TTT" not in sapi_non_strict.forbidden_overhangs
    assert "TTT" in sapi_strict.forbidden_overhangs
    assert sapi_non_strict.cut_sequence("TTT", intervals=[(0, 3)], include_extremities=False) is not None
    assert sapi_strict.cut_sequence("TTT", intervals=[(0, 3)], include_extremities=False) is None
    assert sapi_strict.cut_sequence("AAA", intervals=[(0, 3)], include_extremities=False) is not None
    # possible_overhangs under strict_distinct_overhangs=True does not silently allow non-canonical strands.
    selector_possible_strict = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector_possible_strict.initialize(
        temperature="37C",
        enzyme="BsaI",
        possible_overhangs=["AGGA", "CCTG"],
        strict_distinct_overhangs=True,
    )
    assert selector_possible_strict.standard_overhangs == {"AGGA"}

    # external_overhangs excludes self, RC, close Hamming neighbors, and forbidden pairs.
    selector_ext = OverhangsSelector(
        differences=2, weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0
    )
    selector_ext.initialize(
        temperature="37C",
        enzyme="BsaI",
        external_overhangs=["AGGA"],
        forbidden_pairs=[("AGGA", "CAGG")],
    )
    for blocked in ("AGGA", "TCCT", "AGGC", "GCCT", "CAGG", "CCTG"):
        assert blocked in selector_ext.forbidden_overhangs
        assert blocked not in selector_ext.standard_overhangs

    # Updating high_cross_annealing_threshold refreshes high_cross_annealing_pairs and forbidden_pairs.
    selector_thresh = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=0.5)
    selector_thresh.initialize(temperature="37C", enzyme="BsaI")
    relaxed_pairs = len(selector_thresh.high_cross_annealing_pairs)
    selector_thresh.update_annealing_thresholds(high_cross_annealing_threshold=0.01)
    assert len(selector_thresh.high_cross_annealing_pairs) > relaxed_pairs
    assert len(selector_thresh.forbidden_pairs) > 0


def test_selector_select_from_sets_edge_cases_and_backtrack_branches() -> None:
    selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector.initialize(temperature="37C", enzyme="BsaI")

    assert selector.select_from_sets([]) is None
    assert selector.select_from_sets([{}]) is None
    assert selector.select_from_sets([{"AATT": {"sequence": "AATT", "position_score": 0}}]) is None

    single_set: list[dict[str, OverhangCandidate]] = [
        {
            "AGGA": {"sequence": "AGGA", "position_score": 5},
            "CAGG": {"sequence": "CAGG", "position_score": 1},
        }
    ]
    res_opt = selector.select_from_sets(single_set, optimize_score=True)
    assert res_opt is not None
    assert res_opt[0] == ["CAGG"]

    res_no_opt = selector.select_from_sets(single_set, optimize_score=False)
    assert res_no_opt is not None
    assert res_no_opt[0] == ["AGGA"]

    # Invalid solver mode raises ValueError.
    with pytest.raises(ValueError, match="Unknown solver mode"):
        selector.select_from_sets(
            [{"AGGA": {"sequence": "AGGA"}}, {"CAGG": {"sequence": "CAGG"}}],
            solver=cast(SolverMode, "bogus"),
        )

    # all_diff_only backtrack path (differences=1, no forbidden_pairs) skips duplicate choices.
    shared_sets: list[dict[str, OverhangCandidate]] = [
        {
            "AATT": {"sequence": "AATT", "position_score": 0},  # invalid/palindromic entry skipped
            "AGGA": {"sequence": "AGGA", "position_score": 0},
            "CAGG": {"sequence": "CAGG", "position_score": 2},
        },
        {
            "AGGA": {"sequence": "AGGA", "position_score": 0},
            "CAGG": {"sequence": "CAGG", "position_score": 1},
        },
    ]
    auto_res = selector.select_from_sets(shared_sets, optimize_score=True, solver="auto")
    assert auto_res is not None
    assert auto_res[0] == ["AGGA", "CAGG"]

    # Empty or all-invalid set in multi-set backtrack returns None.
    assert selector.select_from_sets([{"AGGA": {"sequence": "AGGA"}}, {}], solver="backtrack") is None
    assert (
        selector.select_from_sets(
            [{"AGGA": {"sequence": "AGGA"}}, {"AATT": {"sequence": "AATT"}}],
            solver="backtrack",
        )
        is None
    )

    # Zero time_limit triggers deadline expiration cleanly in backtrack.
    timed_selector = OverhangsSelector(
        time_limit=0.0, weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0
    )
    timed_selector.initialize(temperature="37C", enzyme="BsaI")
    assert (
        timed_selector.select_from_sets(
            [{"AGGA": {"sequence": "AGGA"}}, {"CAGG": {"sequence": "CAGG"}}],
            optimize_score=True,
            solver="backtrack",
        )
        is None
    )


def test_selector_cpsat_solver_with_mocked_ortools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic unit coverage of _solve_cpsat constraint assembly without requiring ortools."""

    class _FakeProto:
        def __init__(self, domain: list[int]) -> None:
            self.domain = domain

    class _FakeVar:
        def __init__(self, domain: list[int], name: str) -> None:
            self._domain = list(domain)
            self._name = name

        def Name(self) -> str:
            return self._name

        def Proto(self) -> _FakeProto:
            return _FakeProto(self._domain)

        def __eq__(self, other: object) -> Any:
            return ("eq", self, other)

        def __add__(self, other: object) -> Any:
            return ("add", self, other)

        def __radd__(self, other: object) -> Any:
            return self if other == 0 else ("add", other, self)

    class _FakeDomain:
        @staticmethod
        def FromValues(values: list[int]) -> list[int]:
            return list(values)

    class _FakeCpModel:
        def __init__(self) -> None:
            self.variables: list[_FakeVar] = []
            self.all_different_calls: list[list[_FakeVar]] = []
            self.allowed_assignments_calls: list[tuple[list[_FakeVar], list[tuple[int, int]]]] = []
            self.minimized: Any = None

        def NewIntVarFromDomain(self, domain: list[int], name: str) -> _FakeVar:
            var = _FakeVar(domain, name)
            self.variables.append(var)
            return var

        def NewIntVar(self, lb: int, ub: int, name: str) -> _FakeVar:
            return _FakeVar([lb, ub], name)

        def AddAllDifferent(self, variables: list[_FakeVar]) -> None:
            self.all_different_calls.append(list(variables))

        def AddAllowedAssignments(self, variables: list[_FakeVar], tuples: list[tuple[int, int]]) -> None:
            self.allowed_assignments_calls.append((list(variables), list(tuples)))

        def Add(self, _expr: Any) -> None:
            return None

        def Minimize(self, expr: Any) -> None:
            self.minimized = expr

    class _FakeParams:
        max_time_in_seconds: float | None = None

    class _FakeCpSolver:
        last_time_limit: float | None = None
        last_model: _FakeCpModel | None = None
        status_to_return: int = 4

        def __init__(self) -> None:
            self.parameters = _FakeParams()
            self._solution: dict[str, int] = {}

        def Solve(self, model: _FakeCpModel) -> int:
            _FakeCpSolver.last_time_limit = self.parameters.max_time_in_seconds
            _FakeCpSolver.last_model = model
            if _FakeCpSolver.status_to_return not in (2, 4):
                return _FakeCpSolver.status_to_return
            used: set[int] = set()
            for var in model.variables:
                for val in var._domain:
                    if val not in used:
                        self._solution[var.Name()] = val
                        used.add(val)
                        break
            return _FakeCpSolver.status_to_return

        def Value(self, var: _FakeVar) -> int:
            return self._solution[var.Name()]

    class _FakeCpModelModule:
        OPTIMAL = 4
        FEASIBLE = 2
        INFEASIBLE = 3
        Domain = _FakeDomain
        CpModel = _FakeCpModel
        CpSolver = _FakeCpSolver

    monkeypatch.setattr(overhang_selector_mod, "ORTOOLS_AVAILABLE", True)
    monkeypatch.setattr(overhang_selector_mod, "cp_model", _FakeCpModelModule)

    # 1. AllDifferent + optimize_score + time_limit + skipping invalid overhang key in sets_list
    selector_all_diff = OverhangsSelector(
        differences=1,
        time_limit=1.5,
        weak_self_annealing_threshold=0.0,
        high_cross_annealing_threshold=1.0,
    )
    selector_all_diff.initialize(temperature="37C", enzyme="BsaI")
    sets_with_invalid: list[dict[str, OverhangCandidate]] = [
        {
            "AATT": {"sequence": "AATT", "position_score": 0},
            "AGGA": {"sequence": "AGGA", "position_score": 2},
        },
        {"CAGG": {"sequence": "CAGG", "position_score": 1}},
    ]
    res = selector_all_diff.select_from_sets(sets_with_invalid, optimize_score=True, solver="auto")
    assert res is not None
    assert res[0] == ["AGGA", "CAGG"]
    assert _FakeCpSolver.last_time_limit == pytest.approx(1.5)
    assert _FakeCpSolver.last_model is not None
    assert len(_FakeCpSolver.last_model.all_different_calls) == 1
    assert _FakeCpSolver.last_model.minimized is not None

    # 2. Pairwise allowed assignments branch when differences > 1 (optimize_score=False).
    selector_pairs = OverhangsSelector(
        differences=2,
        weak_self_annealing_threshold=0.0,
        high_cross_annealing_threshold=1.0,
    )
    selector_pairs.initialize(temperature="37C", enzyme="BsaI")
    res_pairs = selector_pairs.select_from_sets(
        [{"AGGA": {"sequence": "AGGA"}}, {"CAGG": {"sequence": "CAGG"}}],
        optimize_score=False,
        solver="cpsat",
    )
    assert res_pairs is not None
    assert res_pairs[0] == ["AGGA", "CAGG"]
    assert _FakeCpSolver.last_model is not None
    assert len(_FakeCpSolver.last_model.all_different_calls) == 0
    assert len(_FakeCpSolver.last_model.allowed_assignments_calls) == 1

    # 3. Empty domain returns None before solving.
    assert selector_pairs.select_from_sets([{"AGGA": {"sequence": "AGGA"}}, {}], solver="cpsat") is None

    # 4. Infeasible solver status returns None.
    _FakeCpSolver.status_to_return = _FakeCpModelModule.INFEASIBLE
    assert (
        selector_pairs.select_from_sets(
            [{"AGGA": {"sequence": "AGGA"}}, {"CAGG": {"sequence": "CAGG"}}],
            solver="cpsat",
        )
        is None
    )


def test_selector_cut_sequence_extremities_and_infeasible_cases() -> None:
    # 4-bp BsaI with extremities included
    selector = OverhangsSelector(weak_self_annealing_threshold=0.2, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="BsaI")

    seq = "AGGATTTTTTTTGTGGTTTTTTTTCAGG"
    res = selector.cut_sequence(seq, intervals=[(10, 18)], include_extremities=True, solver="backtrack")
    assert res is not None
    solution, fidelity = res
    assert len(solution) == 3
    assert solution[0]["sequence"] == "AGGA"
    assert solution[0]["location"] == 0
    assert solution[-1]["sequence"] == "CAGG"
    assert solution[-1]["location"] == len(seq) - 4
    assert fidelity > 0.9

    # Interval with only palindromic overhangs -> None
    pal_res = selector.cut_sequence("AATTTTTTTTTT", intervals=[(0, 4)], include_extremities=False, solver="backtrack")
    assert pal_res is None

    # Two intervals that only contain the exact same valid overhang -> solver returns None
    dup_res = selector.cut_sequence(
        "AGGAAAAAAGGA",
        intervals=[(0, 4), (8, 12)],
        include_extremities=False,
        solver="backtrack",
    )
    assert dup_res is None

    # 3-bp SapI with extremities included
    sapi = OverhangsSelector(weak_self_annealing_threshold=0.2, high_cross_annealing_threshold=0.05)
    sapi.initialize(temperature="37C", enzyme="SapI")
    sapi_seq = "AGGTTTCCCTTTGTG"
    sapi_res = sapi.cut_sequence(sapi_seq, intervals=[(5, 10)], include_extremities=True, solver="backtrack")
    assert sapi_res is not None
    sapi_sol, _ = sapi_res
    assert len(sapi_sol) == 3
    assert sapi_sol[0]["sequence"] == "AGG"
    assert sapi_sol[-1]["sequence"] == "GTG"


def test_selector_cut_sequences_extremities_and_infeasible_cases() -> None:
    selector = OverhangsSelector(weak_self_annealing_threshold=0.2, high_cross_annealing_threshold=0.05)
    selector.initialize(temperature="37C", enzyme="BsaI")

    # include_extremities=True searches BOTH extremities and interior positions.
    res_inc = selector.cut_sequences(
        ["AGGATTTTGTGG", "CAGGTTTTATCC"],
        include_extremities=True,
        optimize_score=True,
        solver="backtrack",
    )
    assert res_inc is not None
    sol_inc, fid_inc = res_inc
    assert len(sol_inc) == 2
    assert fid_inc > 0.9
    # Both extremity overhangs ("AGGA" at 0, "GTGG"->CCAC at 8) and interior overhangs appear in sets_list[0].
    assert "AGGA" in selector.sets_list[0]
    assert "CCAC" in selector.sets_list[0]
    assert any(1 <= entry["location"] <= 7 for entry in selector.sets_list[0].values())

    # include_extremities=False excludes start (loc=0) and end (loc=len-oh_size) extremities.
    res_exc = selector.cut_sequences(
        ["AGGATTTTGTGG", "CAGGTTTTATCC"],
        include_extremities=False,
        optimize_score=True,
        solver="backtrack",
    )
    assert res_exc is not None
    sol_exc, _ = res_exc
    assert len(sol_exc) == 2
    for seq_idx, seq in enumerate(["AGGATTTTGTGG", "CAGGTTTTATCC"]):
        for entry in selector.sets_list[seq_idx].values():
            assert 1 <= entry["location"] <= len(seq) - 4 - 1

    # When only extremity overhangs are allowed, include_extremities=True succeeds and False returns None.
    only_allowed = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    only_allowed.initialize(temperature="37C", enzyme="BsaI", possible_overhangs=["AGGA", "CAGG"])
    ext_only_seqs = ["AGGATTTTAAAA", "CAGGTTTTAAAA"]
    assert only_allowed.cut_sequences(ext_only_seqs, include_extremities=False, solver="backtrack") is None
    ext_only_res = only_allowed.cut_sequences(ext_only_seqs, include_extremities=True, solver="backtrack")
    assert ext_only_res is not None
    assert [entry["sequence"] for entry in ext_only_res[0]] == ["AGGA", "CAGG"]

    # When only interior overhangs are allowed, BOTH include_extremities=True and False succeed.
    interior_only_seqs = ["TTAGGATT", "TTCAGGTT"]
    for flag in (False, True):
        int_res = only_allowed.cut_sequences(interior_only_seqs, include_extremities=flag, solver="backtrack")
        assert int_res is not None
        assert [entry["sequence"] for entry in int_res[0]] == ["AGGA", "CAGG"]
        assert [entry["location"] for entry in int_res[0]] == [2, 2]

    # Sequence containing no valid overhang returns None.
    assert selector.cut_sequences(["AATT", "AGGA"], include_extremities=True, solver="backtrack") is None
    assert selector.cut_sequences(["AGGA", "CAGG"], include_extremities=False, solver="backtrack") is None

    # Two sequences each having only the same valid overhang cannot be satisfied simultaneously.
    assert selector.cut_sequences(["AGGA", "AGGA"], include_extremities=True, solver="backtrack") is None
    assert only_allowed.cut_sequences(["TTAGGATT", "TTAGGATT"], include_extremities=False, solver="backtrack") is None


def test_selector_generate_overhangs_set_auto_sizing_and_validation() -> None:
    selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector.initialize(
        temperature="37C",
        enzyme="BsaI",
        possible_overhangs=["AGGA", "GTGG", "CAGG"],
    )

    with pytest.raises(ValueError, match="must be positive"):
        selector.generate_overhangs_set(n_overhangs=0, solver="backtrack")
    with pytest.raises(ValueError, match="cannot be smaller"):
        selector.generate_overhangs_set(n_overhangs=1, mandatory_overhangs=["AGGA", "GTGG"], solver="backtrack")
    with pytest.raises(ValueError, match="has length 3, expected 4"):
        selector.generate_overhangs_set(n_overhangs=2, mandatory_overhangs=["AGG"], solver="backtrack")

    # Mandatory overhang that is excluded from standard_overhangs returns None.
    assert selector.generate_overhangs_set(n_overhangs=2, mandatory_overhangs=["AAAA"], solver="backtrack") is None

    # Requesting more overhangs than exist in standard_overhangs returns None.
    assert selector.generate_overhangs_set(n_overhangs=5, solver="backtrack") is None

    # Auto-maximizing mode (n_overhangs=None) steps up by 2 and refines down to exact max size 3.
    # Note: GTGG canonicalizes to its reverse complement CCAC.
    maximal = selector.generate_overhangs_set(n_overhangs=None, start_at=2, step=2, solver="backtrack")
    assert maximal == {"AGGA", "CCAC", "CAGG"}

    # Pairwise forbidden constraint makes 3-overhang selection infeasible even with 3 standard overhangs.
    selector_blocked = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector_blocked.initialize(
        temperature="37C",
        enzyme="BsaI",
        possible_overhangs=["AGGA", "GTGG", "CAGG"],
        forbidden_pairs=[("AGGA", "GTGG")],
    )
    assert selector_blocked.generate_overhangs_set(n_overhangs=3, solver="backtrack") is None

    # Empty candidate pool with n_overhangs=None must return None cleanly (not raise ValueError for n=0).
    selector_empty = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    selector_empty.initialize(temperature="37C", enzyme="BsaI", possible_overhangs=[])
    assert selector_empty.generate_overhangs_set(n_overhangs=None, start_at=2, step=2, solver="backtrack") is None

    # Auto-maximizing on 3-bp SapI preserving mandatory overhang orientation.
    sapi_selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    sapi_selector.initialize(
        temperature="37C",
        enzyme="SapI",
        possible_overhangs=["AAA", "CCC", "GAG", "TTG"],
    )
    sapi_set = sapi_selector.generate_overhangs_set(
        n_overhangs=None,
        mandatory_overhangs=["TTT"],  # RC of AAA; preserved in user orientation
        start_at=2,
        step=2,
        solver="backtrack",
    )
    assert sapi_set is not None
    assert len(sapi_set) == 4
    assert "TTT" in sapi_set


def test_clique_methods_randomize_errors_and_progress_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mandatory overhang failing element filters raises ValueError.
    with pytest.raises(ValueError, match="do not satisfy all constraints"):
        find_compatible_overhangs(
            overhangs_size=4,
            mandatory_overhangs=["AATT"],
            n_solutions_considered=10,
        )

    # Randomized clique search is deterministic for a fixed seed and supports custom scoring/validity.
    r1 = find_compatible_overhangs(
        overhangs_size=3,
        mandatory_overhangs=["AAA"],
        min_overhangs_differences=2,
        min_reverse_overhangs_differences=1,
        solution_validity_conditions=[lambda s: len(s) >= 2],
        score=lambda s: float(len(s)),
        n_solutions_considered=15,
        randomize=True,
        random_seed=42,
    )
    r2 = find_compatible_overhangs(
        overhangs_size=3,
        mandatory_overhangs=["AAA"],
        min_overhangs_differences=2,
        min_reverse_overhangs_differences=1,
        solution_validity_conditions=[lambda s: len(s) >= 2],
        score=lambda s: float(len(s)),
        n_solutions_considered=15,
        randomize=True,
        random_seed=42,
    )
    assert r1 == r2
    assert "AAA" in r1
    assert len(r1) >= 2

    # Randomized clique search with unbounded n_solutions_considered=None must raise ValueError (no infinite loop).
    with pytest.raises(ValueError, match="n_solutions_considered must be an integer when randomize=True"):
        find_large_compatible_subset(
            all_elements=["AGGA", "GTGG"],
            n_solutions_considered=None,
            randomize=True,
            random_seed=1,
        )
    with pytest.raises(ValueError, match="non-negative"):
        find_large_compatible_subset(
            all_elements=["AGGA", "GTGG"],
            n_solutions_considered=-1,
        )

    # Randomized clique search on an empty filtered graph must terminate immediately and return [].
    empty_res = find_large_compatible_subset(
        all_elements=["AGGA", "GTGG"],
        elements_filters=[lambda _oh: False],
        n_solutions_considered=10,
        randomize=True,
        random_seed=1,
    )
    assert empty_res == []

    # Progress bar path with lightweight fake tqdm.
    tqdm_descs: list[str] = []

    def _fake_tqdm(iterable: Iterable[Any], desc: str = "", total: int | None = None) -> Iterable[Any]:
        tqdm_descs.append(desc)
        assert total is None or total >= 0
        return iterable

    monkeypatch.setattr(clique_methods, "tqdm", _fake_tqdm)
    with_bar = find_large_compatible_subset(
        all_elements=["AGGA", "GTGG", "CAGG"],
        compatibility_conditions=[lambda a, b: a != b],
        n_solutions_considered=5,
        progress_bar=True,
    )
    assert set(with_bar) == {"AGGA", "GTGG", "CAGG"}
    assert tqdm_descs == ["Computing graph edges", "Exploring graph cliques"]


def test_simulated_annealing_optimizer_edge_cases_and_external_overhangs() -> None:
    bsai_df = get_annealing_matrix("BsaI", "37C")
    scorer = _FastFidelityScorer(bsai_df)
    assert scorer.score_indices([]) == 1.0

    # Uninitialized selector raises ValueError on optimize().
    uninit = OverhangsSelector()
    uninit.initialize(temperature="37C", enzyme="BsaI")
    with pytest.raises(ValueError, match="must have intervals, sets_list, and solution"):
        SimulatedAnnealingOptimizer(uninit, iterations=10, random_seed=1).optimize()

    # External overhangs must be excluded from replacements and included in fidelity evaluation.
    ext_selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    ext_selector.initialize(temperature="37C", enzyme="BsaI", external_overhangs=["CAGG"])
    ext_selector.intervals = [(0, 12), (12, 24)]
    ext_selector.sets_list = [
        {
            "CTGC": {"sequence": "CTGC", "location": 0, "position_score": 0},
            "AGGA": {"sequence": "AGGA", "location": 4, "position_score": 1},
            "CAGG": {"sequence": "CAGG", "location": 8, "position_score": 2},
            "AATT": {"sequence": "AATT", "location": 2, "position_score": 3},
        },
        {
            "ACAG": {"sequence": "ACAG", "location": 12, "position_score": 0},
            "GTGG": {"sequence": "GTGG", "location": 16, "position_score": 1},
            "CCTG": {"sequence": "CCTG", "location": 20, "position_score": 2},
        },
    ]
    ext_selector.solution = [
        {"sequence": "CTGC", "location": 0, "position_score": 0},
        {"sequence": "ACAG", "location": 12, "position_score": 0},
    ]

    ext_opt = SimulatedAnnealingOptimizer(ext_selector, iterations=200, calibration_moves=200, random_seed=7)
    best_ext, fid_ext = ext_opt.optimize()
    chosen_seqs = [str(item["sequence"]) for item in best_ext]
    assert "CAGG" not in chosen_seqs
    assert "CCTG" not in chosen_seqs
    assert "AATT" not in chosen_seqs
    rechecked, _ = calculate_set_fidelity(bsai_df, [*chosen_seqs, "CAGG"])
    assert fid_ext == pytest.approx(rechecked, abs=1e-12)
    assert fid_ext == pytest.approx(1.0)

    # High-fidelity initial set with clashing alternatives exercises calibration acceptance convergence.
    cal_selector = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    cal_selector.initialize(temperature="37C", enzyme="BsaI")
    cal_selector.intervals = [(0, 12), (12, 24)]
    cal_selector.sets_list = [
        {
            "AGGA": {"sequence": "AGGA", "location": 0, "position_score": 0},
            "CTGC": {"sequence": "CTGC", "location": 4, "position_score": 1},
            "GCGC": {"sequence": "GCGC", "location": 8, "position_score": 2},
        },
        {
            "ACAG": {"sequence": "ACAG", "location": 12, "position_score": 0},
            "ACGC": {"sequence": "ACGC", "location": 16, "position_score": 1},
            "CAGG": {"sequence": "CAGG", "location": 20, "position_score": 2},
        },
    ]
    cal_selector.solution = [
        {"sequence": "AGGA", "location": 0, "position_score": 0},
        {"sequence": "ACAG", "location": 12, "position_score": 0},
    ]
    cal_opt = SimulatedAnnealingOptimizer(
        cal_selector,
        iterations=0,
        calibration_moves=300,
        target_acceptance_rate=0.25,
        random_seed=42,
    )
    _, cal_fid = cal_opt.optimize()
    assert cal_fid == pytest.approx(1.0)
    assert cal_opt.temperature >= 1e-6

    # Mutually locked 2-option intervals trigger empty valid_entries in calibration & consecutive_skips early exit.
    locked = OverhangsSelector(weak_self_annealing_threshold=0.0, high_cross_annealing_threshold=1.0)
    locked.initialize(temperature="37C", enzyme="BsaI")
    locked.intervals = [(0, 8), (8, 16)]
    locked.sets_list = [
        {
            "AGGA": {"sequence": "AGGA", "location": 0, "position_score": 0},
            "GTGG": {"sequence": "GTGG", "location": 4, "position_score": 1},
        },
        {
            "AGGA": {"sequence": "AGGA", "location": 8, "position_score": 0},
            "GTGG": {"sequence": "GTGG", "location": 12, "position_score": 1},
        },
    ]
    locked.solution = [
        {"sequence": "AGGA", "location": 0, "position_score": 0},
        {"sequence": "GTGG", "location": 12, "position_score": 1},
    ]
    locked_opt = SimulatedAnnealingOptimizer(
        locked,
        initial_temperature=0.25,
        iterations=500,
        calibration_moves=20,
        random_seed=3,
    )
    best_locked, fid_locked = locked_opt.optimize()
    assert [item["sequence"] for item in best_locked] == ["AGGA", "GTGG"]
    assert fid_locked == pytest.approx(1.0)
    assert len(locked_opt.fidelity_trajectory) == 1


def test_optimize_overhang_set_validation_and_boundary_cases() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        optimize_overhang_set(n_overhangs=0, random_seed=1)

    with pytest.raises(ValueError, match="exceeds n_overhangs"):
        optimize_overhang_set(n_overhangs=2, fixed_overhangs=["AGGA", "GTGG", "CAGG"], random_seed=1)

    with pytest.raises(ValueError, match="forbidden_overhangs"):
        optimize_overhang_set(
            n_overhangs=4,
            fixed_overhangs=["AGGA"],
            forbidden_overhangs=["TCCT"],  # reverse complement of AGGA
            random_seed=1,
        )

    with pytest.raises(ValueError, match="candidate overhangs satisfy constraints"):
        optimize_overhang_set(n_overhangs=40, enzyme="SapI", random_seed=1)

    # n_free == 0 returns the fixed overhangs and their exact fidelity directly.
    fixed_only, fid_fixed = optimize_overhang_set(
        n_overhangs=2,
        enzyme="BsaI",
        fixed_overhangs=["AGGA", "GTGG"],
        random_seed=1,
    )
    assert fixed_only == ["AGGA", "GTGG"]
    assert fid_fixed == pytest.approx(1.0)

    # iterations=0 returns initial deterministic subset immediately.
    zero_iter_ohs, zero_iter_fid = optimize_overhang_set(
        n_overhangs=4,
        enzyme="BsaI",
        iterations=0,
        random_seed=11,
    )
    assert len(zero_iter_ohs) == 4
    rechecked_zero, _ = calculate_set_fidelity(get_annealing_matrix("BsaI", "37C"), zero_iter_ohs)
    assert zero_iter_fid == pytest.approx(rechecked_zero, abs=1e-12)

    # All 32 canonical 3-bp SapI overhangs leaves `available` empty and returns cleanly.
    all_sapi, all_sapi_fid = optimize_overhang_set(
        n_overhangs=32,
        enzyme="SapI",
        iterations=10,
        random_seed=1,
    )
    assert len(all_sapi) == 32
    assert 0.0 <= all_sapi_fid <= 1.0

    # calibration_moves=0 exercises the fallback start_temp=0.05 branch.
    no_cal_ohs, no_cal_fid = optimize_overhang_set(
        n_overhangs=6,
        enzyme="SapI",
        iterations=100,
        calibration_moves=0,
        random_seed=5,
    )
    assert len(no_cal_ohs) == 6
    assert no_cal_fid > 0.85
