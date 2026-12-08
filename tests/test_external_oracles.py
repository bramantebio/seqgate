"""External-oracle golden tests against Potapov et al. (2018) and Pryor et al. (2020)."""

import pytest

from seqgate import (
    calculate_set_fidelity,
    get_annealing_matrix,
    is_palindromic,
    optimize_overhang_set,
    reverse_complement,
)

# Potapov et al. (2018), ACS Synth. Biol. 7:2665-2674, Table 2:
# Set 1 — 15-overhang MoClo-extended set (published predicted fidelity >98%).
POTAPOV_2018_SET_15 = [
    "TGCC",
    "GCAA",
    "ACTA",
    "TTAC",
    "CAGA",
    "TGTG",
    "GAGC",
    "AGGA",
    "ATTC",
    "CGAA",
    "ATAG",
    "AAGG",
    "AACT",
    "AAAA",
    "ACCG",
]

# Potapov et al. (2018), Table 2:
# Set 2 — 20-overhang de novo high-fidelity set (published predicted fidelity >98%).
POTAPOV_2018_SET_20 = [
    "AGTG",
    "CAGG",
    "ACTC",
    "AAAA",
    "AGAC",
    "CGAA",
    "ATAG",
    "AACC",
    "TACA",
    "TAGA",
    "ATGC",
    "GATA",
    "CTCC",
    "GTAA",
    "CTGA",
    "ACAA",
    "AGGA",
    "ATTA",
    "ACCG",
    "GCGA",
]

# Pryor et al. (2020), PLOS ONE 15:e0238592:
# 24-fragment lac operon assembly overhang set.
PRYOR_2020_LAC_24 = [
    "GGAG",
    "GATA",
    "GGCA",
    "GGTC",
    "TCGC",
    "GAGG",
    "CAGT",
    "GTAA",
    "TCCA",
    "CACA",
    "GAAT",
    "ATAG",
    "AGTA",
    "ATCA",
    "TCTT",
    "AGGT",
    "CAAA",
    "AAGC",
    "GCAC",
    "CAAC",
    "CGAA",
    "GTCT",
    "TCAG",
    "CCAT",
]


def _assert_valid_overhang_set(overhangs: list[str], expected_len: int, oh_size: int) -> None:
    assert len(overhangs) == expected_len
    seen: set[str] = set()
    for oh in overhangs:
        assert len(oh) == oh_size
        assert not is_palindromic(oh), f"Palindrome found: {oh}"
        assert oh not in seen, f"Duplicate overhang found: {oh}"
        assert reverse_complement(oh) not in seen, f"RC collision found: {oh}"
        seen.add(oh)


def test_potapov_2018_15_overhang_set_matches_published_fidelity() -> None:
    """Potapov et al. (2018) Table 2 Set 1 (15 overhangs) achieves >98% fidelity on T4 18h."""
    _assert_valid_overhang_set(POTAPOV_2018_SET_15, expected_len=15, oh_size=4)

    fid_25c, _ = calculate_set_fidelity(get_annealing_matrix("18h", "25C"), POTAPOV_2018_SET_15)
    fid_37c, _ = calculate_set_fidelity(get_annealing_matrix("18h", "37C"), POTAPOV_2018_SET_15)
    fid_1h_37c, _ = calculate_set_fidelity(get_annealing_matrix("01h", "37C"), POTAPOV_2018_SET_15)
    fid_bsai, _ = calculate_set_fidelity(get_annealing_matrix("BsaI", "37C"), POTAPOV_2018_SET_15)

    assert fid_25c > 0.98
    assert fid_37c > 0.98
    assert fid_1h_37c > 0.98
    assert fid_bsai > 0.96


def test_potapov_2018_20_overhang_set_matches_published_fidelity() -> None:
    """Potapov et al. (2018) Table 2 Set 2 (20 overhangs) achieves >97-98% fidelity across enzymes."""
    _assert_valid_overhang_set(POTAPOV_2018_SET_20, expected_len=20, oh_size=4)

    fid_25c, _ = calculate_set_fidelity(get_annealing_matrix("18h", "25C"), POTAPOV_2018_SET_20)
    fid_bsai, _ = calculate_set_fidelity(get_annealing_matrix("BsaI", "37C"), POTAPOV_2018_SET_20)
    fid_bsmbi, _ = calculate_set_fidelity(get_annealing_matrix("BsmBI", "37C"), POTAPOV_2018_SET_20)
    fid_bbsi, _ = calculate_set_fidelity(get_annealing_matrix("BbsI", "37C"), POTAPOV_2018_SET_20)
    fid_esp3i, _ = calculate_set_fidelity(get_annealing_matrix("Esp3I", "37C"), POTAPOV_2018_SET_20)

    assert fid_25c > 0.98
    assert fid_bsai > 0.98
    assert fid_bsmbi > 0.97
    assert fid_bbsi > 0.97
    assert fid_esp3i > 0.97


def test_pryor_2020_24_fragment_lac_set_scores_high_across_4bp_enzymes() -> None:
    """Pryor et al. (2020) 24-fragment lac operon set is clean and retains ~77-83% fidelity across 4-bp enzymes."""
    _assert_valid_overhang_set(PRYOR_2020_LAC_24, expected_len=24, oh_size=4)

    for enzyme in ("BsaI", "BsmBI", "BbsI", "Esp3I"):
        fid, probs = calculate_set_fidelity(get_annealing_matrix(enzyme, "37C"), PRYOR_2020_LAC_24)
        assert 0.75 < fid < 0.95, f"Unexpected 24-fragment fidelity for {enzyme}: {fid}"
        assert min(probs.values()) > 0.94


@pytest.mark.parametrize("enzyme", ["BsaI", "BsmBI", "BbsI", "Esp3I"])
def test_pryor_2020_4bp_enzymes_optimize_15_overhangs_above_98_percent(enzyme: str) -> None:
    """Simulated annealing finds >98% fidelity 15-overhang sets for every Pryor 2020 4-bp enzyme."""
    overhangs, fidelity = optimize_overhang_set(
        n_overhangs=15,
        enzyme=enzyme,
        temperature="37C",
        iterations=3000,
        random_seed=42,
    )
    _assert_valid_overhang_set(overhangs, expected_len=15, oh_size=4)
    assert fidelity > 0.98

    # Cross-check returned fidelity matches calculate_set_fidelity exactly.
    rechecked, _ = calculate_set_fidelity(get_annealing_matrix(enzyme, "37C"), overhangs)
    assert fidelity == pytest.approx(rechecked, abs=1e-12)


def test_pryor_2020_sapi_3bp_high_fidelity_optimization() -> None:
    """Simulated annealing designs >92% fidelity 10-overhang 3-bp SapI sets cleanly."""
    overhangs, fidelity = optimize_overhang_set(
        n_overhangs=10,
        enzyme="SapI",
        temperature="37C",
        iterations=3000,
        random_seed=7,
    )
    _assert_valid_overhang_set(overhangs, expected_len=10, oh_size=3)
    assert fidelity > 0.92

    rechecked, _ = calculate_set_fidelity(get_annealing_matrix("SapI", "37C"), overhangs)
    assert fidelity == pytest.approx(rechecked, abs=1e-12)
