"""Golden fidelity scoring tests for seqgate."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from seqgate.annealing_data import annealing_data, get_annealing_matrix
from seqgate.utils import data_utils
from seqgate.utils.biotools import is_palindromic, reverse_complement
from seqgate.utils.data_utils import (
    calculate_probabilities,
    calculate_set_fidelity,
    cross_annealing,
    cross_annealings,
    data_subset,
    plot_data,
    relative_self_annealings,
    standardize_overhang,
    standardize_overhang_pair,
)

# Clean, mutually orthogonal BsaI overhang set (zero self-/cross-talk in BsaI-HFv2).
ORTHOGONAL_SET = ["AGGA", "GTGG", "CAGG", "ATCC"]


@pytest.fixture(scope="module")
def bsai_data() -> pd.DataFrame:
    """The NEB/Pryor BsaI-HFv2 T4-ligase annealing matrix (37C)."""
    return annealing_data["37C"]["BsaI"]


@pytest.fixture(scope="module")
def sapi_data() -> pd.DataFrame:
    """The NEB/Pryor SapI 3-bp T4-ligase annealing matrix (37C)."""
    return annealing_data["37C"]["SapI"]


# --------------------------------------------------------------------------- #
# 1. Data loading
# --------------------------------------------------------------------------- #


def test_fidelity_datasets_load() -> None:
    assert set(annealing_data) == {"25C", "37C"}
    assert {"01h", "18h"}.issubset(annealing_data["25C"])
    for enzyme in ("BsaI", "BsmBI", "Esp3I", "BbsI", "SapI", "01h", "18h"):
        assert enzyme in annealing_data["37C"], enzyme


def test_get_annealing_matrix_validation() -> None:
    df = get_annealing_matrix("BsaI", "37C")
    assert df.shape == (256, 256)
    with pytest.raises(ValueError, match="Invalid temperature"):
        get_annealing_matrix("BsaI", "42C")
    with pytest.raises(ValueError, match="Invalid enzyme"):
        get_annealing_matrix("EcoRI", "37C")


def test_bsai_matrix_shape_and_anchors(bsai_data: pd.DataFrame) -> None:
    assert bsai_data.shape == (256, 256)
    assert set(bsai_data.columns) == set(bsai_data.index)
    assert len(set(bsai_data.columns)) == 256

    # Hand-verified Watson-Crick on-target counts from BsaI-HFv2.csv.
    assert bsai_data.at["AGGA", reverse_complement("AGGA")] == 789
    assert bsai_data.at["ATCC", reverse_complement("ATCC")] == 575
    assert bsai_data.at["CAGG", reverse_complement("CAGG")] == 552
    assert bsai_data.at["GTGG", reverse_complement("GTGG")] == 283

    # Hand-verified off-target cross-talk counts.
    assert bsai_data.at["CTGC", "ACAG"] == 109
    assert bsai_data.at["GCGC", "ACGC"] == 116


def test_sapi_three_bp_matrix_shape_and_metrics(sapi_data: pd.DataFrame) -> None:
    assert sapi_data.shape == (64, 64)
    assert set(sapi_data.columns) == set(sapi_data.index)
    assert all(len(str(oh)) == 3 for oh in sapi_data.index)

    # All 64 3-mers are non-palindromic, so relative_self_annealings returns all 64.
    sa = relative_self_annealings(sapi_data)
    assert len(sa) == 64
    assert max(sa.values()) == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in sa.values())

    # Pairwise cross-annealing works on 3-bp SapI without assuming 4-bp overhangs.
    ca = cross_annealings(sapi_data)
    assert len(ca) == 64 * 63
    assert ca[("AAA", "CCC")] == ca[("CCC", "AAA")]
    assert all(0.0 <= v <= 1.0 for v in ca.values())


# --------------------------------------------------------------------------- #
# 2. Annealing metrics derived from the data
# --------------------------------------------------------------------------- #


def test_relative_self_annealings_normalized_and_palindrome_aware(bsai_data: pd.DataFrame) -> None:
    sa = relative_self_annealings(bsai_data)
    # 240 = 256 minus the 16 palindromic overhangs.
    assert len(sa) == 240
    assert "AATT" not in sa
    assert max(sa.values()) == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in sa.values())


def test_cross_annealings_is_symmetric(bsai_data: pd.DataFrame) -> None:
    ca = cross_annealings(bsai_data)
    assert ca[("CTGC", "ACAG")] == ca[("ACAG", "CTGC")]
    assert all(0.0 <= v <= 1.0 for v in ca.values())


# --------------------------------------------------------------------------- #
# 3. Fidelity ranking, orientation invariance, palindromes, and RC collisions
# --------------------------------------------------------------------------- #


def test_orthogonal_set_is_perfect_fidelity(bsai_data: pd.DataFrame) -> None:
    fidelity, probs = calculate_set_fidelity(bsai_data, ORTHOGONAL_SET)
    assert fidelity == pytest.approx(1.0)
    assert all(p == pytest.approx(1.0) for p in probs.values())


def test_cross_talking_set_scores_below_orthogonal(bsai_data: pd.DataFrame) -> None:
    clean_fid, _ = calculate_set_fidelity(bsai_data, ORTHOGONAL_SET)

    clash_set = ["CTGC", "ACAG", "GTGG", "ATCC"]
    clash_fid, clash_probs = calculate_set_fidelity(bsai_data, clash_set)

    assert clash_fid < clean_fid
    assert clash_fid < 0.9
    assert clash_probs["CTGC"] < 1.0
    assert clash_probs["ACAG"] < 1.0


def test_more_cross_talk_means_strictly_lower_fidelity(bsai_data: pd.DataFrame) -> None:
    weaker_clash, _ = calculate_set_fidelity(bsai_data, ["CTGC", "ACAG", "GTGG", "ATCC"])
    stronger_clash, _ = calculate_set_fidelity(bsai_data, ["GCGC", "ACGC", "GTGG", "ATCC"])

    assert stronger_clash < weaker_clash < 1.0
    # Hand-checked golden value under orientation-invariant two-sided junction stoichiometry.
    assert stronger_clash == pytest.approx(0.254269, abs=1e-5)


def test_set_fidelity_is_product_of_probabilities(bsai_data: pd.DataFrame) -> None:
    fidelity, probs = calculate_set_fidelity(bsai_data, ["GCGC", "ACGC", "GTGG", "ATCC"])
    assert fidelity == pytest.approx(float(np.prod(list(probs.values()))))


def test_selecting_orthogonal_over_clashing_maximizes_fidelity(bsai_data: pd.DataFrame) -> None:
    candidate_sets = {
        "orthogonal": ORTHOGONAL_SET,
        "ctgc_acag_clash": ["CTGC", "ACAG", "GTGG", "ATCC"],
        "gcgc_acgc_clash": ["GCGC", "ACGC", "GTGG", "ATCC"],
    }
    scored = {name: calculate_set_fidelity(bsai_data, s)[0] for name, s in candidate_sets.items()}
    best = max(scored, key=lambda k: scored[k])
    assert best == "orthogonal"
    assert scored["orthogonal"] == pytest.approx(1.0)


def test_fidelity_is_strand_orientation_invariant(bsai_data: pd.DataFrame) -> None:
    """Replacing any overhang with its reverse complement represents the exact same physical junction."""
    base = ["CTGC", "ACAG", "GTGG", "ATCC"]
    base_fid, _ = calculate_set_fidelity(bsai_data, base)

    flipped_one = [reverse_complement("CTGC"), "ACAG", "GTGG", "ATCC"]
    flipped_two = [reverse_complement("CTGC"), reverse_complement("ACAG"), "GTGG", "ATCC"]
    flipped_all = [reverse_complement(o) for o in base]

    for variant in (flipped_one, flipped_two, flipped_all):
        variant_fid, _ = calculate_set_fidelity(bsai_data, variant)
        assert variant_fid == pytest.approx(base_fid, abs=1e-12)


def test_palindromic_overhangs_are_penalized(bsai_data: pd.DataFrame) -> None:
    """Self-complementary palindromes can self-ligate head-to-head and cap fidelity at <= 0.5."""
    for pal in ("AATT", "GATC", "ACGT", "GCGC", "TATA"):
        assert is_palindromic(pal)
        fid, probs = calculate_set_fidelity(bsai_data, [pal])
        assert fid <= 0.5 + 1e-12
        assert probs[pal] == pytest.approx(fid)


def test_reverse_complement_and_duplicate_collisions_are_penalized(bsai_data: pd.DataFrame) -> None:
    """Using an overhang and its reverse complement (or a duplicate) as two junctions cuts fidelity to <= 0.25."""
    rc_fid, rc_probs = calculate_set_fidelity(bsai_data, ["AATG", "CATT"])
    assert rc_probs["AATG"] <= 0.5 + 1e-12
    assert rc_probs["CATT"] <= 0.5 + 1e-12
    assert rc_fid <= 0.25 + 1e-12

    dup_fid, dup_probs = calculate_set_fidelity(bsai_data, ["AATG", "AATG"])
    assert dup_probs["AATG"] <= 0.5 + 1e-12
    assert dup_fid <= 0.25 + 1e-12


def test_length_mismatch_raises_clear_error(bsai_data: pd.DataFrame, sapi_data: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="expects length 4"):
        calculate_probabilities(bsai_data, ["AAA", "CCC"])
    with pytest.raises(ValueError, match="expects length 3"):
        calculate_probabilities(sapi_data, ["AGGA", "GTGG"])


def test_data_subset_and_standardize_helpers(bsai_data: pd.DataFrame) -> None:
    sub = data_subset(bsai_data, ["AGGA", "CAGG"], add_reverse=True)
    assert list(sub.index) == ["AGGA", "TCCT", "CAGG", "CCTG"]
    assert list(sub.columns) == ["AGGA", "TCCT", "CAGG", "CCTG"]
    sub_no_rc = data_subset(bsai_data, ["AGGA", "CAGG"], add_reverse=False)
    assert list(sub_no_rc.index) == ["AGGA", "CAGG"]
    assert list(sub_no_rc.columns) == ["AGGA", "CAGG"]
    assert standardize_overhang("TCCT") == "AGGA"
    assert standardize_overhang_pair(("TCCT", "CCTG")) == ("AGGA", "CAGG")


# --------------------------------------------------------------------------- #
# 4. Edge cases, cross_annealing, and optional matplotlib plotting
# --------------------------------------------------------------------------- #


def test_data_utils_list_overhangs_options_and_validation() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        data_utils.list_overhangs(0)
    with pytest.raises(ValueError, match="must be positive"):
        data_utils.list_overhangs(-3)

    std_non_pal = data_utils.list_overhangs(4, standard_overhangs_only=True, non_palindromic=True)
    assert len(std_non_pal) == 120
    assert all(not is_palindromic(oh) for oh in std_non_pal)

    std_with_pal = data_utils.list_overhangs(4, standard_overhangs_only=True, non_palindromic=False)
    assert len(std_with_pal) == 136
    assert "AATT" in std_with_pal

    all_via_alias = data_utils.list_overhangs(4, standard_overhangs_only=False, non_palyndromic=False)
    assert len(all_via_alias) == 256

    assert len(data_utils.list_overhangs(3, standard_overhangs_only=True)) == 32


def test_empty_dataframe_and_empty_or_unknown_overhangs(bsai_data: pd.DataFrame) -> None:
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty"):
        relative_self_annealings(empty_df)
    with pytest.raises(ValueError, match="empty"):
        cross_annealings(empty_df)
    with pytest.raises(ValueError, match="empty"):
        calculate_probabilities(empty_df, ["AGGA"])

    assert calculate_probabilities(bsai_data, []) == {}
    assert calculate_set_fidelity(bsai_data, []) == (1.0, {})

    with pytest.raises(ValueError, match="not present"):
        calculate_probabilities(bsai_data, ["NNNN"])


def test_zero_count_matrix_and_standardize_self_annealings(bsai_data: pd.DataFrame, sapi_data: pd.DataFrame) -> None:
    zero_3bp = pd.DataFrame(0.0, index=sapi_data.index, columns=sapi_data.columns)
    sa_zero = relative_self_annealings(zero_3bp)
    assert len(sa_zero) == 64
    assert all(v == 0.0 for v in sa_zero.values())
    assert calculate_probabilities(zero_3bp, ["AAA", "CCC"]) == {"AAA": 0.0, "CCC": 0.0}
    assert cross_annealing(zero_3bp, ["AAA", "CCC"]) == 0.0

    sa_std_with_pal = relative_self_annealings(bsai_data, standardize_overhangs=True, ignore_palyndroms=False)
    assert len(sa_std_with_pal) == 136
    assert "AATT" in sa_std_with_pal
    assert max(sa_std_with_pal.values()) == pytest.approx(1.0)


def test_cross_annealing_matches_pairwise_table_and_group_scoring(
    bsai_data: pd.DataFrame, sapi_data: pd.DataFrame
) -> None:
    assert cross_annealing(bsai_data, []) == 0.0
    assert cross_annealing(bsai_data, ORTHOGONAL_SET) == pytest.approx(0.0)

    bsai_pairs = cross_annealings(bsai_data)
    clash_frac = cross_annealing(bsai_data, ["CTGC", "ACAG"])
    assert clash_frac > 0.0
    assert clash_frac == pytest.approx(bsai_pairs[("CTGC", "ACAG")], abs=1e-12)

    sapi_pairs = cross_annealings(sapi_data)
    assert cross_annealing(sapi_data, ["AAA", "CCC"]) == pytest.approx(sapi_pairs[("AAA", "CCC")], abs=1e-12)


def test_plot_data_raises_import_error_without_matplotlib(
    bsai_data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_utils, "MATPLOTLIB_AVAILABLE", False)
    monkeypatch.setattr(data_utils, "plt", None)
    sub = data_subset(bsai_data, ["AGGA", "CAGG"])
    with pytest.raises(ImportError, match=r"seqgate\[plot\]"):
        plot_data(sub)


def test_plot_data_with_lightweight_mocked_matplotlib(bsai_data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeXAxis:
        def __init__(self) -> None:
            self.tick_top_called = False

        def tick_top(self) -> None:
            self.tick_top_called = True

    class _FakeFigure:
        def __init__(self) -> None:
            self.colorbars: list[tuple[Any, str]] = []

        def colorbar(self, im: Any, label: str = "") -> None:
            self.colorbars.append((im, label))

    class _FakeAxes:
        def __init__(self) -> None:
            self.figure = _FakeFigure()
            self.xaxis = _FakeXAxis()
            self.im_data: np.ndarray[Any, Any] | None = None
            self.cmap: str | None = None
            self.hlines: list[int] = []
            self.vlines: list[int] = []
            self.texts: list[tuple[int, int, str]] = []
            self.xticks: list[int] = []
            self.xticklabels: list[str] = []
            self.yticks: list[int] = []
            self.yticklabels: list[str] = []
            self.xlim_right: float | None = None
            self.ylim: tuple[float, float] | None = None

        def imshow(self, values: np.ndarray[Any, Any], cmap: str = "Blues") -> dict[str, Any]:
            self.im_data = values
            self.cmap = cmap
            return {"shape": values.shape, "cmap": cmap}

        def axhline(self, y: int, **_kwargs: Any) -> None:
            self.hlines.append(y)

        def axvline(self, x: int, **_kwargs: Any) -> None:
            self.vlines.append(x)

        def text(self, x: int, y: int, s: str, **_kwargs: Any) -> None:
            self.texts.append((x, y, s))

        def set_xticks(self, ticks: Any) -> None:
            self.xticks = list(ticks)

        def set_xticklabels(self, labels: Any, **_kwargs: Any) -> None:
            self.xticklabels = [str(label) for label in labels]

        def set_yticks(self, ticks: Any) -> None:
            self.yticks = list(ticks)

        def set_yticklabels(self, labels: Any) -> None:
            self.yticklabels = [str(label) for label in labels]

        def set_xlim(self, *, right: float) -> None:
            self.xlim_right = right

        def set_ylim(self, bottom: float, top: float) -> None:
            self.ylim = (bottom, top)

    class _FakePlt:
        def __init__(self) -> None:
            self.subplots_calls: list[tuple[int, tuple[float, float] | None]] = []

        def subplots(self, nrows: int, figsize: tuple[float, float] | None = None) -> tuple[Any, _FakeAxes]:
            self.subplots_calls.append((nrows, figsize))
            ax = _FakeAxes()
            return ax.figure, ax

    fake_plt = _FakePlt()
    monkeypatch.setattr(data_utils, "MATPLOTLIB_AVAILABLE", True)
    monkeypatch.setattr(data_utils, "plt", fake_plt)

    sub = data_subset(bsai_data, ["AGGA", "CAGG"])
    ax, im = plot_data(sub, figwidth=5.0, colorbar=True, plot_color="viridis", show_values=True)

    assert fake_plt.subplots_calls == [(1, (5.0, 5.0))]
    assert im == {"shape": (4, 4), "cmap": "viridis"}
    expected_values = np.log10(np.maximum(0.5, sub.to_numpy(dtype=float)[::-1]))
    assert np.allclose(ax.im_data, expected_values)
    assert len(ax.figure.colorbars) == 1
    assert ax.hlines == [0, 1, 2, 3]
    assert ax.vlines == [0, 1, 2, 3]
    assert len(ax.texts) == 16
    assert ax.xaxis.tick_top_called is True
    assert ax.xticklabels == ["AGGA", "TCCT", "CAGG", "CCTG"]
    assert ax.yticklabels == ["CCTG", "CAGG", "TCCT", "AGGA"]
    assert ax.xlim_right == pytest.approx(3.5)
    assert ax.ylim == pytest.approx((-0.5, 3.5))

    # Exercise explicit ax, colorbar=False, and show_counts=True branch.
    explicit_ax = _FakeAxes()
    ax2, _ = plot_data(sub, ax=explicit_ax, colorbar=False, show_counts=True)
    assert ax2 is explicit_ax
    assert len(fake_plt.subplots_calls) == 1
    assert explicit_ax.figure.colorbars == []
    assert len(explicit_ax.texts) == 16
    assert any(text == "789" for _, _, text in explicit_ax.texts)
