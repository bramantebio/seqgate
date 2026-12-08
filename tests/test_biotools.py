"""Unit and regression tests for seqgate.utils.biotools."""

import pytest

from seqgate.utils.biotools import (
    gc_content,
    get_distinct_overhangs,
    is_palindromic,
    list_overhangs,
    memo_reverse_complement,
    reverse_complement,
    sequences_differences,
    sequences_differences_array,
)
from seqgate.utils.data_utils import is_palyndromic


def test_sequences_differences_counts_mismatches() -> None:
    """Hamming distance works cleanly on NumPy 1.24+ and NumPy 2.x."""
    assert sequences_differences("AAAA", "AAAA") == 0
    assert sequences_differences("AAAA", "AAAT") == 1
    assert sequences_differences("ACGT", "TGCA") == 4
    assert sequences_differences("AAA", "AAT") == 1


def test_sequences_differences_array_is_elementwise() -> None:
    arr = sequences_differences_array("ACGT", "ACTT")
    assert list(arr) == [False, False, True, False]


def test_sequences_differences_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same-size"):
        sequences_differences("AAA", "AAAA")


def test_reverse_complement_is_correct() -> None:
    assert reverse_complement("ATGC") == "GCAT"
    assert reverse_complement("atgc") == "GCAT"
    assert reverse_complement("GGA") == "TCC"
    assert memo_reverse_complement("AATG") == "CATT"


def test_reverse_complement_rejects_invalid_base() -> None:
    with pytest.raises(ValueError, match="Invalid DNA nucleotide"):
        reverse_complement("ATGN")


def test_is_palindromic_checks_dna_reverse_complement() -> None:
    # True DNA palindromes (equal their own reverse complement)
    for pal in ("AATT", "ACGT", "CATG", "CGCG", "CTAG", "GATC", "GCGC", "TATA", "TGCA"):
        assert is_palindromic(pal) is True
        assert is_palyndromic(pal) is True

    # String palindromes that are NOT DNA palindromes
    for non_pal in ("AAAA", "ACCA", "ATTA", "CGGC", "GAAG", "TGGT"):
        assert is_palindromic(non_pal) is False

    # Ordinary non-palindromic 4-mers and all 3-mers
    assert is_palindromic("ATGC") is False
    assert is_palindromic("AGGA") is False
    for tri in list_overhangs(3):
        assert is_palindromic(tri) is False


def test_get_distinct_overhangs_four_bp_is_120_canonical_pairs() -> None:
    distinct = get_distinct_overhangs(4)
    # 256 total 4-mers minus 16 DNA palindromes, divided by 2 strands = 120
    assert len(distinct) == 120
    distinct_set = set(distinct)
    for oh in distinct:
        assert not is_palindromic(oh)
        rc = reverse_complement(oh)
        assert oh < rc
        assert rc not in distinct_set


def test_get_distinct_overhangs_three_bp_is_32_canonical_pairs() -> None:
    distinct = get_distinct_overhangs(3)
    # 64 total 3-mers, 0 DNA palindromes, divided by 2 strands = 32
    assert len(distinct) == 32
    distinct_set = set(distinct)
    for oh in distinct:
        assert not is_palindromic(oh)
        rc = reverse_complement(oh)
        assert oh < rc
        assert rc not in distinct_set


def test_list_overhangs_passes_strings_to_filters() -> None:
    gc_half = list_overhangs(4, filters=[lambda oh: isinstance(oh, str) and gc_content(oh) == 0.5])
    assert len(gc_half) == 96
    assert all(gc_content(oh) == 0.5 for oh in gc_half)


def test_gc_content() -> None:
    assert gc_content("AAAA") == 0.0
    assert gc_content("GCGC") == 1.0
    assert gc_content("AGGA") == 0.5
    with pytest.raises(ValueError, match="empty"):
        gc_content("")


def test_list_and_distinct_overhangs_reject_non_positive_size() -> None:
    for invalid_size in (0, -1, -4):
        with pytest.raises(ValueError, match="must be positive"):
            list_overhangs(invalid_size)
        with pytest.raises(ValueError, match="must be positive"):
            get_distinct_overhangs(invalid_size)
