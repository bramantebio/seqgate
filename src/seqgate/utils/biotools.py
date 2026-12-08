"""DNA overhang sequence helpers (derived in part from Edinburgh Genome Foundry goldenhinges)."""

from __future__ import annotations

import itertools as itt
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

COMPLEMENTS: dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}


def reverse_complement(sequence: str) -> str:
    """Return the reverse complement of a DNA sequence.

    For example, ``reverse_complement("ATGC")`` returns ``"GCAT"``.
    """
    upper = sequence.upper()
    try:
        return "".join(COMPLEMENTS[c] for c in upper[::-1])
    except KeyError as exc:
        raise ValueError(f"Invalid DNA nucleotide {exc.args[0]!r} in sequence {sequence!r}") from None


@lru_cache(maxsize=4096)
def memo_reverse_complement(sequence: str) -> str:
    """Memoized version of :func:`reverse_complement`."""
    return reverse_complement(sequence)


def is_palindromic(sequence: str) -> bool:
    """Return ``True`` if ``sequence`` equals its own DNA reverse complement (e.g. ``"AATT"``, ``"GATC"``)."""
    upper = sequence.upper()
    return upper == memo_reverse_complement(upper)


def gc_content(sequence: str) -> float:
    """Return the GC fraction of ``sequence`` in ``[0.0, 1.0]``."""
    if not sequence:
        raise ValueError("Cannot compute GC content of an empty sequence.")
    upper = sequence.upper()
    return sum(1 for c in upper if c in "GC") / len(upper)


def sequences_differences_array(seq1: str, seq2: str) -> NDArray[np.bool_]:
    """Return a boolean array with ``True`` where ``seq1`` and ``seq2`` differ."""
    if len(seq1) != len(seq2):
        raise ValueError(f"Only use on same-size sequences ({len(seq1)}, {len(seq2)})")
    arr1 = np.frombuffer(seq1.upper().encode("ascii"), dtype=np.uint8)
    arr2 = np.frombuffer(seq2.upper().encode("ascii"), dtype=np.uint8)
    return np.asarray(arr1 != arr2, dtype=np.bool_)


def sequences_differences(seq1: str, seq2: str) -> int:
    """Return the Hamming distance (number of differing nucleotides) between ``seq1`` and ``seq2``."""
    return int(sequences_differences_array(seq1, seq2).sum())


def list_overhangs(
    overhang_size: int = 4,
    filters: Sequence[Callable[[str], bool]] = (),
) -> list[str]:
    """Return all ATGC overhangs of length ``overhang_size`` passing every predicate in ``filters``."""
    if overhang_size <= 0:
        raise ValueError(f"overhang_size must be positive, got {overhang_size}")
    return [
        oh
        for oh in ("".join(chars) for chars in itt.product("ATGC", repeat=overhang_size))
        if all(fl(oh) for fl in filters)
    ]


def get_distinct_overhangs(overhang_size: int = 4) -> list[str]:
    """Return the sorted canonical non-palindromic Watson-Crick overhang representatives.

    For each non-palindromic overhang pair ``{o, reverse_complement(o)}``, only the
    lexicographically smaller strand is kept. Palindromic overhangs (where
    ``o == reverse_complement(o)``) are excluded.

    - ``overhang_size=4`` yields 120 canonical 4-bp overhangs (``(256 - 16) / 2``).
    - ``overhang_size=3`` yields 32 canonical 3-bp overhangs (``64 / 2``; no 3-mer is a DNA palindrome).
    """
    if overhang_size <= 0:
        raise ValueError(f"overhang_size must be positive, got {overhang_size}")
    distinct: list[str] = []
    for chars in itt.product("ACGT", repeat=overhang_size):
        overhang = "".join(chars)
        rc = memo_reverse_complement(overhang)
        if overhang < rc:
            distinct.append(overhang)
    return distinct
