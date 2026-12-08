"""Ligation fidelity scoring and matrix utilities (derived in part from Edinburgh Genome Foundry tatapov)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any, SupportsFloat, TypeVar, cast

import numpy as np
import pandas as pd

from seqgate.utils.biotools import is_palindromic, memo_reverse_complement

try:
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    plt = None
    MATPLOTLIB_AVAILABLE = False

T = TypeVar("T")


def uniquify_list(list_to_uniquify: Sequence[T]) -> list[T]:
    """Return unique elements from ``list_to_uniquify`` while preserving first-seen order."""
    return list(dict.fromkeys(list_to_uniquify))


def reverse_complement(seq: str) -> str:
    """Return the DNA reverse complement of ``seq``."""
    return memo_reverse_complement(seq)


# Backward-compatibility alias for the upstream tatapov spelling.
is_palyndromic = is_palindromic


def _infer_overhang_size(dataframe: pd.DataFrame) -> int:
    """Infer overhang length (e.g. 3 for SapI, 4 for BsaI) from a ligation matrix."""
    if len(dataframe.index) == 0:
        raise ValueError("Annealing dataframe is empty.")
    return len(str(dataframe.index[0]))


def _cell_float(dataframe: pd.DataFrame, row: str, col: str) -> float:
    """Read a numeric scalar cell from a ligation matrix dataframe as a Python float."""
    return float(cast(SupportsFloat, dataframe.at[row, col]))


def standardize_overhang(oh: str) -> str:
    """Return the canonical lexicographically smaller strand of ``{oh, reverse_complement(oh)}``."""
    upper = oh.upper()
    return min(upper, reverse_complement(upper))


def standardize_overhang_pair(pair: tuple[str, str]) -> tuple[str, str]:
    """Return the canonical sorted tuple of two standardized overhangs."""
    oh1, oh2 = standardize_overhang(pair[0]), standardize_overhang(pair[1])
    return (oh1, oh2) if oh1 <= oh2 else (oh2, oh1)


def list_overhangs(
    overhang_size: int = 4,
    standard_overhangs_only: bool = False,
    non_palindromic: bool = True,
    *,
    non_palyndromic: bool | None = None,
) -> list[str]:
    """List overhangs of length ``overhang_size`` in lexicographical ACGT order.

    Parameters
    ----------
    overhang_size : int
        Length of overhangs (4 for BsaI/BsmBI/BbsI/Esp3I/T4, 3 for SapI).
    standard_overhangs_only : bool
        If ``True``, return only canonical strand representatives (``min(oh, rc(oh))``).
    non_palindromic : bool
        If ``True``, exclude DNA palindromes (where ``oh == reverse_complement(oh)``).
    non_palyndromic : bool | None
        Deprecated alias for ``non_palindromic``.
    """
    if overhang_size <= 0:
        raise ValueError(f"overhang_size must be positive, got {overhang_size}")
    exclude_palindromes = non_palindromic if non_palyndromic is None else non_palyndromic
    overhangs = ["".join(o) for o in itertools.product("ACGT", repeat=overhang_size)]
    if standard_overhangs_only:
        overhangs = sorted({standardize_overhang(o) for o in overhangs})
    if exclude_palindromes:
        overhangs = [o for o in overhangs if not is_palindromic(o)]
    return overhangs


def data_subset(
    dataframe: pd.DataFrame,
    overhangs: Sequence[str],
    add_reverse: bool = True,
) -> pd.DataFrame:
    """Restrict a ligation fidelity dataframe to a subset of overhangs.

    Parameters
    ----------
    dataframe : pd.DataFrame
        A ligation fidelity dataframe, e.g. ``annealing_data["37C"]["BsaI"]``.
    overhangs : Sequence[str]
        Overhang sequences to retain.
    add_reverse : bool
        If ``True`` (recommended), reverse complements of ``overhangs`` are also kept.
    """
    selected = [oh.upper() for oh in overhangs]
    if add_reverse:
        reverses = [reverse_complement(o) for o in selected]
        interleaved = [item for pair in zip(selected, reverses, strict=True) for item in pair]
        selected = uniquify_list(interleaved)
    result: pd.DataFrame = dataframe.loc[selected, selected]
    return result


def plot_data(
    df: pd.DataFrame,
    ax: Any = None,
    colorbar: bool = True,
    figwidth: float | None = None,
    plot_color: str = "Blues",
    show_values: bool = False,
    show_counts: bool = False,
) -> tuple[Any, Any]:
    """Plot a (restricted) ligation fidelity dataframe. Requires ``seqgate[plot]`` (matplotlib)."""
    if not MATPLOTLIB_AVAILABLE or plt is None:
        raise ImportError("Install matplotlib (`pip install seqgate[plot]`) to use plot_data.")
    if ax is None:
        _, ax = plt.subplots(1, figsize=(figwidth, figwidth) if figwidth else None)
    raw_values = df.to_numpy(dtype=float)[::-1]
    values = np.log10(np.maximum(0.5, raw_values))
    im = ax.imshow(values, cmap=plot_color)
    if colorbar:
        ax.figure.colorbar(im, label="log10( occurrences )")
    for i in range(len(df)):
        ax.axhline(i, ls="--", alpha=0.3)
        ax.axvline(i, ls="--", alpha=0.3)

    if show_values or show_counts:
        for i in range(len(df)):
            for j in range(len(df.columns)):
                if show_values:
                    ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color="w")
                elif show_counts:
                    count = raw_values[i, j]
                    ax.text(j, i, f"{count:.0f}", ha="center", va="center", color="w")

    xtick_labels = df.columns
    ax.set_xticks(range(len(xtick_labels)))
    ax.set_xticklabels(xtick_labels, rotation=90)
    ax.xaxis.tick_top()
    ax.set_xlim(right=len(xtick_labels) - 0.5)

    ytick_labels = df.index[::-1]
    ax.set_yticks(range(len(ytick_labels)))
    ax.set_yticklabels(ytick_labels)
    ax.set_ylim(-0.5, len(ytick_labels) - 0.5)
    return ax, im


def relative_self_annealings(
    annealing_data: pd.DataFrame,
    standardize_overhangs: bool = False,
    ignore_palindromes: bool = True,
    *,
    ignore_palyndroms: bool | None = None,
) -> dict[str, float]:
    """Return Watson-Crick self-annealing counts normalized to the maximum in ``annealing_data``.

    Automatically infers overhang length from ``annealing_data`` (3-bp for SapI, 4-bp for
    BsaI/BsmBI/BbsI/Esp3I/T4).
    """
    oh_size = _infer_overhang_size(annealing_data)
    exclude_palindromes = ignore_palindromes if ignore_palyndroms is None else ignore_palyndroms
    overhangs = list_overhangs(
        overhang_size=oh_size,
        standard_overhangs_only=standardize_overhangs,
        non_palindromic=exclude_palindromes,
    )
    self_annealings: dict[str, float] = {
        oh: _cell_float(annealing_data, oh, reverse_complement(oh)) for oh in overhangs
    }
    max_self_annealing = max(self_annealings.values()) if self_annealings else 0.0
    if max_self_annealing > 0.0:
        for oh in self_annealings:
            self_annealings[oh] /= max_self_annealing
    return self_annealings


def cross_annealing(annealing_data: pd.DataFrame, overhangs: Sequence[str]) -> float:
    """Return the fraction of off-target (cross-annealing) counts within a group of overhangs."""
    expanded = [oh.upper() for oh in overhangs] + [reverse_complement(oh) for oh in overhangs]
    self_sum = 0.0
    cross_sum = 0.0
    for oh1, oh2 in itertools.combinations(expanded, 2):
        count = _cell_float(annealing_data, oh1, oh2)
        if oh1 == reverse_complement(oh2):
            self_sum += count
        else:
            cross_sum += count
    total = self_sum + cross_sum
    return cross_sum / total if total > 0.0 else 0.0


def cross_annealings(annealing_data: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Compute symmetric pairwise cross-annealing fractions for all non-palindromic overhang pairs.

    Automatically infers overhang length from ``annealing_data`` (3-bp for SapI, 4-bp for
    BsaI/BsmBI/BbsI/Esp3I/T4).
    """
    oh_size = _infer_overhang_size(annealing_data)
    overhangs = list_overhangs(overhang_size=oh_size, standard_overhangs_only=False, non_palindromic=True)
    # Index into a dense square NumPy array ordered by `overhangs` for fast pairwise evaluation.
    reindexed = annealing_data.loc[overhangs, overhangs].to_numpy(dtype=float)
    oh_to_idx = {oh: i for i, oh in enumerate(overhangs)}
    rc_idx = [oh_to_idx[reverse_complement(oh)] for oh in overhangs]

    n = len(overhangs)
    result: dict[tuple[str, str], float] = {}
    for i in range(n):
        oh1 = overhangs[i]
        rc1 = rc_idx[i]
        for j in range(i + 1, n):
            oh2 = overhangs[j]
            rc2 = rc_idx[j]
            # Pairs among expanded = [i, j, rc1, rc2]:
            # (i, j), (i, rc1), (i, rc2), (j, rc1), (j, rc2), (rc1, rc2)
            # Matches cross_annealing([oh1, oh2]) exactly, including when oh2 == rc(oh1).
            self_sum = 0.0
            cross_sum = 0.0
            for a, b in ((i, j), (i, rc1), (i, rc2), (j, rc1), (j, rc2), (rc1, rc2)):
                val = float(reindexed[a, b])
                if a == rc_idx[b]:
                    self_sum += val
                else:
                    cross_sum += val
            total = self_sum + cross_sum
            frac = cross_sum / total if total > 0.0 else 0.0
            result[(oh1, oh2)] = frac
            result[(oh2, oh1)] = frac
    return result


def calculate_probabilities(
    annealing_data: pd.DataFrame,
    overhangs: Sequence[str],
) -> dict[str, float]:
    """Calculate the strand-orientation-invariant ligation probability for each overhang junction.

    Models an equimolar one-pot Golden Gate reaction where each junction ``oh`` contributes both
    of its complementary sticky ends ``(oh, rc(oh))`` to the reaction pool multiset ``E``.
    For a junction ``(oh, oh_rc)``:

    .. math::

        p(\\text{oh}) = \\frac{M[\\text{oh}, \\text{oh\\_rc}] + M[\\text{oh\\_rc}, \\text{oh}]}
        {\\sum_{x \\in E} M[\\text{oh}, x] + \\sum_{x \\in E} M[\\text{oh\\_rc}, x]}

    This formulation is:
    - **Strand-orientation invariant**: replacing any overhang with its reverse complement yields
      the exact same junction probability and overall fidelity.
    - **Stoichiometrically exact for palindromes**: a palindromic junction ``oh == rc(oh)``
      contributes two identical sticky ends to ``E``, capping its maximum correct-orientation
      fidelity at ``0.5``.
    - **Collision-aware**: passing duplicate overhangs (``["AATG", "AATG"]``) or reverse-complement
      pairs (``["AATG", "CATT"]``) doubles those ends in ``E`` and penalizes fidelity accordingly.
    """
    if not overhangs:
        return {}

    normalized = [oh.upper() for oh in overhangs]
    oh_size = _infer_overhang_size(annealing_data)
    valid_labels = set(annealing_data.index)

    pool: list[str] = []
    for oh in normalized:
        if len(oh) != oh_size:
            raise ValueError(
                f"Overhang {oh!r} has length {len(oh)}, but the annealing matrix expects length {oh_size}."
            )
        if oh not in valid_labels:
            raise ValueError(f"Overhang {oh!r} is not present in the annealing matrix.")
        oh_rc = reverse_complement(oh)
        pool.append(oh)
        pool.append(oh_rc)

    probabilities: dict[str, float] = {}
    for oh in normalized:
        if oh in probabilities:
            continue
        oh_rc = reverse_complement(oh)
        correct = _cell_float(annealing_data, oh, oh_rc) + _cell_float(annealing_data, oh_rc, oh)
        total = sum((_cell_float(annealing_data, oh, x) for x in pool), 0.0) + sum(
            (_cell_float(annealing_data, oh_rc, x) for x in pool), 0.0
        )
        probabilities[oh] = correct / total if total > 0.0 else 0.0

    return probabilities


def calculate_set_fidelity(
    annealing_data: pd.DataFrame,
    overhangs: Sequence[str],
) -> tuple[float, dict[str, float]]:
    """Calculate the overall ligation fidelity of an overhang set as the product of junction probabilities.

    Parameters
    ----------
    annealing_data : pd.DataFrame
        Empirical ligation count matrix (e.g. ``annealing_data["37C"]["BsaI"]``).
    overhangs : Sequence[str]
        Overhang sequences representing the junctions in the assembly.

    Returns
    -------
    tuple[float, dict[str, float]]
        ``(overall_fidelity, probabilities)`` where ``overall_fidelity`` is the product of each
        junction's probability in ``overhangs`` and ``probabilities`` maps each unique overhang to
        its individual junction probability.
    """
    if not overhangs:
        return 1.0, {}
    normalized = [oh.upper() for oh in overhangs]
    probabilities = calculate_probabilities(annealing_data, normalized)
    overall_fidelity = float(np.prod([probabilities[oh] for oh in normalized]))
    return overall_fidelity, probabilities
