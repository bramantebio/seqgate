"""Graph-clique overhang compatibility search (derived from Edinburgh Genome Foundry goldenhinges)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Literal, TypeVar

import networkx as nx
import numpy as np

from seqgate.utils.biotools import (
    gc_content,
    list_overhangs,
    memo_reverse_complement,
    sequences_differences,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

T = TypeVar("T")


def find_large_compatible_subset(
    all_elements: Sequence[T],
    mandatory_elements: Sequence[T] = (),
    compatibility_conditions: Sequence[Callable[[T, T], bool]] = (),
    elements_filters: Sequence[Callable[[T], bool]] = (),
    solution_validity_conditions: Sequence[Callable[[list[T]], bool]] = (),
    score: Literal["subset_size"] | Callable[[list[T]], float] = "subset_size",
    n_solutions_considered: int | None = 5000,
    progress_bar: bool = False,
    randomize: bool = False,
    random_seed: int | None = None,
) -> list[T]:
    """Return a maximal subset of ``all_elements`` where all elements are valid and mutually compatible."""
    if n_solutions_considered is not None and n_solutions_considered < 0:
        raise ValueError(f"n_solutions_considered must be non-negative, got {n_solutions_considered}")
    if randomize and n_solutions_considered is None:
        raise ValueError("n_solutions_considered must be an integer when randomize=True.")
    score_fn: Callable[[list[T]], float] = (lambda subset: float(len(subset))) if score == "subset_size" else score

    def elements_are_compatible(e1: T, e2: T) -> bool:
        return all(test(e1, e2) for test in compatibility_conditions)

    def compatible_with_all_mandatory(element: T) -> bool:
        return all(elements_are_compatible(element, m) for m in mandatory_elements if m != element)

    all_filters: list[Callable[[T], bool]] = [*elements_filters, compatible_with_all_mandatory]

    def element_is_valid(element: T) -> bool:
        return all(fl(element) for fl in all_filters)

    def solution_is_valid(elements_set: list[T]) -> bool:
        return all(test(elements_set) for test in solution_validity_conditions)

    filtered_elements = [el for el in all_elements if element_is_valid(el)]

    wrong_mandatories = [m for m in mandatory_elements if m not in filtered_elements]
    if wrong_mandatories:
        raise ValueError(f"These mandatory elements do not satisfy all constraints: {wrong_mandatories}")

    graph: nx.Graph[T] = nx.Graph()
    graph.add_nodes_from(filtered_elements)
    n_filtered = len(filtered_elements)
    edge_pairs: Iterable[tuple[T, T]] = itertools.combinations(filtered_elements, 2)
    if progress_bar and tqdm is not None:
        edge_pairs = tqdm(edge_pairs, desc="Computing graph edges", total=n_filtered * (n_filtered - 1) // 2)
    for e1, e2 in edge_pairs:
        if elements_are_compatible(e1, e2):
            graph.add_edge(e1, e2)

    best_solution: list[T] = []
    best_score: float | None = None
    cliques_iterator: Iterator[list[T]]
    if randomize:
        assert n_solutions_considered is not None
        max_samples = n_solutions_considered
        rng = np.random.default_rng(random_seed)
        ind_to_oh: dict[int, T] = dict(enumerate(graph.nodes()))
        oh_to_ind: dict[T, int] = {oh: i for i, oh in ind_to_oh.items()}
        int_edges = [(oh_to_ind[n1], oh_to_ind[n2]) for n1, n2 in graph.edges()]
        n_nodes = len(ind_to_oh)

        def cliques_generator() -> Iterator[list[T]]:
            if n_nodes == 0:
                return
            for _ in range(max_samples):
                permutation = rng.permutation(n_nodes)
                antipermutation = np.argsort(permutation)
                new_graph: nx.Graph[int] = nx.Graph()
                new_graph.add_nodes_from(range(n_nodes))
                new_graph.add_edges_from((int(permutation[n1]), int(permutation[n2])) for n1, n2 in int_edges)
                for clique in nx.find_cliques(new_graph):
                    yield [ind_to_oh[int(antipermutation[i])] for i in clique]
                    break

        cliques_iterator = cliques_generator()
    else:
        cliques_iterator = nx.find_cliques(graph)

    enumerated: Iterable[tuple[int, list[T]]] = enumerate(cliques_iterator)
    if progress_bar and tqdm is not None:
        enumerated = tqdm(enumerated, desc="Exploring graph cliques", total=n_solutions_considered)

    for i, clique in enumerated:
        if n_solutions_considered is not None and i >= n_solutions_considered:
            break
        if solution_is_valid(clique):
            clique_score = score_fn(clique)
            if best_score is None or clique_score > best_score:
                best_solution = clique
                best_score = clique_score

    return best_solution


def find_compatible_overhangs(
    overhangs_size: int = 4,
    mandatory_overhangs: Sequence[str] = (),
    forbidden_overhangs: Iterable[str] = (),
    min_gc_content: float = 0.0,
    max_gc_content: float = 1.0,
    min_overhangs_differences: int = 2,
    min_reverse_overhangs_differences: int = 2,
    elements_filters: Sequence[Callable[[str], bool]] = (),
    compatibility_conditions: Sequence[Callable[[str, str], bool]] = (),
    solution_validity_conditions: Sequence[Callable[[list[str]], bool]] = (),
    n_solutions_considered: int | None = 5000,
    score: Literal["subset_size"] | Callable[[list[str]], float] = "subset_size",
    progress_bar: bool = False,
    randomize: bool = False,
    random_seed: int | None = None,
) -> list[str]:
    """Return a list of mutually compatible overhangs for Golden Gate assembly."""
    forbidden_set = {oh.upper() for oh in forbidden_overhangs}
    mandatory_list = [oh.upper() for oh in mandatory_overhangs]
    all_elements = list_overhangs(overhangs_size)

    filters: list[Callable[[str], bool]] = [
        *elements_filters,
        lambda e: e not in forbidden_set,
        lambda e: min_gc_content <= gc_content(e) <= max_gc_content,
        lambda e: sequences_differences(e, memo_reverse_complement(e)) >= min_reverse_overhangs_differences,
    ]
    compat: list[Callable[[str, str], bool]] = [
        *compatibility_conditions,
        lambda e1, e2: sequences_differences(e1, e2) >= min_overhangs_differences,
        lambda e1, e2: sequences_differences(e1, memo_reverse_complement(e2)) >= min_reverse_overhangs_differences,
    ]

    return find_large_compatible_subset(
        all_elements,
        mandatory_elements=mandatory_list,
        elements_filters=filters,
        compatibility_conditions=compat,
        solution_validity_conditions=solution_validity_conditions,
        n_solutions_considered=n_solutions_considered,
        score=score,
        progress_bar=progress_bar,
        randomize=randomize,
        random_seed=random_seed,
    )
