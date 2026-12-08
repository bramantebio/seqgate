"""seqgate — Golden Gate assembly overhang selection and ligation fidelity optimization."""

from seqgate.annealing_data import DATA_FILES, annealing_data, get_annealing_matrix
from seqgate.overhang_selector import OverhangCandidate, OverhangsSelector
from seqgate.simulated_annealing_optimizer import SimulatedAnnealingOptimizer, optimize_overhang_set
from seqgate.utils.biotools import (
    gc_content,
    get_distinct_overhangs,
    is_palindromic,
    reverse_complement,
)
from seqgate.utils.data_utils import (
    calculate_probabilities,
    calculate_set_fidelity,
    cross_annealing,
    cross_annealings,
    data_subset,
    relative_self_annealings,
)

__version__ = "0.1.0"

__all__ = [
    "DATA_FILES",
    "OverhangCandidate",
    "OverhangsSelector",
    "SimulatedAnnealingOptimizer",
    "__version__",
    "annealing_data",
    "calculate_probabilities",
    "calculate_set_fidelity",
    "cross_annealing",
    "cross_annealings",
    "data_subset",
    "gc_content",
    "get_annealing_matrix",
    "get_distinct_overhangs",
    "is_palindromic",
    "optimize_overhang_set",
    "relative_self_annealings",
    "reverse_complement",
]
