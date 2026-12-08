"""Bundled empirical T4 DNA ligase and Type IIS ligation fidelity matrices."""

from __future__ import annotations

import importlib.resources
import logging

import pandas as pd

logger = logging.getLogger(__name__)

DATA_FILES: dict[str, dict[str, str]] = {
    "25C": {
        "01h": "T4_01h_25C.csv",
        "18h": "T4_18h_25C.csv",
    },
    "37C": {
        "01h": "T4_01h_37C.csv",
        "18h": "T4_18h_37C.csv",
        "BsaI": "BsaI-HFv2.csv",
        "BsmBI": "BsmBI-v2.csv",
        "Esp3I": "Esp3I.csv",
        "BbsI": "BbsI-HF.csv",
        "SapI": "SapI.csv",
    },
}


def load_annealing_data() -> dict[str, dict[str, pd.DataFrame]]:
    """Load all bundled ligation fidelity CSV matrices keyed by temperature and condition/enzyme."""
    resource_root = importlib.resources.files("seqgate.resources")
    loaded: dict[str, dict[str, pd.DataFrame]] = {}
    for temperature, files_by_condition in DATA_FILES.items():
        loaded[temperature] = {}
        for condition, filename in files_by_condition.items():
            resource = resource_root.joinpath(filename)
            with resource.open("r", encoding="utf-8") as handle:
                loaded[temperature][condition] = pd.read_csv(handle, index_col="Overhang")
    return loaded


annealing_data: dict[str, dict[str, pd.DataFrame]] = load_annealing_data()


def get_annealing_matrix(enzyme: str = "BsaI", temperature: str = "37C") -> pd.DataFrame:
    """Return a bundled ligation fidelity matrix for a given enzyme/condition and temperature.

    Parameters
    ----------
    enzyme : str
        Condition or enzyme key (e.g. ``"BsaI"``, ``"BsmBI"``, ``"BbsI"``, ``"Esp3I"``,
        ``"SapI"``, ``"01h"``, ``"18h"``).
    temperature : str
        Reaction temperature key (``"37C"`` or ``"25C"``).
    """
    if temperature not in annealing_data:
        available_temps = ", ".join(sorted(annealing_data))
        raise ValueError(f"Invalid temperature {temperature!r}. Available temperatures: {available_temps}")
    if enzyme not in annealing_data[temperature]:
        available_enzymes = ", ".join(sorted(annealing_data[temperature]))
        raise ValueError(
            f"Invalid enzyme/condition {enzyme!r} for temperature {temperature!r}. Available: {available_enzymes}"
        )
    return annealing_data[temperature][enzyme]
