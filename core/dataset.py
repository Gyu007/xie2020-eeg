import numpy as np
from typing import Dict, Sequence, Set

def sensor_family(channel_name: str) -> str:
    """Return the conventional sensor-family prefix used by the Xie montage."""
    normalized = channel_name.upper()
    for family in ("FP", "AF", "FT", "FC", "CP", "TP", "PO"):
        if normalized.startswith(family):
            return family
    for family in ("F", "T", "C", "P", "O"):
        if normalized.startswith(family):
            return family
    raise ValueError(f"Unrecognized EEG channel family: {channel_name}")

def select_channel_indices(channel_names: Sequence[str], scope: str) -> np.ndarray:
    """Select the whole-scalp, anterior, or posterior Xie sensor ROI."""
    if scope == "whole":
        return np.arange(len(channel_names), dtype=np.int64)
    region_families: Dict[str, Set[str]] = {
        "anterior": {"FP", "AF", "F", "FT", "FC", "T", "C"},
        "posterior": {"C", "T", "CP", "P", "TP", "PO", "O"},
    }
    if scope not in region_families:
        raise ValueError("scope must be whole, anterior, or posterior")
    indices = np.asarray(
        [
            index
            for index, channel_name in enumerate(channel_names)
            if sensor_family(str(channel_name)) in region_families[scope]
        ],
        dtype=np.int64,
    )
    expected_counts: Dict[str, int] = {"anterior": 35, "posterior": 37}
    if len(channel_names) == 63 and len(indices) != expected_counts[scope]:
        raise ValueError(
            f"The Xie {scope} ROI must contain {expected_counts[scope]} sensors, "
            f"got {len(indices)}"
        )
    return indices