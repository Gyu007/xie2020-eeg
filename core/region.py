"""전극 채널 범위(영역) 정의
"""

from typing import List
import numpy as np


# Whole(전체 채널): 63 Ch | Posterior(두정-후두): 37 Ch | Anterior(전두-두정): 35 Ch
# Frontal(전두): 24 Ch | Cental(중앙): 7 Ch | Parietal(두정): 16 Ch | Temporal(측두): 8 Ch | Occipital(후두): 8 Ch
WHOLE = [
    "FP1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1", "PZ", "P3", "P7",
    "O1", "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2",
    "F4", "F8", "FP2", "AF7", "AF3", "AFZ", "F1", "F5", "FT7", "FC3", "FCz", "C1", "C5", "TP7",
    "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6", "P2", "CPZ", "CP4", "TP8", "C6",
    "C2", "FC4", "FT8", "F6", "F2", "AF4", "AF8",
]

POSTERIOR = [
    "C3", "T7", "TP9", "CP5", "CP1", "PZ", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10", "CP6",
    "CP2", "Cz", "C4", "T8", "C1", "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4",
    "PO8", "P6", "P2", "CPZ", "CP4", "TP8", "C6", "C2",
]

ANTERIOR = [
    "FP1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "Cz", "C4", "T8", "FT10", "FC6", "FC2",
    "F4", "F8", "FP2", "AF7", "AF3", "AFZ", "F1", "F5", "FT7", "FC3", "FCz", "C1", "C5", "C6",
    "C2", "FC4", "FT8", "F6", "F2", "AF4", "AF8",
]

FRONTAL = [
    "FP1", "F3", "F7", "FC5", "FC1", "FC6", "FC2", "F4", "F8", "FP2", "AF7", "AF3", "AFZ", "F1",
    "F5", "FT7", "FC3", "FCz", "FC4", "FT8", "F6", "F2", "AF4", "AF8",
]

CENTRAL = [
    "C3", "Cz", "C4", "C1", "C5", "C6", "C2",
]

PARIETAL  = [
    "CP5", "CP1", "PZ", "P3", "P7", "P4", "P8", "CP6", "CP2", "CP3", "P1", "P5", "P6", "P2", "CPZ", "CP4",
]

TEMPORAL = [
    "FT9", "T7", "TP9", "TP10", "T8", "FT10", "TP7", "TP8",
]

OCCIPITAL = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
]


SCOPE_CHANNELS = {
    "whole": WHOLE, "anterior": ANTERIOR, "posterior": POSTERIOR,
    "frontal": FRONTAL, "central": CENTRAL, "parietal": PARIETAL, "temporal": TEMPORAL, "occipital": OCCIPITAL,
}
SCOPES = ["whole", "anterior", "posterior"]
LOBE_SCOPES = ["frontal", "central", "parietal", "temporal", "occipital"]
ALL_SCOPES = tuple(SCOPE_CHANNELS)


def scope_channel_indices(channel_names: List[str], scope: str) -> np.ndarray:
    """``scope``의 전극들이 ``channel_names``에서 몇 번째인지 돌려준다 (channel_names 순서대로).

    목록의 전극이 데이터에 하나라도 없으면 몽타주가 다른 것이므로 멈춘다.
    """
    if scope not in SCOPE_CHANNELS:
        raise ValueError(f"scope must be one of {ALL_SCOPES}, got {scope!r}")
    wanted = SCOPE_CHANNELS[scope]
    missing = [name for name in wanted if name not in channel_names]
    if missing:
        raise ValueError(f"{scope}: electrodes not found in the data: {missing}")
    return np.asarray(sorted(channel_names.index(name) for name in wanted), dtype=int)
