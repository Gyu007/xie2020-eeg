"""분류 학습 입력: TFR 또는 전압 전처리 결과를 시행 x 채널 x 시간 배열로 읽는다.

- TFR (``data/PreprocTFR``): 대역 안의 주파수를 평균한다 (50 Hz).
- 전압 (``data/PreprocVoltage``, 100 Hz, epoch 전체 저장): 시행마다 영위상 Butterworth
  대역통과를 epoch 전체에 건 뒤 시간 구간을 자른다. 필터 전에 epoch 양 끝을 거울 반사로
  늘려(pad_seconds) 가장자리 왜곡을 줄인다. 필터 계수는 정해진 값이고 시행마다 따로
  적용되므로 다른 시행(test 포함)의 정보가 섞이지 않는다.

``load_task_input``은 과제별 시간 구간 [tmin, tmax)만 골라 63채널 전부를 ``TaskInput``으로
돌려주고, ``restrict_scope``로 채널 범위(whole/anterior/posterior)를 고른다. 한 번 읽은 입력으로
여러 범위를 학습할 수 있게 둘을 나눴다. 라벨은 조건 번호(0=apple ... 11=hand)다.

``load_band_task``는 교차 과제 분석(script/run_cross_task.py)용으로, TFR을 조건 x 시행 x 채널 x 시간으로
대역 평균한다.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings
import numpy as np
import scipy.signal as sg
from ..preprocessing import BAND_RANGES, load_preprocessed
from ..region import scope_channel_indices

METHODS = ("tfr", "voltage")
TASKS = ("per", "img")
BANDS = ("theta", "alpha", "beta")  # 교차 과제 분석(TFR)의 대역. 순서가 seed 번호에 쓰이므로 바꾸지 않는다


@dataclass
class TaskInput:
    """참가자 한 명, 과제 하나의 분류 입력."""

    x: np.ndarray                 # 시행 x 채널 x 시간 (float32)
    y: np.ndarray                 # 시행별 조건 번호 (int64)
    times: np.ndarray             # 고른 시간축 (s)
    channel_names: List[str]
    sfreq: float                  # 시간축 표본화율 (Hz)
    trials_per_class: int
    preprocessing: Dict[str, Any]  # 전처리 metadata의 config (재현 기록용)


def select_times(times: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    """[tmin, tmax) 안의 시점 번호를 돌려준다. 저장된 시간축 밖을 요청하면 멈춘다.

    TFR 시간축은 20 ms 구간의 중심(-0.1905, -0.1705, ...)이므로
    [0, 0.5)는 25칸, 전압(100 Hz)은 50점이 된다.
    """
    if not tmin < tmax:
        raise ValueError(f"Time window needs tmin < tmax, got [{tmin}, {tmax})")
    step = float(np.median(np.diff(times)))
    if tmin < times[0] - step or tmax > times[-1] + step:
        raise ValueError(
            f"Time window [{tmin}, {tmax}) exceeds stored times [{times[0]:.3f}, {times[-1]:.3f}]"
        )
    tol = 1e-6
    indices = np.flatnonzero((times >= tmin - tol) & (times < tmax - tol))
    if len(indices) < 2:
        raise ValueError(f"Time window [{tmin}, {tmax}) keeps fewer than 2 samples")
    return indices


def band_range(band: Optional[str]) -> Optional[Tuple[float, float]]:
    """대역 이름(BAND_RANGES), LOW-HIGH(Hz), none을 (low, high) Hz로 바꾼다. none이면 None(필터 없음)."""
    if band is None or str(band).lower() == "none":
        return None
    if band in BAND_RANGES:
        return tuple(float(value) for value in BAND_RANGES[band])
    try:
        low, high = (float(value) for value in str(band).split("-"))
    except ValueError:
        raise ValueError(f"Unknown voltage band {band!r}; use {list(BAND_RANGES)}, LOW-HIGH, or none") from None
    return low, high


def bandpass(data: np.ndarray, band_hz: Tuple[float, float], sfreq: float, order: int,
             pad_type: str, pad_seconds: float) -> np.ndarray:
    """마지막(시간) 축에 영위상 Butterworth 대역통과를 건다 (시행·채널마다 독립).

    sosfiltfilt로 앞뒤 두 번 걸어 위상 지연이 없다. 필터 전 양 끝을 pad_type 방식으로
    pad_seconds만큼 늘린다 (epoch 길이 - 1을 넘을 수 없다).
    """
    low, high = band_hz
    if not 0 < low < high < sfreq / 2:
        raise ValueError(f"Band {band_hz} Hz needs 0 < low < high < {sfreq / 2} Hz (Nyquist)")
    if high > 0.4 * sfreq:
        warnings.warn(
            f"Band upper edge {high} Hz is above {0.4 * sfreq:g} Hz: the {sfreq:g} Hz storage attenuates it "
            "(-0.7 dB at 45 Hz) and folds 52-55 Hz content into 45-48 Hz.", stacklevel=2)
    sos = sg.butter(order, band_hz, btype="bandpass", fs=sfreq, output="sos")
    padlen = min(int(round(pad_seconds * sfreq)), data.shape[-1] - 1)
    return sg.sosfiltfilt(sos, data, axis=-1, padtype=pad_type, padlen=padlen)


def load_task_input(
    subject_dir: Path,
    task: str,
    method: str,
    band: Optional[str],
    window: Sequence[float],
    filter_cfg: Optional[Dict[str, Any]] = None,
) -> TaskInput:
    """참가자 폴더 하나에서 과제 하나의 분류 입력(63채널 전부)을 만든다.

    method: "tfr" 또는 "voltage" (폴더의 metadata와 다르면 멈춘다)
    band: TFR은 theta/alpha/beta/broadband, 전압은 BAND_RANGES 이름, LOW-HIGH, none
    window: (tmin, tmax) 초
    filter_cfg: 전압 대역통과 설정 {order, pad_type, pad_seconds} (config/dataset/voltage.yaml)
    """
    if method not in METHODS or task not in TASKS:
        raise ValueError(f"method must be in {METHODS} and task in {TASKS}")
    array, metadata = load_preprocessed(subject_dir, task)
    if metadata.get("method") != method:
        raise ValueError(f"{subject_dir} holds {metadata.get('method')!r} data, not {method!r}")
    times = np.asarray(metadata["times"][task], dtype=np.float64)
    keep = select_times(times, float(window[0]), float(window[1]))
    sfreq = float(metadata["output_sfreq"])

    if method == "tfr":
        if band not in metadata["band_indices"]:
            raise ValueError(f"TFR band must be one of {list(metadata['band_indices'])}, got {band!r}")
        freqs = np.asarray(metadata["band_indices"][band], dtype=int)
        # 필요한 주파수만 읽어 평균한 뒤 시간을 고른다 (메모리 매핑이라 전체를 올리지 않음)
        data = np.asarray(array[:, :, freqs]).mean(axis=2)[..., keep]
    else:
        if "band_hz" in metadata["config"]:
            raise ValueError(f"{subject_dir} is an old per-band, cropped voltage output. "
                             "Re-run script/preprocess.py --method voltage.")
        band_hz = band_range(band)
        data = np.asarray(array, dtype=np.float64)
        if band_hz is not None:
            if filter_cfg is None:
                raise ValueError("Voltage band-pass needs filter_cfg (dataset.filter)")
            # epoch 전체에 먼저 필터를 걸고 나중에 자른다 (가장자리 왜곡이 학습 구간에 덜 들어오게)
            data = bandpass(data, band_hz, sfreq, filter_cfg["order"], filter_cfg["pad_type"],
                            filter_cfg["pad_seconds"])
        data = data[..., keep]

    n_conditions, n_trials, n_channels = data.shape[:3]
    x = np.ascontiguousarray(data.reshape(n_conditions * n_trials, n_channels, len(keep)), dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite input values in {subject_dir} {task}")
    return TaskInput(
        x=x,
        y=np.repeat(np.arange(n_conditions), n_trials).astype(np.int64),
        times=times[keep],
        channel_names=list(metadata["channel_names"]),
        sfreq=sfreq,
        trials_per_class=int(n_trials),
        preprocessing=metadata["config"],
    )


def restrict_scope(data: TaskInput, scope: str) -> TaskInput:
    """입력에서 채널 범위(whole 63 / anterior 35 / posterior 37)만 남긴 새 입력을 돌려준다."""
    channels = scope_channel_indices(data.channel_names, scope)
    return replace(data, x=np.ascontiguousarray(data.x[:, channels]),
                   channel_names=[data.channel_names[i] for i in channels])


def load_band_task(
    subject_dir: Path,
    task: str,
    band: str,
    channels: Optional[np.ndarray] = None,
) -> np.ndarray:
    """TFR 결과에서 과제 하나를 대역 평균해 조건 x 시행 x 채널 x 시간(float32)으로 돌려준다.

    배열은 메모리 매핑으로 열어 해당 대역의 주파수만 읽는다. ``channels``를 주면
    대역 평균 뒤에 그 채널만 남긴다.
    """
    array, metadata = load_preprocessed(subject_dir, task)
    if metadata.get("method") != "tfr":
        raise ValueError(f"{subject_dir} is not a TFR output (method={metadata.get('method')!r})")
    indices = np.asarray(metadata["band_indices"][band], dtype=int)
    band_mean = np.asarray(array[:, :, indices, :, :]).mean(axis=2)  # 주파수 축 평균
    if channels is not None:
        band_mean = band_mean[:, :, channels, :]
    return np.ascontiguousarray(band_mean)
