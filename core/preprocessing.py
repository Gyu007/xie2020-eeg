"""Xie et al. (2020) 데이터 전처리: 시간-주파수(TFR) 입력과 전압 입력.

입력
----
저자가 제공한 ``PreprocData/subjXX/{per,img}.mat`` (필터링과 ICA 정제가 이미
끝난 데이터). ``dataMat``의 모양은 조건 x 시행 x 채널 x 시간이며, 1 kHz로
-600 ms부터 시작한다. ``per``는 지각 과제, ``img``는 심상 과제다.

출력
----
참가자·방법마다 폴더 하나::

    <output_dir>/subjXX/per.npy
    <output_dir>/subjXX/img.npy
    <output_dir>/subjXX/metadata.json

TFR (``PreprocTFR``): 조건 x 시행 x 주파수 x 채널 x 시간.
    Morlet 진폭을 -500..-300 ms 대비 dB로 바꾼 뒤, 겹치지 않는 20 ms 구간으로
    평균(50 Hz). 지각은 -200..800 ms(50칸), 심상은 -200..2500 ms(135칸).
전압 (``PreprocVoltage``): 조건 x 시행 x 채널 x 시간.
    시행·채널마다 -200..0 ms 평균을 빼고, FIR 저역통과와 함께 100 Hz로
    다운샘플링(``scipy.signal.decimate``)해 **epoch 전체를 자르지 않고** 저장한다.
    지각은 -600..1100 ms(171점), 심상은 -600..2800 ms(341점).
    대역통과와 시간 구간 선택은 학습 때 한다(``core/inputs.py``). 대역마다 따로 저장하지
    않아도 되고, 필터의 가장자리 왜곡을 받아 줄 여유 구간이 epoch 끝까지 남는다.

``metadata.json``에는 설정값, 축 이름, 과제별 시간축, 채널 이름, 저자가 표시한
불량 채널(기록만 하고 데이터에는 적용하지 않음)이 들어간다. TFR은 주파수와
대역별 주파수 칸 번호도 함께 저장한다.
"""

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import mne
import numpy as np
import scipy.signal as sg
from scipy.io import loadmat
from tqdm.auto import tqdm

from .logger import Logger

TASKS = ("per", "img")  # 지각, 심상


# --------------------------------------------------------------------------
# 설정
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TFRConfig:
    """TFR 결과를 바꾸는 모든 설정값. 각 metadata.json에 그대로 저장된다."""

    sfreq: float = 1000.0             # 원자료 표본화율 (Hz)
    epoch_tmin: float = -0.6          # epoch 시작 시각 (s)
    wavelet_seconds: float = 0.6      # Morlet 웨이블릿 길이 (s); n_cycles = 주파수 x 이 값
    db_baseline_tmin: float = -0.5    # dB 기준 구간 시작 (s)
    db_baseline_tmax: float = -0.3    # dB 기준 구간 끝 (s)
    analysis_tmin: float = -0.2       # 저장 구간 시작 (s)
    perception_tmax: float = 0.8      # 지각 저장 구간 끝 (s)
    imagery_tmax: float = 2.5         # 심상 저장 구간 끝 (s)
    n_freqs: int = 20                 # 주파수 개수 (로그 간격)
    fmin: float = 5.0                 # 최저 주파수 (Hz)
    fmax: float = 31.0                # 최고 주파수 (Hz)
    bin_samples: int = 20             # 시간 평균 구간 길이 (표본 수; 20 = 20 ms)

    def frequencies(self) -> np.ndarray:
        """fmin~fmax를 로그 간격으로 나눈 n_freqs개 주파수를 돌려준다."""
        return np.logspace(np.log10(self.fmin), np.log10(self.fmax), self.n_freqs)

    def task_tmax(self, task: str) -> float:
        """과제("per"/"img")별 저장 구간 끝 시각을 돌려준다."""
        return self.perception_tmax if task == "per" else self.imagery_tmax


@dataclass(frozen=True)
class VoltageConfig:
    """전압 결과를 바꾸는 모든 설정값. 각 metadata.json에 그대로 저장된다."""

    sfreq: float = 1000.0             # 원자료 표본화율 (Hz)
    epoch_tmin: float = -0.6          # epoch 시작 시각 (s)
    baseline_tmin: float = -0.2       # 기준선 구간 시작 (s)
    baseline_tmax: float = 0.0        # 기준선 구간 끝 (s, 이 시각은 포함하지 않음)
    decimation_factor: int = 10       # 다운샘플링 비율 (1000 Hz / 10 = 100 Hz, 고정)

    @property
    def output_sfreq(self) -> float:
        """다운샘플링 후 표본화율 (Hz)."""
        return self.sfreq / self.decimation_factor


# 주파수 대역 정의 (Hz). 전압 학습 입력의 대역통과(dataset.bands 이름)도 이 값을 쓴다.
# 전압은 100 Hz로 저장하므로 40 Hz 위(gamma 윗부분)는 다운샘플링 필터로 약해지고
# 52-55 Hz 성분이 45-48 Hz로 접혀 들어온다 (core/inputs.py에서 경고).
BAND_RANGES: Dict[str, Tuple[float, float]] = {
    "theta": (5.0, 7.0),
    "alpha": (8.0, 13.0),
    "beta": (14.0, 31.0),
    "broadband": (5.0, 31.0)
}
# 로그 간격 20개 주파수(5.00 ... 31.00 Hz)의 대역별 칸 번호.
# 대역 경계 사이에 끼인 칸은 이웃 대역에 넣는다:
# 7.34 Hz -> theta, 13.06 Hz -> alpha (각각 5, 6, 9칸).
BAND_INDICES: Dict[str, np.ndarray] = {
    "theta": np.arange(0, 5, dtype=np.int64),
    "alpha": np.arange(5, 11, dtype=np.int64),
    "beta": np.arange(11, 20, dtype=np.int64),
}


def band_indices(freqs: np.ndarray) -> Dict[str, np.ndarray]:
    """theta/alpha/beta/broadband(전체)의 주파수 칸 번호를 돌려준다."""
    if len(freqs) != 20:
        raise ValueError("The band-bin convention requires exactly 20 frequencies")
    indices = {name: values.copy() for name, values in BAND_INDICES.items()}
    indices["broadband"] = np.arange(len(freqs), dtype=np.int64)
    return indices


# --------------------------------------------------------------------------
# 입력 읽기
# --------------------------------------------------------------------------

def load_channel_names(channel_file: Path) -> List[str]:
    """``channel_labels.mat``에서 채널 이름 목록을 읽는다."""
    mat = loadmat(channel_file, squeeze_me=True, struct_as_record=False)
    return [str(channel.labels) for channel in np.atleast_1d(mat["channelloc"])]


def load_bad_channel_masks(subject_dir: Path, n_channels: int) -> Dict[str, np.ndarray]:
    """저자가 표시한 과제별 불량 채널(True = 불량)을 읽는다.

    기록용으로만 저장하고 데이터에는 적용하지 않는다. 파일이 없으면 모두 False.
    """
    info_file = subject_dir / "info_channel.mat"
    if not info_file.exists():
        empty = np.zeros(n_channels, dtype=bool)
        return {"per": empty, "img": empty.copy()}
    mat = loadmat(info_file, variable_names=["per_channels", "img_channels"])
    return {
        "per": np.asarray(mat.get("per_channels", np.zeros(n_channels))).ravel().astype(bool),
        "img": np.asarray(mat.get("img_channels", np.zeros(n_channels))).ravel().astype(bool),
    }


def load_task_data(mat_file: Path, n_channels: int, logger: Logger) -> np.ndarray:
    """과제 파일의 ``dataMat``(조건 x 시행 x 채널 x 시간)을 읽고 모양을 검사한다."""
    logger.info("Loading task data: %s", mat_file)
    data = np.asarray(loadmat(mat_file, variable_names=["dataMat"])["dataMat"])
    if data.ndim != 4 or data.shape[2] != n_channels:
        raise ValueError(
            f"Unexpected dataMat shape in {mat_file}: {data.shape}; expected "
            "condition x trial x channel x time."
        )
    logger.info("Loaded %s with shape=%s dtype=%s", mat_file.name, data.shape, data.dtype)
    return data


def discover_subjects(input_dir: Path, requested: Optional[Iterable[str]] = None) -> List[Path]:
    """참가자 폴더(``subjXX``) 목록을 돌려준다.

    ``requested``를 주면 그 참가자만, 주지 않으면 ``input_dir`` 안의 전부를 찾는다.
    """
    if requested:
        subjects = [input_dir / name for name in requested]
        missing = [path for path in subjects if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Requested subject directories not found: {missing}")
    else:
        subjects = sorted(path for path in input_dir.glob("subj[0-9][0-9]") if path.is_dir())
    if not subjects:
        raise FileNotFoundError(
            f"No subjXX directories found under {input_dir}. Run data_download.sh first."
        )
    return subjects


# --------------------------------------------------------------------------
# 출력: <output_dir>/subjXX/{per.npy, img.npy, metadata.json}
# --------------------------------------------------------------------------

def _jsonable(value: Any) -> Any:
    """JSON으로 한 번 바꿨다 되돌린다. 튜플이 저장된 리스트와 같게 비교되도록 하기 위함."""
    return json.loads(json.dumps(value))


def load_metadata(subject_dir: Path) -> Dict[str, Any]:
    """참가자 폴더의 ``metadata.json``을 읽는다."""
    with open(subject_dir / "metadata.json", encoding="utf-8") as handle:
        return json.load(handle)


def load_preprocessed(subject_dir: Path, task: str, mmap: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
    """전처리 결과에서 과제 하나의 배열과 참가자 metadata를 읽는다.

    ``mmap=True``이면 배열을 메모리 매핑으로 연다. 전체를 메모리에 올리지 않고,
    잘라 쓴 부분만 디스크에서 읽으므로 메모리가 적어도 된다.

    예: ``x, meta = load_preprocessed(Path("data/PreprocVoltage/subj01"), "per")``
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    array = np.load(subject_dir / f"{task}.npy", mmap_mode="r" if mmap else None)
    return array, load_metadata(subject_dir)


def saved_config_matches(subject_dir: Path, cfg: Any) -> bool:
    """이미 저장된 결과의 설정값이 ``cfg``와 같은지 확인한다."""
    return load_metadata(subject_dir).get("config") == _jsonable(asdict(cfg))


def output_is_current(subject_dir: Path, cfg: Any, overwrite: bool, logger: Logger) -> bool:
    """같은 설정으로 만든 완전한 결과가 이미 있으면 True(= 다시 계산할 필요 없음).

    폴더가 불완전하거나 설정이 다르면 덮어쓰지 않고 오류를 낸다.
    ``overwrite=True``이면 항상 False를 돌려 다시 계산하게 한다.
    """
    if not subject_dir.exists() or overwrite:
        return False
    if not all((subject_dir / name).exists() for name in ("per.npy", "img.npy", "metadata.json")):
        raise RuntimeError(f"Incomplete output folder: {subject_dir}. Run again with --overwrite.")
    if not saved_config_matches(subject_dir, cfg):
        raise RuntimeError(
            f"Existing output uses a different preprocessing configuration: "
            f"{subject_dir}. Run again with --overwrite."
        )
    logger.info("Skip existing output: %s", subject_dir)
    return True


def save_subject_output(
    subject_dir: Path,
    arrays: Dict[str, np.ndarray],
    metadata: Dict[str, Any],
    logger: Logger,
) -> Path:
    """과제별 배열(.npy)과 metadata.json을 참가자 폴더에 저장한다.

    먼저 ``subjXX.tmp``에 모두 쓴 뒤 한 번에 이름을 바꾼다. 중간에 멈춰도
    반쯤 쓰인 폴더가 정상 결과처럼 남지 않는다.
    """
    temp_dir = subject_dir.with_name(subject_dir.name + ".tmp")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    for task, array in arrays.items():
        np.save(temp_dir / f"{task}.npy", array)
    with open(temp_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    if subject_dir.exists():
        shutil.rmtree(subject_dir)
    os.replace(temp_dir, subject_dir)
    logger.info("Saved: %s", subject_dir)
    return subject_dir


def base_metadata(
    method: str,
    subject: str,
    cfg: Any,
    dims: List[str],
    times: Dict[str, np.ndarray],
    channel_names: List[str],
    bad_masks: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """TFR과 전압이 공통으로 쓰는 metadata 항목을 만든다.

    불량 채널은 True/False 목록 대신 채널 이름 목록으로 저장한다.
    """
    return {
        "method": method,
        "subject": subject,
        "config": _jsonable(asdict(cfg)),
        "dims": dims,
        "times": {task: np.round(times[task], 6).tolist() for task in TASKS},
        "channel_names": list(channel_names),
        "bad_channels": {
            task: [name for name, bad in zip(channel_names, bad_masks[task]) if bad]
            for task in TASKS
        },
    }


# --------------------------------------------------------------------------
# TFR
# --------------------------------------------------------------------------

def analysis_time_mask(times: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    """[tmin, tmax) 구간에 드는 시점을 True로 표시한다 (끝 시각은 제외)."""
    # 반열린 구간 [tmin, tmax): -200..800 ms와 -200..2500 ms는 1 kHz에서 정확히
    # 1000/2700점이므로, 겹치지 않는 20 ms 구간 50/135개로 나누어떨어진다.
    tol = 0.5 / 1000.0
    return (times >= tmin - tol) & (times < tmax - tol)


def transform_chunk(
    chunk: np.ndarray,
    info: mne.Info,
    cfg: TFRConfig,
    freqs: np.ndarray,
    task_tmax: float,
    n_jobs: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """시행 묶음 하나(시행 x 채널 x 시간)를 TFR(시행 x 주파수 x 채널 x 시간 칸)로 바꾼다.

    순서: Morlet 파워 → 제곱근(진폭) → 기준 구간 대비 dB → 저장 구간 선택
    → 20 ms 구간 평균. 시간 칸의 중심 시각도 함께 돌려준다.
    """
    epochs = mne.EpochsArray(chunk, info, tmin=cfg.epoch_tmin, baseline=None, verbose=False)
    tfr = epochs.compute_tfr(
        method="morlet",
        freqs=freqs,
        n_cycles=freqs * cfg.wavelet_seconds,
        output="power",
        average=False,
        n_jobs=n_jobs,
        verbose=False,
    )

    # 논문대로 TF 파워의 제곱근(진폭)을 구한 뒤, -500..-300 ms 평균 대비
    # 상대 변화를 dB로 나타낸다: 20 * log10(진폭 / 기준 진폭).
    amplitude = tfr.data
    np.sqrt(amplitude, out=amplitude)
    base_mask = (tfr.times >= cfg.db_baseline_tmin) & (tfr.times <= cfg.db_baseline_tmax)
    if not base_mask.any():
        raise RuntimeError("The dB baseline window is absent from the epoch.")
    baseline = amplitude[..., base_mask].mean(axis=-1, keepdims=True)
    eps = np.finfo(amplitude.dtype).tiny  # 0으로 나누기와 log10(0)을 막는 아주 작은 값
    np.divide(amplitude, np.maximum(baseline, eps), out=amplitude)
    np.maximum(amplitude, eps, out=amplitude)
    np.log10(amplitude, out=amplitude)
    amplitude *= 20.0

    keep = analysis_time_mask(tfr.times, cfg.analysis_tmin, task_tmax)
    selected = amplitude[..., keep]
    selected_times = tfr.times[keep]
    if selected.shape[-1] % cfg.bin_samples:
        raise RuntimeError(
            f"Analysis interval has {selected.shape[-1]} samples, which is not "
            f"divisible by bin_samples={cfg.bin_samples}."
        )
    n_bins = selected.shape[-1] // cfg.bin_samples
    # 20점씩 평균한 뒤 축 순서를 바꾼다:
    # 시행 x 채널 x 주파수 x 칸 -> 시행 x 주파수 x 채널 x 칸
    binned = selected.reshape(*selected.shape[:-1], n_bins, cfg.bin_samples).mean(axis=-1)
    bin_times = selected_times.reshape(n_bins, cfg.bin_samples).mean(axis=1)
    return np.transpose(binned, (0, 2, 1, 3)).astype(np.float32, copy=False), bin_times


def tfr_task(
    data: np.ndarray,
    task: str,
    info: mne.Info,
    cfg: TFRConfig,
    chunk_trials: int,
    n_jobs: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """과제 하나 전체를 TFR로 바꾼다 (조건 x 시행 x 주파수 x 채널 x 시간 칸).

    메모리를 아끼기 위해 ``chunk_trials``개 시행씩 나눠 변환한다.
    """
    freqs = cfg.frequencies()
    n_conditions, n_trials, n_channels, _ = data.shape
    output: Optional[np.ndarray] = None
    output_times: Optional[np.ndarray] = None
    progress = tqdm(total=n_conditions * n_trials, desc=f"tfr {task}", leave=False)
    for condition in range(n_conditions):
        for start in range(0, n_trials, chunk_trials):
            stop = min(start + chunk_trials, n_trials)
            transformed, times = transform_chunk(
                data[condition, start:stop], info, cfg, freqs, cfg.task_tmax(task), n_jobs
            )
            if output is None:  # 첫 묶음에서 출력 모양이 정해지면 결과 배열을 만든다
                output = np.empty(
                    (n_conditions, n_trials, len(freqs), n_channels, len(times)),
                    dtype=np.float32,
                )
                output_times = times.astype(np.float64)
            output[condition, start:stop] = transformed
            progress.update(stop - start)
    progress.close()
    assert output is not None and output_times is not None
    return output, output_times


def tfr_metadata(cfg: TFRConfig, **common: Any) -> Dict[str, Any]:
    """TFR용 metadata: 공통 항목 + 단위, 표본화율, 주파수, 대역 정보."""
    freqs = cfg.frequencies()
    metadata = base_metadata(
        "tfr", cfg=cfg, dims=["condition", "trial", "frequency", "channel", "time"], **common
    )
    metadata.update({
        "unit": "dB",
        "output_sfreq": cfg.sfreq / cfg.bin_samples,
        "freqs": freqs.tolist(),
        "band_ranges_hz": {name: list(bounds) for name, bounds in BAND_RANGES.items()},
        "band_indices": {name: values.tolist() for name, values in band_indices(freqs).items()},
    })
    return metadata


# --------------------------------------------------------------------------
# 전압
# --------------------------------------------------------------------------

def _sample_index(t: float, tmin: float, sfreq: float) -> int:
    """시각 ``t``(s)가 ``tmin``에서 시작하는 신호의 몇 번째 표본인지 돌려준다."""
    return int(round((t - tmin) * sfreq))


def voltage_task(data: np.ndarray, task: str, cfg: VoltageConfig) -> Tuple[np.ndarray, np.ndarray]:
    """과제 하나의 전압을 전처리한다 (조건 x 시행 x 채널 x 시간).

    순서: 기준선 차감(1 kHz) → FIR 저역통과 + 다운샘플링(``scipy.signal.decimate``).
    epoch 전체를 자르지 않고 돌려준다 (대역통과·시간 구간 선택은 학습 때).
    ``task``는 진행 표시에만 쓴다. 메모리를 아끼기 위해 조건 하나씩 처리한다.
    epoch의 시각(s)도 함께 돌려준다.
    """
    q = cfg.decimation_factor
    # 기준선 구간 (1 kHz 표본 번호; -0.2..0 s -> 400:600)
    base = slice(
        _sample_index(cfg.baseline_tmin, cfg.epoch_tmin, cfg.sfreq),
        _sample_index(cfg.baseline_tmax, cfg.epoch_tmin, cfg.sfreq),
    )
    if base.start < 0 or base.stop > data.shape[-1] or base.stop <= base.start:
        raise RuntimeError("The voltage baseline window is absent from the epoch.")

    n_conditions, n_trials, n_channels, n_times = data.shape
    n_out = -(-n_times // q)  # -(-a // b): 올림 나눗셈 = 다운샘플 후 길이 (1701 -> 171)
    output = np.empty((n_conditions, n_trials, n_channels, n_out), dtype=np.float32)
    for condition in tqdm(range(n_conditions), desc=f"voltage {task}", leave=False):
        x = data[condition].astype(np.float64)
        # 시행·채널마다 기준선 구간 평균을 뺀다 (학습 때 대역통과를 걸면 상수 성분은 어차피 사라진다).
        x -= x[..., base].mean(axis=-1, keepdims=True)
        # FIR 앨리어싱 방지 저역통과 후 q점마다 하나씩 남긴다 (영위상).
        output[condition] = sg.decimate(x, q, ftype="fir", zero_phase=True, axis=-1)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite voltage values")
    times = cfg.epoch_tmin + np.arange(n_out) / cfg.output_sfreq
    return output, times


def voltage_metadata(cfg: VoltageConfig, **common: Any) -> Dict[str, Any]:
    """전압용 metadata: 공통 항목 + 단위, 표본화율."""
    metadata = base_metadata(
        "voltage", cfg=cfg, dims=["condition", "trial", "channel", "time"], **common
    )
    metadata.update({"unit": "same as PreprocData", "output_sfreq": cfg.output_sfreq})
    return metadata


# --------------------------------------------------------------------------
# 참가자 한 명: TFR, 전압, 또는 둘 다
# --------------------------------------------------------------------------

def preprocess_subject(
    subject_dir: Path,
    channel_names: List[str],
    logger: Logger,
    tfr_output_dir: Optional[Path] = None,
    voltage_output_dir: Optional[Path] = None,
    tfr_cfg: TFRConfig = TFRConfig(),
    voltage_cfg: VoltageConfig = VoltageConfig(),
    chunk_trials: int = 8,
    n_jobs: int = -1,
    overwrite: bool = False,
) -> Dict[str, Path]:
    """참가자 한 명을 TFR 그리고/또는 전압으로 전처리해 저장한다.

    출력 폴더를 준 방법만 실행한다(``tfr_output_dir``, ``voltage_output_dir``).
    둘 다 주면 과제 파일을 한 번만 읽어 두 방법에 함께 쓴다. 같은 설정의
    결과가 이미 있는 방법은 건너뛴다. 방법별 출력 폴더 경로를 돌려준다.
    """
    subject = subject_dir.name
    targets = {}
    if tfr_output_dir is not None:
        targets["tfr"] = (tfr_output_dir / subject, tfr_cfg)
    if voltage_output_dir is not None:
        targets["voltage"] = (voltage_output_dir / subject, voltage_cfg)
    if not targets:
        raise ValueError("Give at least one of tfr_output_dir / voltage_output_dir.")
    # 아직 결과가 없거나 덮어쓸 방법만 남긴다
    todo = {
        method: target for method, target in targets.items()
        if not output_is_current(target[0], target[1], overwrite, logger)
    }
    if not todo:
        return {method: target[0] for method, target in targets.items()}

    for task in TASKS:
        if not (subject_dir / f"{task}.mat").exists():
            raise FileNotFoundError(f"{subject_dir / task}.mat not found.")
    bad_masks = load_bad_channel_masks(subject_dir, len(channel_names))
    logger.info(
        "%s: bad-channel flags per=%d, img=%d (data retained exactly as supplied)",
        subject, int(bad_masks["per"].sum()), int(bad_masks["img"].sum()),
    )
    info = mne.create_info(channel_names, sfreq=tfr_cfg.sfreq, ch_types="eeg")

    arrays: Dict[str, Dict[str, np.ndarray]] = {method: {} for method in todo}
    times: Dict[str, Dict[str, np.ndarray]] = {method: {} for method in todo}
    for task in TASKS:
        # 과제 파일을 한 번 읽어 두 방법이 함께 쓰고, 다음 과제 전에 메모리에서 지운다
        data = load_task_data(subject_dir / f"{task}.mat", len(channel_names), logger)
        if "tfr" in todo:
            arrays["tfr"][task], times["tfr"][task] = tfr_task(
                data, task, info, tfr_cfg, chunk_trials, n_jobs
            )
            logger.info("TFR %s done; shape=%s", task, arrays["tfr"][task].shape)
        if "voltage" in todo:
            arrays["voltage"][task], times["voltage"][task] = voltage_task(data, task, voltage_cfg)
            logger.info("Voltage %s done; shape=%s", task, arrays["voltage"][task].shape)
        del data

    common = dict(subject=subject, channel_names=channel_names, bad_masks=bad_masks)
    if "tfr" in todo:
        metadata = tfr_metadata(tfr_cfg, times=times["tfr"], **common)
        save_subject_output(todo["tfr"][0], arrays["tfr"], metadata, logger)
    if "voltage" in todo:
        metadata = voltage_metadata(voltage_cfg, times=times["voltage"], **common)
        save_subject_output(todo["voltage"][0], arrays["voltage"], metadata, logger)
    return {method: target[0] for method, target in targets.items()}
