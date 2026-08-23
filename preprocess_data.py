from typing import List, Tuple, Dict, Iterable, Optional

import os
import sys
import json
import argparse
import mne
import numpy as np
from pathlib import Path
from dataclasses import asdict, dataclass
from scipy.io import loadmat
from tqdm.auto import tqdm

from core.utils.logger import Logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/PreprocData"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/PreprocTFR"))
    parser.add_argument(
        "--subjects",
        nargs="*",
        help="Optional participant subset, e.g. subj01 subj02 (default: all extracted subjects)",
    )
    parser.add_argument(
        "--chunk-trials",
        type=int,
        default=8,
        help="Trials processed together during TFR computation (default: 8)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="MNE parallel workers; -1 uses all available cores (default: -1)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing subject NPZ outputs",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs"),
        help="Directory for Seoul-time execution logs (default: logs)",
    )
    return parser.parse_args()


@dataclass(frozen=True)
class PreprocessConfig:
    sfreq: float = 1000.0
    epoch_tmin: float = -0.6
    wavelet_seconds: float = 0.6
    baseline_tmin: float = -0.5
    baseline_tmax: float = -0.3
    analysis_tmin: float = -0.2
    perception_tmax: float = 0.8
    imagery_tmax: float = 2.5
    n_freqs: int = 20
    fmin: float = 5.0
    fmax: float = 31.0
    bin_samples: int = 20
    chunk_trials: int = 8


BAND_SLICES: Dict[str, slice] = {
    "theta": slice(0, 5),
    "alpha": slice(5, 11),
    "beta": slice(11, 20),
}


def _load_channel_names(channel_file: Path) -> List[str]:
    mat = loadmat(channel_file, squeeze_me=True, struct_as_record=False)
    channel_structs = np.atleast_1d(mat["channelloc"])
    return [str(ch.labels) for ch in channel_structs]


def _load_bad_channel_masks(subject_dir: Path, n_channels: int) -> Dict[str, np.ndarray]:
    info_file = subject_dir / "info_channel.mat"
    if not info_file.exists():
        return {
            "per": np.zeros(n_channels, dtype=bool),
            "img": np.zeros(n_channels, dtype=bool),
        }
    mat = loadmat(info_file, variable_names=["per_channels", "img_channels"])
    return {
        "per": np.asarray(mat.get("per_channels", np.zeros(n_channels))).ravel().astype(bool),
        "img": np.asarray(mat.get("img_channels", np.zeros(n_channels))).ravel().astype(bool),
    }


def _analysis_time_mask(times: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    # Half-open [tmin, tmax): -200..800 ms and -200..2500 ms contain exactly
    # 1000/2700 samples at 1 kHz, hence 50/135 non-overlapping 20-ms bins.
    tol = 0.5 / 1000.0
    return (times >= tmin - tol) & (times < tmax - tol)


def _transform_chunk(
    chunk: np.ndarray,
    info: mne.Info,
    cfg: PreprocessConfig,
    freqs: np.ndarray,
    task_tmax: float,
    n_jobs: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform trials to dB-normalized band patterns at 50 Hz.

    Returns trial x band x channel x time-bin and the bin-center times.
    """
    epochs = mne.EpochsArray(
        chunk,
        info,
        tmin=cfg.epoch_tmin,
        baseline=(None, 0.0),
        verbose=False,
    )
    tfr = epochs.compute_tfr(
        method="morlet",
        freqs=freqs,
        n_cycles=freqs * cfg.wavelet_seconds,
        output="power",
        average=False,
        n_jobs=n_jobs,
        verbose=False,
    )

    # The paper first takes the square root of the TF coefficients, then
    # expresses relative amplitude change in dB against -500..-300 ms.
    amplitude = tfr.data
    np.sqrt(amplitude, out=amplitude)
    base_mask = (tfr.times >= cfg.baseline_tmin) & (tfr.times <= cfg.baseline_tmax)
    if not base_mask.any():
        raise RuntimeError("The -500 to -300 ms TFR baseline is absent from the epoch.")
    baseline = amplitude[..., base_mask].mean(axis=-1, keepdims=True)
    eps = np.finfo(amplitude.dtype).tiny
    np.divide(amplitude, np.maximum(baseline, eps), out=amplitude)
    np.maximum(amplitude, eps, out=amplitude)
    np.log10(amplitude, out=amplitude)
    amplitude *= 20.0

    keep = _analysis_time_mask(tfr.times, cfg.analysis_tmin, task_tmax)
    selected = amplitude[..., keep]
    selected_times = tfr.times[keep]
    if selected.shape[-1] % cfg.bin_samples:
        raise RuntimeError(
            f"Analysis interval has {selected.shape[-1]} samples, which is not "
            f"divisible by bin_samples={cfg.bin_samples}."
        )

    n_bins = selected.shape[-1] // cfg.bin_samples
    # trial x channel x frequency x 50-Hz time-bin
    binned = selected.reshape(*selected.shape[:-1], n_bins, cfg.bin_samples).mean(axis=-1)
    bin_times = selected_times.reshape(n_bins, cfg.bin_samples).mean(axis=1)

    # Frequency aggregation occurs after dB normalization and temporal binning.
    bands = np.stack(
        [binned[:, :, sl, :].mean(axis=2) for sl in BAND_SLICES.values()],
        axis=1,
    )
    return bands.astype(np.float32, copy=False), bin_times


def _process_task(
    mat_file: Path,
    task_tmax: float,
    info: mne.Info,
    cfg: PreprocessConfig,
    freqs: np.ndarray,
    n_jobs: int,
    logger: Logger,
) -> Tuple[np.ndarray, np.ndarray]:
    logger.info("Loading task data: %s", mat_file)
    data = np.asarray(loadmat(mat_file, variable_names=["dataMat"])["dataMat"])
    if data.ndim != 4 or data.shape[2] != len(info["ch_names"]):
        raise ValueError(
            f"Unexpected dataMat shape in {mat_file}: {data.shape}; expected "
            "condition x trial x channel x time."
        )
    logger.info("Loaded %s with shape=%s dtype=%s", mat_file.name, data.shape, data.dtype)

    n_conditions, n_trials, n_channels, _ = data.shape
    output: Optional[np.ndarray] = None
    output_times: Optional[np.ndarray] = None

    progress = tqdm(total=n_conditions * n_trials, desc=mat_file.stem, leave=False)
    for condition in range(n_conditions):
        for start in range(0, n_trials, cfg.chunk_trials):
            stop = min(start + cfg.chunk_trials, n_trials)
            transformed, times = _transform_chunk(
                data[condition, start:stop], info, cfg, freqs, task_tmax, n_jobs
            )
            if output is None:
                output = np.empty(
                    (n_conditions, n_trials, len(BAND_SLICES), n_channels, len(times)),
                    dtype=np.float32,
                )
                output_times = times.astype(np.float64)
            output[condition, start:stop] = transformed
            progress.update(stop - start)
    progress.close()
    assert output is not None and output_times is not None
    logger.info("Completed %s; output shape=%s", mat_file.name, output.shape)
    return output, output_times


def preprocess_subject(
    subject_dir: Path,
    output_dir: Path,
    channel_names: List[str],
    cfg: PreprocessConfig,
    n_jobs: int,
    overwrite: bool,
    logger: Logger,
) -> Path:
    output_file = output_dir / f"{subject_dir.name}.npz"
    if output_file.exists() and not overwrite:
        with np.load(output_file) as existing:
            saved_config = json.loads(str(existing["metadata_json"].item()))
        current_config = asdict(cfg)
        if saved_config != current_config:
            raise RuntimeError(
                f"Existing output uses a different preprocessing configuration: {output_file}. "
                "Run again with --overwrite."
            )
        logger.info("Skip existing output: %s", output_file)
        return output_file

    for name in ("per.mat", "img.mat"):
        if not (subject_dir / name).exists():
            raise FileNotFoundError(
                f"{subject_dir / name} not found. Extract the participant tar files first."
            )

    info = mne.create_info(channel_names, sfreq=cfg.sfreq, ch_types="eeg")
    freqs = np.logspace(np.log10(cfg.fmin), np.log10(cfg.fmax), cfg.n_freqs)
    bad_masks = _load_bad_channel_masks(subject_dir, len(channel_names))

    logger.info(
        "%s: bad-channel flags per=%d, img=%d (data retained exactly as supplied)",
        subject_dir.name,
        int(bad_masks["per"].sum()),
        int(bad_masks["img"].sum()),
    )
    per, per_times = _process_task(
        subject_dir / "per.mat", cfg.perception_tmax, info, cfg, freqs, n_jobs, logger
    )
    img, img_times = _process_task(
        subject_dir / "img.mat", cfg.imagery_tmax, info, cfg, freqs, n_jobs, logger
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_file = output_file.with_suffix(".tmp.npz")
    np.savez(
        temp_file,
        per=per,
        img=img,
        per_times=per_times,
        img_times=img_times,
        freqs=freqs,
        band_names=np.asarray(list(BAND_SLICES)),
        channel_names=np.asarray(channel_names),
        per_bad_channels=bad_masks["per"],
        img_bad_channels=bad_masks["img"],
        metadata_json=np.asarray(json.dumps(asdict(cfg), sort_keys=True)),
    )
    os.replace(temp_file, output_file)
    logger.info("Saved subject output: %s", output_file)
    return output_file


def _discover_subjects(input_dir: Path, requested: Optional[Iterable[str]]) -> List[Path]:
    if requested:
        subjects = [input_dir / name for name in requested]
    else:
        subjects = sorted(p for p in input_dir.glob("subj[0-9][0-9]") if p.is_dir())
    if not subjects:
        raise FileNotFoundError(
            f"No extracted subjXX directories found under {input_dir}. "
            "Run extract_danier_2020.sh first."
        )
    return subjects


def main(args: argparse.Namespace, logger: Logger) -> None:
    if args.chunk_trials < 1:
        raise ValueError("--chunk-trials must be at least 1.")
    if args.n_jobs == 0:
        raise ValueError("--n-jobs cannot be 0.")

    cfg = PreprocessConfig(chunk_trials=args.chunk_trials)
    logger.info("Arguments: %s", vars(args))
    logger.info("Preprocessing configuration: %s", asdict(cfg))
    channel_names = _load_channel_names(args.input_dir / "channel_labels.mat")
    subjects = _discover_subjects(args.input_dir, args.subjects)
    logger.info("Discovered %d participant(s): %s", len(subjects), [p.name for p in subjects])
    for subject_dir in tqdm(subjects, desc="participants"):
        logger.info("Starting participant: %s", subject_dir.name)
        preprocess_subject(
            subject_dir,
            args.output_dir,
            channel_names,
            cfg,
            args.n_jobs,
            args.overwrite,
            logger,
        )
        logger.info("Finished participant: %s", subject_dir.name)


if __name__ == "__main__":
    args = parse_args()
    try:
        logger = Logger(Path(__file__).name, args.log_dir)
        main(args, logger)
    except Exception as error:
        if "logger" in locals():
            logger.exception("Execution failed: %s", error)
        print(f"❌ {type(error).__name__}: {error}", file=sys.stderr)
        raise
    finally:
        if "logger" in locals():
            logger.info("finish!")
            logger.close()
        print("😊 finish!")
