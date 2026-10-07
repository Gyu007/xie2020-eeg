#!/usr/bin/env python3
"""한 과제 안 쌍별 분류 시간 곡선과 그룹 클러스터 검정 (Xie et al., 2020, Figure S1H–N 재현).

run_cross_task.py와 같은 입력·묶음·SVM·통계 규칙을 쓰고, 학습과 시험을 같은 과제·같은 시점에서 한다.
  - 조건마다 시행을 무작위로 4묶음으로 나눠 평균 (묶음 하나 = 시행의 25%, 심상 80시행이면 약 20시행 평균)
  - 묶음 3개로 66쌍 선형 SVM(C=1) 학습, 남은 1개로 시험, 4묶음을 돌아가며 시험 → 평균
  - 묶음을 새로 나눠 100번 반복해 평균, 참가자 x 시간 정확도
  - 그룹: 부호 뒤집기 순열 10,000번 + 시간 축 클러스터 크기 검정 (한쪽, 문턱 p<.05, 클러스터 .05/3)

출력: <출력 폴더>/<과제>/<범위>/
        checkpoints/subjXX_<대역>.npz   참가자별 중간 저장 (다시 실행하면 이어서 계산)
        <대역>/accuracies.npy           참가자 x 시간 정확도
        <대역>/t_obs.npy, pointwise_critical_t.npy, significant_mask.npy, null_max_sizes.npy (시간 축 1줄)
        <대역>/result.json              참가자, 시간축, 채널, 클러스터 목록, 설정

seed 규칙: 참가자 42 + (입력 폴더 전체 참가자 중 순번) x 100000 + 반복 번호 (run_cross_task.py와 같음)
          그룹 42 + 30000(per) / 40000(img) + 범위 번호 x 100 + 대역 번호

예시
----
    python script/run_within_task.py                                   # 심상, alpha, whole·posterior
    python script/run_within_task.py --task per --bands theta alpha beta --scope whole
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed, parallel_config  # noqa: E402

from core import Logger  # noqa: E402
from core.dataset import BANDS, check_consistent_metadata, discover_preprocessed_subjects, load_band_task  # noqa: E402
from core.decoding import one_within_task_repeat  # noqa: E402
from core.region import SCOPES, scope_channel_indices  # noqa: E402
from core.stats import signflip_cluster_test  # noqa: E402

BASE_SEED = 42
SUBJECT_SEED_STEP = 100_000
GROUP_SEED_OFFSET = {"per": 30_000, "img": 40_000}
CLUSTER_ALPHA = 0.05 / len(BANDS)   # 논문: 대역 3개 Bonferroni. 일부 대역만 돌려도 그대로
POINT_ALPHA = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["per", "img"], default="img")
    parser.add_argument("--scope", nargs="+", choices=SCOPES, default=["whole", "posterior"])
    parser.add_argument("--bands", nargs="+", choices=BANDS, default=["alpha"])
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "PreprocTFR")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "within_task")
    parser.add_argument("--n-repeats", type=int, default=100)
    parser.add_argument("--n-pseudo", type=int, default=4)
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--n-permutations", type=int, default=10_000)
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    return parser.parse_args()


def decode_subject(data: np.ndarray, checkpoint: Path, args: argparse.Namespace, base_seed: int,
                   batch: int = 10) -> np.ndarray:
    """참가자 한 명의 반복 평균 시간 곡선. ``batch``번마다 누적 합을 저장해 이어서 계산할 수 있다."""
    config = (args.n_pseudo, args.svm_c, base_seed)
    completed, total = 0, np.zeros(data.shape[-1], dtype=np.float64)
    if checkpoint.exists():
        saved = np.load(checkpoint)
        if (int(saved["n_pseudo"]), float(saved["svm_c"]), int(saved["base_seed"])) != config:
            raise ValueError(f"Checkpoint configuration mismatch: {checkpoint}")
        completed, total = int(saved["completed"]), saved["score_sum"].astype(np.float64)
    while completed < args.n_repeats:
        stop = min(completed + batch, args.n_repeats)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=args.n_jobs, max_nbytes="10M", mmap_mode="r")(
                delayed(one_within_task_repeat)(data, base_seed + r, args.n_pseudo, args.svm_c)
                for r in range(completed, stop))
        total += np.sum(results, axis=0, dtype=np.float64)
        completed = stop
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(".tmp.npz")
        np.savez(temporary, score_sum=total, completed=np.asarray(completed), n_pseudo=np.asarray(args.n_pseudo),
                 svm_c=np.asarray(args.svm_c), base_seed=np.asarray(base_seed))
        os.replace(temporary, checkpoint)
    return (total / completed).astype(np.float32)


def main(args: argparse.Namespace, logger: Logger) -> None:
    logger.info("Arguments: %s", vars(args))
    all_subjects = discover_preprocessed_subjects(args.data_dir)
    positions = {path.name: i for i, path in enumerate(all_subjects)}
    subject_dirs = discover_preprocessed_subjects(args.data_dir, args.subjects)
    channel_names, times = check_consistent_metadata(subject_dirs)
    logger.info("Participants (%d), task %s", len(subject_dirs), args.task)
    for scope_index, scope in enumerate(args.scope):
        channels = scope_channel_indices(channel_names, scope)
        scope_dir = args.output_dir / args.task / scope
        for band in args.bands:
            curves = []
            for subject_dir in subject_dirs:
                base_seed = BASE_SEED + positions[subject_dir.name] * SUBJECT_SEED_STEP
                data = load_band_task(subject_dir, args.task, band, channels)
                curve = decode_subject(data, scope_dir / "checkpoints" / f"{subject_dir.name}_{band}.npz", args, base_seed)
                curves.append(curve)
                logger.info("%s %s %s %s: mean %.2f%%, max %.2f%%", args.task, scope, subject_dir.name, band,
                            100 * curve.mean(), 100 * curve.max())
            accuracies = np.stack(curves)
            seed = BASE_SEED + GROUP_SEED_OFFSET[args.task] + scope_index * 100 + BANDS.index(band)
            result = signflip_cluster_test(accuracies[:, None, :], n_permutations=args.n_permutations,
                                           point_alpha=POINT_ALPHA, cluster_alpha=CLUSTER_ALPHA, seed=seed,
                                           n_jobs=args.n_jobs)
            out = scope_dir / band
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "accuracies.npy", accuracies)
            for key in ("t_obs", "pointwise_critical_t", "significant_mask"):
                np.save(out / f"{key}.npy", result[key][0])
            np.save(out / "null_max_sizes.npy", result["null_max_sizes"])
            t = times[args.task]
            significant = []
            for row in result["clusters"]:
                if row["p_value"] < CLUSTER_ALPHA:
                    significant.append(row)
            mask = result["significant_mask"][0]
            spans, start = [], None
            for i, flag in enumerate(np.append(mask, False)):
                if flag and start is None:
                    start = i
                elif not flag and start is not None:
                    spans.append([float(t[start]), float(t[i - 1])])
                    start = None
            summary = {"task": args.task, "scope": scope, "band": band,
                       "subjects": [p.name for p in subject_dirs], "channel_names": [channel_names[i] for i in channels],
                       "times": t.tolist(), "n_repeats": args.n_repeats, "n_pseudo": args.n_pseudo,
                       "svm_c": args.svm_c, "n_permutations": args.n_permutations, "group_seed": seed,
                       "clusters": result["clusters"], "significant_clusters": significant,
                       "significant_spans_s": spans, "point_alpha": POINT_ALPHA, "cluster_alpha": CLUSTER_ALPHA}
            (out / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            logger.info("%s %s %s: group mean %.2f%%, %d significant cluster(s), spans %s", args.task, scope, band,
                        100 * accuracies.mean(), len(significant), spans)


if __name__ == "__main__":
    arguments = parse_args()
    logger = Logger(Path(__file__).name, arguments.log_dir)
    try:
        main(arguments, logger)
    except Exception as error:
        logger.exception("Execution failed: %s", error)
        raise
    finally:
        logger.close()
