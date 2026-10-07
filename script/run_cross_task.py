#!/usr/bin/env python3
"""교차 과제 시간 일반화 디코딩과 그룹 클러스터 검정 (Xie et al., 2020, Figure 2·S1).

입력: data/PreprocTFR/subjXX/ (script/preprocess.py --method tfr 의 결과)
출력: <출력 폴더>/<범위>/
        checkpoints/subjXX_<대역>.npz   참가자별 중간 저장 (다시 실행하면 이어서 계산)
        <대역>/accuracies.npy           참가자 x 지각 시간 x 심상 시간 정확도
        <대역>/t_obs.npy                관측 t값
        <대역>/pointwise_critical_t.npy 점 단위 문턱 t값
        <대역>/significant_mask.npy     유의한 클러스터 영역
        <대역>/null_max_sizes.npy       순열별 최대 클러스터 크기
        <대역>/result.json              참가자, 시간축, 채널, 클러스터 목록, 설정

범위: whole(63채널), anterior(전방 35채널), posterior(후방 37채널)

seed 규칙 (저장소 전체 seed 42로 통일):
  참가자  42 + (입력 폴더 전체 참가자 중 순번) x 100000 + 반복 번호
  그룹    42 + 10000(whole) 또는 20000(anterior/posterior) + 대역 번호(theta 0, alpha 1, beta 2)
참가자 일부만 돌려도 seed는 전체 실행 때와 같으므로, 같은 참가자의 결과는 같다.

예시
----
    python script/run_cross_task.py
    python script/run_cross_task.py --scope anterior posterior
    python script/run_cross_task.py --bands alpha --subjects subj01 subj02 --n-repeats 10
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# 어느 위치에서 실행하든 github/ 폴더를 기준으로 core/와 data/를 찾도록 한다.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from core import Logger  # noqa: E402
from core.dataset import (  # noqa: E402
    BANDS,
    check_consistent_metadata,
    discover_preprocessed_subjects,
    load_band_task,
)
from core.region import SCOPES, scope_channel_indices  # noqa: E402
from core.decoding import decode_subject  # noqa: E402
from core.stats import signflip_cluster_test  # noqa: E402

BASE_SEED = 42
SUBJECT_SEED_STEP = 100_000
GROUP_SEED_OFFSET = {"whole": 10_000, "anterior": 20_000, "posterior": 20_000}
CLUSTER_ALPHA = 0.05 / len(BANDS)  # 논문: 대역 3개에 대한 Bonferroni. 일부 대역만 돌려도 그대로
POINT_ALPHA = 0.05


def parse_args() -> argparse.Namespace:
    """명령줄 옵션을 읽는다. 전체 설명은 ``python script/run_cross_task.py -h``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--scope", nargs="+", choices=SCOPES, default=["whole", "posterior", "anterior"],
        help="채널 범위. 여러 개를 주면 차례로 실행 (기본: whole)",
    )
    parser.add_argument(
        "--bands", nargs="+", choices=BANDS, default=list(BANDS),
        help="분석할 대역 (기본: theta alpha beta)",
    )
    parser.add_argument(
        "--subjects", nargs="*",
        help="분석할 참가자, 예: subj01 subj02 (기본: 입력 폴더의 전부)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data" / "PreprocTFR",
        help="TFR 전처리 결과 폴더 (기본: data/PreprocTFR)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "cross_task",
        help="결과 폴더 (기본: outputs/cross_task)",
    )
    parser.add_argument("--n-repeats", type=int, default=100, help="참가자별 pseudo-trial 반복 수 (기본: 100)")
    parser.add_argument("--n-pseudo", type=int, default=4, help="조건별 pseudo-trial 수 (기본: 4)")
    parser.add_argument("--svm-c", type=float, default=1.0, help="선형 SVM의 C (기본: 1.0)")
    parser.add_argument(
        "--n-permutations", type=int, default=10_000,
        help="그룹 검정의 부호 뒤집기 순열 수 (기본: 10000)",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=3,
        help="병렬 작업 수. 메모리가 부족하면 줄인다 (기본: 3)",
    )
    parser.add_argument(
        "--skip-stats", action="store_true",
        help="참가자별 디코딩만 하고 그룹 검정은 하지 않는다",
    )
    parser.add_argument("--overwrite", action="store_true", help="중간 저장을 무시하고 처음부터 다시 계산한다")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs", help="로그 폴더 (기본: logs)")
    return parser.parse_args()


def save_group_result(
    output_dir: Path,
    accuracies: np.ndarray,
    result: Dict[str, Any],
    info: Dict[str, Any],
    logger: Logger,
) -> None:
    """대역 하나의 그룹 결과를 배열(.npy)과 result.json으로 저장한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "accuracies.npy", accuracies)
    for key in ("t_obs", "pointwise_critical_t", "significant_mask", "null_max_sizes"):
        np.save(output_dir / f"{key}.npy", result[key])
    summary = {
        **info,
        "clusters": result["clusters"],
        "significant_clusters": [
            row for row in result["clusters"] if row["p_value"] < result["cluster_alpha"]
        ],
        "point_alpha": result["point_alpha"],
        "cluster_alpha": result["cluster_alpha"],
    }
    with open(output_dir / "result.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logger.info("Saved: %s", output_dir)


def run_scope(
    scope: str,
    args: argparse.Namespace,
    subject_dirs: List[Path],
    subject_positions: Dict[str, int],
    logger: Logger,
) -> None:
    """채널 범위 하나에 대해 참가자별 디코딩 → (선택) 대역별 그룹 검정을 한다."""
    channel_names, times = check_consistent_metadata(subject_dirs)
    channels = scope_channel_indices(channel_names, scope)
    logger.info("Scope %s: %d channels", scope, len(channels))
    scope_dir = args.output_dir / scope

    scores: Dict[str, List[np.ndarray]] = {band: [] for band in args.bands}
    for subject_dir in tqdm(subject_dirs, desc=f"{scope} participants"):
        subject = subject_dir.name
        base_seed = BASE_SEED + subject_positions[subject] * SUBJECT_SEED_STEP
        for band in args.bands:
            perception = load_band_task(subject_dir, "per", band, channels)
            imagery = load_band_task(subject_dir, "img", band, channels)
            score = decode_subject(
                perception, imagery,
                checkpoint=scope_dir / "checkpoints" / f"{subject}_{band}.npz",
                n_repeats=args.n_repeats, n_pseudo=args.n_pseudo, svm_c=args.svm_c,
                base_seed=base_seed, n_jobs=args.n_jobs, overwrite=args.overwrite,
            )
            scores[band].append(score)
            logger.info(
                "%s %s %s: mean accuracy %.2f%% (seed %d)",
                scope, subject, band, 100 * float(score.mean()), base_seed,
            )

    if args.skip_stats:
        return
    if len(subject_dirs) < 2:
        logger.warning("Group statistics need at least 2 participants; skipped.")
        return
    for band in args.bands:
        accuracies = np.stack(scores[band])
        seed = BASE_SEED + GROUP_SEED_OFFSET[scope] + BANDS.index(band)
        result = signflip_cluster_test(
            accuracies, n_permutations=args.n_permutations, point_alpha=POINT_ALPHA,
            cluster_alpha=CLUSTER_ALPHA, seed=seed, n_jobs=args.n_jobs,
        )
        significant = [row for row in result["clusters"] if row["p_value"] < CLUSTER_ALPHA]
        logger.info("%s %s: %d significant cluster(s) %s", scope, band, len(significant), significant)
        info = {
            "scope": scope,
            "band": band,
            "subjects": [path.name for path in subject_dirs],
            "channel_names": [channel_names[i] for i in channels],
            "per_times": times["per"].tolist(),
            "img_times": times["img"].tolist(),
            "n_repeats": args.n_repeats,
            "n_pseudo": args.n_pseudo,
            "svm_c": args.svm_c,
            "n_permutations": args.n_permutations,
            "group_seed": seed,
        }
        save_group_result(scope_dir / band, accuracies, result, info, logger)


def main(args: argparse.Namespace, logger: Logger) -> None:
    """옵션을 검사하고 범위마다 분석을 실행한다."""
    if args.n_repeats < 1 or args.n_permutations < 1:
        raise ValueError("--n-repeats and --n-permutations must be at least 1.")
    if args.n_jobs == 0:
        raise ValueError("--n-jobs cannot be 0.")
    logger.info("Arguments: %s", vars(args))

    # seed는 입력 폴더 전체 참가자 중 순번으로 정한다 (일부만 돌려도 같은 seed)
    all_subjects = discover_preprocessed_subjects(args.data_dir)
    subject_positions = {path.name: position for position, path in enumerate(all_subjects)}
    subject_dirs = discover_preprocessed_subjects(args.data_dir, args.subjects)
    logger.info("Participants (%d): %s", len(subject_dirs), [p.name for p in subject_dirs])
    if len(subject_dirs) != len(all_subjects):
        logger.warning(
            "Running %d of %d participants; group results in %s will cover only these.",
            len(subject_dirs), len(all_subjects), args.output_dir,
        )
    for scope in args.scope:
        run_scope(scope, args, subject_dirs, subject_positions, logger)


if __name__ == "__main__":
    arguments = parse_args()
    logger = Logger(Path(__file__).name, arguments.log_dir)
    try:
        main(arguments, logger)
    except Exception as error:
        logger.exception("Execution failed: %s", error)  # 오류 내용과 위치를 로그 파일에도 남긴다
        raise
    finally:
        logger.close()
