#!/usr/bin/env python3
"""PreprocData(.mat)를 TFR 그리고/또는 전압 입력으로 변환한다. 참가자마다 폴더 하나.

출력: <출력 폴더>/subjXX/{per.npy, img.npy, metadata.json}

  tfr      Morlet 진폭, -500..-300 ms 대비 dB, 주파수 20개(5-31 Hz), 50 Hz
           -> data/PreprocTFR
  voltage  -200..0 ms 기준선 차감, FIR 저역통과 후 100 Hz로 다운샘플링, epoch 전체 저장
           (지각 -600..1100 ms, 심상 -600..2800 ms) -> data/PreprocVoltage
           대역통과와 시간 구간 선택은 학습 때 한다 (config/dataset/voltage.yaml)

예시
----
    python script/preprocess.py --method tfr
    python script/preprocess.py --method voltage --subjects subj01 subj02
    python script/preprocess.py --method tfr voltage --overwrite
"""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

# 어느 위치에서 실행하든 github/ 폴더를 기준으로 core/와 data/를 찾도록 한다.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tqdm.auto import tqdm  # noqa: E402

from core import Logger  # noqa: E402
from core.preprocessing import (  # noqa: E402
    TFRConfig,
    VoltageConfig,
    discover_subjects,
    load_channel_names,
    preprocess_subject,
)


def parse_args() -> argparse.Namespace:
    """명령줄 옵션을 읽는다. 전체 설명은 ``python script/preprocess.py -h``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--method", nargs="+", choices=["tfr", "voltage"], required=True,
        help="실행할 전처리. 둘 다 주면 한 번에 함께 실행한다",
    )
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "data" / "PreprocData",
        help="입력 폴더 (기본: data/PreprocData)",
    )
    parser.add_argument(
        "--tfr-output-dir", type=Path, default=ROOT / "data" / "PreprocTFR",
        help="TFR 출력 폴더 (기본: data/PreprocTFR)",
    )
    parser.add_argument(
        "--voltage-output-dir", type=Path, default=ROOT / "data" / "PreprocVoltage",
        help="전압 출력 폴더 (기본: data/PreprocVoltage)",
    )
    parser.add_argument(
        "--subjects", nargs="*",
        help="처리할 참가자, 예: subj01 subj02 (기본: 입력 폴더의 subjXX 전부)",
    )
    parser.add_argument(
        "--chunk-trials", type=int, default=4,
        help="TFR 전용: 한 번에 변환할 시행 수. 메모리가 부족하면 줄인다 (기본: 8)",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1,
        help="TFR 전용: MNE 병렬 작업 수. -1은 모든 코어 (기본: -1)",
    )
    parser.add_argument("--overwrite", action="store_true", help="기존 결과를 지우고 다시 만든다")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs", help="로그 폴더 (기본: logs)")
    return parser.parse_args()


def main(args: argparse.Namespace, logger: Logger) -> None:
    """옵션을 검사하고 설정을 만든 뒤, 참가자마다 전처리를 실행한다."""
    if args.chunk_trials < 1:
        raise ValueError("--chunk-trials must be at least 1.")
    if args.n_jobs == 0:
        raise ValueError("--n-jobs cannot be 0.")

    tfr_cfg = TFRConfig()
    voltage_cfg = VoltageConfig()
    logger.info("Arguments: %s", vars(args))
    if "tfr" in args.method:
        logger.info("TFR configuration: %s", asdict(tfr_cfg))
    if "voltage" in args.method:
        logger.info("Voltage configuration: %s", asdict(voltage_cfg))
    channel_names = load_channel_names(args.input_dir / "channel_labels.mat")
    subjects = discover_subjects(args.input_dir, args.subjects)
    logger.info("Discovered %d participant(s): %s", len(subjects), [p.name for p in subjects])
    for subject_dir in tqdm(subjects, desc="participants"):
        logger.info("Starting participant: %s", subject_dir.name)
        # 출력 폴더를 None으로 넘긴 방법은 실행되지 않는다
        preprocess_subject(
            subject_dir, channel_names, logger,
            tfr_output_dir=args.tfr_output_dir if "tfr" in args.method else None,
            voltage_output_dir=args.voltage_output_dir if "voltage" in args.method else None,
            tfr_cfg=tfr_cfg, voltage_cfg=voltage_cfg,
            chunk_trials=args.chunk_trials, n_jobs=args.n_jobs, overwrite=args.overwrite,
        )
        logger.info("Finished participant: %s", subject_dir.name)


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
