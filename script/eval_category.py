#!/usr/bin/env python3
"""심상 범주(4-class) 분류 실험(script/train_category.py)을 test로 평가하고 요약한다.

test 두 가지
- unseen (주 지표): 학습에서 완전히 뺀 그림 4장(범주마다 1장)의 시행. 범주 일반화를 본다.
- seen (참고): 학습에 쓴 그림의 처음 보는 시행. 그림을 알아보는 것만으로도 맞힐 수 있다.

평가 계산은 core/evaluation.py의 ``evaluate_category``(노트북 notebook/category_classification_results.ipynb와 같음).
지표: 정확도(범주 4개가 균형이라 균형 정확도와 같음, 우연 0.25)와 범주별 one-vs-rest AUC 평균(우연 0.5).
요약 순서: 묶음 평균 → fold 평균(참가자별 값) → 참가자 간 한쪽 Wilcoxon (우연보다 높은가).

출력 (실험 폴더마다): test_results_r<반복수>.csv, confusion_r<반복수>.npz
출력 (전체): <output_dir>/summary_r<반복수>.csv, subjects_r<반복수>.csv

예시 (github/ 폴더에서)
----
    python script/eval_category.py                          # outputs/category 아래 실험 전부
    python script/eval_category.py --experiments tfr_alpha_posterior_eegnet_xxxxxxxx --repeats 20
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.evaluation import (CATEGORY_TESTS, category_group_statistics, category_subject_summary,  # noqa: E402
                             evaluate_category, load_experiment_config, resolve_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="outputs/category", help="train_category.py의 run.output_dir")
    parser.add_argument("--experiments", nargs="*", help="평가할 실험 폴더 이름 (생략하면 전부)")
    parser.add_argument("--repeats", type=int, default=20, help="test pseudo-trial을 몇 가지로 묶어 평균할지")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true", help="저장된 평가 결과가 있어도 다시 계산")
    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)
    exp_dirs = ([output_dir / name for name in args.experiments] if args.experiments
                else sorted(path.parent for path in output_dir.glob("*/config.yaml")))
    summary_rows, subject_frames = [], []
    for exp_dir in exp_dirs:
        if not any(exp_dir.glob("subj*/fold*/complete.json")):
            print(f"skip (no finished folds): {exp_dir.name}")
            continue
        values = category_subject_summary(evaluate_category(exp_dir, args.repeats, args.device, args.overwrite))
        subject_frames.append(values.assign(experiment=exp_dir.name))
        cfg = load_experiment_config(exp_dir)["dataset"]
        for test in CATEGORY_TESTS:
            part = values[values["test"] == test]
            row = {"experiment": exp_dir.name, "input": cfg["name"], "band": cfg["band"], "scope": cfg["scope"],
                   "test": test, "n_folds_min": int(part["n_folds"].min())}
            for metric in ("accuracy", "auc"):
                row.update({f"{metric}_{k}": v for k, v in category_group_statistics(part, metric).items()})
            summary_rows.append(row)
    if not summary_rows:
        raise SystemExit(f"No finished experiments under {output_dir}")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / f"summary_r{args.repeats}.csv", index=False)
    pd.concat(subject_frames, ignore_index=True).to_csv(output_dir / f"subjects_r{args.repeats}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    columns = ["input", "band", "scope", "accuracy_n_subjects", "accuracy_mean", "accuracy_wilcoxon_p",
               "accuracy_n_above_chance", "auc_mean", "auc_wilcoxon_p"]
    for test in CATEGORY_TESTS:
        print(f"\n=== test: {test} {'(주 지표)' if test == 'unseen' else '(참고: 본 그림의 다른 시행)'}"
              f" | 우연: 정확도 0.25, AUC 0.5 | 조건 {sum(summary['test'] == test)}개를 함께 보면 다중비교 감안")
        print(summary.loc[summary["test"] == test, columns].round(4).to_string(index=False))
    print(f"\nsaved: {output_dir / f'summary_r{args.repeats}.csv'}, {output_dir / f'subjects_r{args.repeats}.csv'}")


if __name__ == "__main__":
    main()
