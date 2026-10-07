#!/usr/bin/env python3
"""train_pooled.py 실험을 참가자별 test로 평가하고, 같은 참가자의 참가자별 학습 실험과 비교한다.

- test 입력: 참가자마다 그 참가자의 fold k test 시행을 4시행 평균으로 20가지 묶음 (seed 규칙은
  core/evaluation.py와 같아 참가자별 학습 실험과 test 입력이 똑같다).
- 지표: 12-way 정확도, 66쌍 AUC(점수 z_a - z_b), 범주 4-way 정확도, 범주 6쌍 AUC, 범주 안 3-way 정확도
  (계산은 eval_per_to_img_structure.metrics). 참가자 값 = (fold, 묶음) 평균.
- 집단: 우연 대비 Wilcoxon 부호 순위(한쪽, 주 검정)와 일표본 t(한쪽, 참고) — core/evaluation.py 관례.
- 비교: 참가자별 학습 실험(--baseline)이 있는 참가자끼리 짝지은 차이 (기술용).

예시 (github/ 폴더에서)
    python script/eval_pooled.py outputs/pooled_classification/tfr_alpha_posterior_eegnet_pooled_6923c0ed \
        --baseline outputs/classification/tfr_alpha_posterior_eegnet_a88e296a
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "script"))
from core.dataset import (discover_preprocessed_subjects, load_task_input, make_pseudo_trials,  # noqa: E402
                          restrict_scope, stable_seed, standardize)
from core.evaluation import load_experiment_config  # noqa: E402
from core.models import build_model  # noqa: E402
from eval_per_to_img_structure import CHANCE, METRICS, metrics  # noqa: E402

REPEATS, TASK, N_CLASSES = 20, "img", 12
ALL_METRICS = ["accuracy"] + METRICS
ALL_CHANCE = {"accuracy": 1 / N_CLASSES, **CHANCE}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def logits(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float64)


def score(z, y):
    return {"accuracy": float((z.argmax(1) == y).mean()), **metrics(z, y)}


def evaluate(exp_dir: Path, pooled: bool, subjects=None) -> pd.DataFrame:
    cfg = load_experiment_config(exp_dir)
    data_cfg, split_seed = cfg["dataset"], cfg["training"]["split_seed"]
    subject_dirs = {p.name: p for p in discover_preprocessed_subjects(ROOT / data_cfg["data_dir"])}
    folds = sorted((exp_dir / TASK).glob("fold*")) if pooled else None
    if pooled:
        subjects = json.loads((folds[0] / "manifest.json").read_text())["subjects"]
        models, splits, states = {}, {}, {}
        for fold_dir in folds:
            k = int(fold_dir.name[4:])
            assert (fold_dir / "complete.json").exists(), fold_dir
            splits[k] = json.loads((fold_dir / "splits.json").read_text())
            states[k] = json.loads((fold_dir / "standardizers.json").read_text())
            models[k] = fold_dir / "best.pt"
    rows = []
    for subject in subjects:
        data = restrict_scope(load_task_input(subject_dirs[subject], TASK, data_cfg["name"], data_cfg["band"],
                                              data_cfg[f"{TASK}_window"], data_cfg.get("filter")), data_cfg["scope"])
        for k in range(cfg["training"]["n_folds"]):
            if pooled:
                split, state, ckpt = splits[k][subject], states[k][subject], models[k]
            else:
                run_dir = exp_dir / subject / TASK / f"fold{k}"
                split, state = (json.loads((run_dir / n).read_text()) for n in ("split.json", "standardizer.json"))
                ckpt = run_dir / "best.pt"
            model = build_model(cfg["model"], data.x.shape[1], N_CLASSES, data.sfreq).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
            for r in range(REPEATS):
                seed = stable_seed(split_seed, subject, TASK, k, "pseudo", "test", r)
                x, y = make_pseudo_trials(data.x, data.y, np.asarray(split["test"]), data_cfg["pseudo_trial_size"], seed)
                rows.append({"subject": subject, "fold": k, "repeat": r, **score(logits(model, standardize(x, state)), y)})
    return pd.DataFrame(rows).groupby("subject")[ALL_METRICS].mean().reset_index()


def group(sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ALL_METRICS:
        v, c = sub[m].to_numpy(), ALL_CHANCE[m]
        rows.append({"metric": m, "chance": c, "n": len(v), "mean": v.mean(), "sd": v.std(ddof=1),
                     "min": v.min(), "max": v.max(), "n_above_chance": int((v > c).sum()),
                     "wilcoxon_p": stats.wilcoxon(v - c, alternative="greater").pvalue,
                     "t_p": stats.ttest_1samp(v, c, alternative="greater").pvalue})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--baseline", type=Path, default=None)
    args = parser.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 30)
    exp = args.experiment if args.experiment.is_absolute() else ROOT / args.experiment
    sub = evaluate(exp, pooled=True)
    sub.to_csv(exp / f"test_subject_r{REPEATS}.csv", index=False)
    grp = group(sub)
    grp.to_csv(exp / f"test_group_r{REPEATS}.csv", index=False)
    print(sub.round(4).to_string(index=False))
    print(grp.round(4).to_string(index=False))
    if args.baseline is not None:
        base_dir = args.baseline if args.baseline.is_absolute() else ROOT / args.baseline
        shared = sorted({p.parts[-4] for p in base_dir.glob(f"subj*/{TASK}/fold*/complete.json")})
        base = evaluate(base_dir, pooled=False, subjects=shared)
        pair = sub.set_index("subject").loc[shared]
        comp = pd.DataFrame({m: {"per_subject": base.set_index("subject").loc[shared, m].mean(),
                                 "pooled": pair[m].mean(),
                                 "diff_mean": (pair[m] - base.set_index("subject").loc[shared, m]).mean(),
                                 "n_pooled_higher": int((pair[m] > base.set_index("subject").loc[shared, m]).sum())}
                             for m in ALL_METRICS}).T
        comp["n"] = len(shared)
        comp.to_csv(exp / f"test_vs_{base_dir.name}_r{REPEATS}.csv")
        print(f"\nvs per-subject {base_dir.name} ({', '.join(shared)})")
        print(comp.round(4).to_string())
