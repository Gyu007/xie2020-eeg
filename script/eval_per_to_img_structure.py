"""지각 12-class 분류기의 logit을 심상 test 입력에 적용해 세 가지 방식으로 읽는다 (추가 학습 없음).

1) 66쌍 이진: 쌍 (a, b)마다 a·b 입력만 골라 점수 z_a - z_b로 AUC (우연 0.5)
2) 범주 4-way: 범주 점수 = 범주 안 3개 logit의 logsumexp(= softmax 확률 합의 log), argmax 정확도 (우연 0.25)
   + 범주 6쌍 AUC (범주 점수 차)
3) 범주 안: 범주마다 그 범주 입력만, 그 범주 3개 logit으로 3-way 정확도 (우연 1/3)
   + 범주 안 12쌍 AUC (1번 행렬의 부분집합), 참고로 범주 사이 54쌍 AUC

- 지각 모델은 0.5 s 입력으로 학습 → 심상 epoch 위에 0.5 s 창을 0.1 s씩 옮기며 적용 (시작 0.0~2.0 s).
- 주 지표: 주 구간(창 시작 1.0~2.0 s, 11개) 평균. 단서 구간·창별 값은 기술용.
- fold k 지각 모델 → 심상 fold k test 시행. 표준화는 심상 train 원래 시행 값.
- test pseudo-trial(4시행 평균) 20가지 묶음 평균. 확인용으로 지각 test(0.0~0.5 s)에도 같은 지표.
- 참가자별 순열 검정: (fold, 묶음)마다 test 라벨을 섞되 모든 창에 같은 순열을 써서 창 사이 상관을 보존.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/home/gyuseok/neuro/github")
sys.path.insert(0, str(ROOT))
from core.dataset import (discover_preprocessed_subjects, fit_standardizer, load_task_input,  # noqa: E402
                          make_pseudo_trials, restrict_scope, stable_seed, standardize)
from core.models import build_model  # noqa: E402

EXPS = ["tfr_alpha_posterior_eegnet_a88e296a", "voltage_broadband_whole_eegnet_b3707955"]
OUT = ROOT / "outputs" / "per_to_img_structure"
REPEATS, WIDTH, N_PERM, N_CLASSES = 20, 0.5, 200, 12
STARTS = np.round(np.arange(0.0, 2.0 + 1e-9, 0.1), 2)
MAIN = STARTS >= 1.0 - 1e-9
CUE = STARTS <= 0.3 + 1e-9
CATEGORY = np.arange(N_CLASSES) // 3              # 0 식물, 1 동물, 2 인공물, 3 신체
PAIRS = [(a, b) for a in range(N_CLASSES) for b in range(a + 1, N_CLASSES)]
WITHIN = np.array([CATEGORY[a] == CATEGORY[b] for a, b in PAIRS])
CAT_PAIRS = [(a, b) for a in range(4) for b in range(a + 1, 4)]
METRICS = ["pair_auc", "pair_auc_within", "pair_auc_between", "cat_acc", "cat_auc", "within_acc"]
CHANCE = {"pair_auc": .5, "pair_auc_within": .5, "pair_auc_between": .5, "cat_acc": .25, "cat_auc": .5,
          "within_acc": 1 / 3}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def auc(pos, neg):
    """Mann-Whitney AUC: P(pos > neg) + 0.5 P(pos == neg)."""
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def metrics(z, y):
    """z: [n, 12] logit, y: [n] 라벨 → 지표 dict."""
    pair = np.array([auc(z[y == a, a] - z[y == a, b], z[y == b, a] - z[y == b, b]) for a, b in PAIRS])
    zmax = z.max(1, keepdims=True)
    cat_score = np.log(np.exp(z - zmax).reshape(len(z), 4, 3).sum(2)) + zmax   # logsumexp
    ycat = CATEGORY[y]
    cat_auc = np.mean([auc(cat_score[ycat == a, a] - cat_score[ycat == a, b],
                           cat_score[ycat == b, a] - cat_score[ycat == b, b]) for a, b in CAT_PAIRS])
    within = np.mean([(z[ycat == c][:, 3 * c:3 * c + 3].argmax(1) == y[ycat == c] % 3).mean() for c in range(4)])
    return {"pair_auc": pair.mean(), "pair_auc_within": pair[WITHIN].mean(), "pair_auc_between": pair[~WITHIN].mean(),
            "cat_acc": float((cat_score.argmax(1) == ycat).mean()), "cat_auc": cat_auc, "within_acc": within}


def logits(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float64)


def run_experiment(name):
    exp = ROOT / "outputs/classification" / name
    cfg = json.loads(next(exp.glob("subj*/per/fold0/manifest.json")).read_text())
    data_cfg, split_seed = cfg["dataset"], cfg["training"]["split_seed"]
    subject_dirs = {p.name: p for p in discover_preprocessed_subjects(ROOT / data_cfg["data_dir"])}

    def load(subject, task, window):
        return restrict_scope(load_task_input(subject_dirs[subject], task, data_cfg["name"], data_cfg["band"],
                                              window, data_cfg.get("filter")), data_cfg["scope"])

    subjects = sorted({p.parts[-4] for p in exp.glob("subj*/per/fold*/complete.json")})
    for subject in subjects:
        out_res, out_null = OUT / f"{name}_{subject}_results.csv", OUT / f"{name}_{subject}_null.csv"
        if out_res.exists() and out_null.exists():
            print(name, subject, "skip (exists)", flush=True)
            continue
        rows, null_rows = [], []
        per = load(subject, "per", data_cfg["per_window"])
        windows = [load(subject, "img", [s, s + WIDTH]) for s in STARTS]
        cache = []  # (fold, repeat) -> (y, [window] logits)
        for fold in range(5):
            per_dir, img_dir = exp / subject / "per" / f"fold{fold}", exp / subject / "img" / f"fold{fold}"
            per_state = json.loads((per_dir / "standardizer.json").read_text())
            per_split = json.loads((per_dir / "split.json").read_text())
            img_split = json.loads((img_dir / "split.json").read_text())
            model = build_model(cfg["model"], per.x.shape[1], N_CLASSES, per.sfreq).to(device)
            model.load_state_dict(torch.load(per_dir / "best.pt", map_location=device)["model_state"])
            test_idx, train_idx = np.asarray(img_split["test"]), np.asarray(img_split["train"])
            states = [fit_standardizer(w.x, train_idx) for w in windows]
            for r in range(REPEATS):
                # 확인용: 지각 test
                px, py = make_pseudo_trials(per.x, per.y, np.asarray(per_split["test"]), data_cfg["pseudo_trial_size"],
                                            stable_seed(split_seed, subject, "per", fold, "pseudo", "test", r))
                rows.append({"subject": subject, "fold": fold, "repeat": r, "target": "per", "start": 0.0,
                             **metrics(logits(model, standardize(px, per_state)), py)})
                seed = stable_seed(split_seed, subject, "img", fold, "pseudo", "test", r)
                zs, y = [], None
                for s, w, state in zip(STARTS, windows, states):
                    assert w.x.shape[-1] == per.x.shape[-1]
                    x, y = make_pseudo_trials(w.x, w.y, test_idx, data_cfg["pseudo_trial_size"], seed)
                    z = logits(model, standardize(x, state))
                    zs.append(z)
                    rows.append({"subject": subject, "fold": fold, "repeat": r, "target": "img", "start": float(s),
                                 **metrics(z, y)})
                cache.append((y, zs))
        # 순열 null: 주 구간 평균과 단서 구간 평균
        rng = np.random.default_rng(stable_seed(42, name, subject, "permutation") % (2**32 - 1))
        for p in range(N_PERM):
            acc = {"main": {m: [] for m in METRICS}, "cue": {m: [] for m in METRICS}}
            for y, zs in cache:
                yp = rng.permutation(y)
                for i, z in enumerate(zs):
                    if MAIN[i] or CUE[i]:
                        vals = metrics(z, yp)
                        for m in METRICS:
                            acc["main" if MAIN[i] else "cue"][m].append(vals[m])
            for region in ("main", "cue"):
                null_rows.append({"subject": subject, "perm": p, "region": region,
                                  **{m: float(np.mean(v)) for m, v in acc[region].items()}})
        pd.DataFrame(rows).to_csv(out_res, index=False)
        pd.DataFrame(null_rows).to_csv(out_null, index=False)
        print(name, subject, "done", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in EXPS:
        run_experiment(name)
