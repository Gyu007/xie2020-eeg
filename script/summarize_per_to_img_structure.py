"""eval_per_to_img_structure.py 결과를 참가자별·집단별 표로 정리한다.

- 참가자 값: (fold, 묶음, 창) 평균. 심상은 주 구간(창 시작 1.0~2.0 s)과 단서 구간(0.0~0.3 s), 지각은 확인용.
- 참가자 p: 순열 null에서 관측값 이상이 나온 비율 (1 + k) / (1 + N), 한쪽(우연보다 큼).
- 집단: 참가자 평균, 우연 대비 단일표본 t (양쪽), 우연보다 높은 참가자 수.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parents[1] / "outputs" / "per_to_img_structure"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_per_to_img_structure import CHANCE, CUE, EXPS, MAIN, METRICS, STARTS  # noqa: E402


def subject_table(name):
    rows = []
    for res_path in sorted(OUT.glob(f"{name}_subj*_results.csv")):
        subject = res_path.stem.split("_")[-2]
        res = pd.read_csv(res_path)
        null = pd.read_csv(OUT / f"{name}_{subject}_null.csv")
        per = res[res.target == "per"][METRICS].mean()
        rows.append({"subject": subject, "region": "per_check", **per.to_dict()})
        img = res[res.target == "img"]
        for region, mask in (("main", MAIN), ("cue", CUE)):
            starts = set(np.round(STARTS[mask], 2))
            obs = img[img.start.round(2).isin(starts)][METRICS].mean()
            nul = null[null.region == region]
            row = {"subject": subject, "region": region, **obs.to_dict()}
            for m in METRICS:
                row[f"{m}_p"] = (1 + (nul[m].to_numpy() >= obs[m]).sum()) / (1 + len(nul))
            rows.append(row)
    return pd.DataFrame(rows)


def group_table(sub):
    rows = []
    for region, g in sub.groupby("region", sort=False):
        for m in METRICS:
            v = g[m].to_numpy()
            t, p = stats.ttest_1samp(v, CHANCE[m]) if len(v) > 1 else (np.nan, np.nan)
            n_sig = int((g[f"{m}_p"] < .05).sum()) if g[f"{m}_p"].notna().all() else np.nan
            rows.append({"region": region, "metric": m, "chance": CHANCE[m], "n": len(v), "mean": v.mean(),
                         "min": v.min(), "max": v.max(), "n_above_chance": int((v > CHANCE[m]).sum()),
                         "n_perm_p_lt_05": n_sig, "t": t, "p_ttest": p})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", 30)
    for name in EXPS:
        sub = subject_table(name)
        if sub.empty:
            continue
        grp = group_table(sub)
        sub.to_csv(OUT / f"{name}_subject_summary.csv", index=False)
        grp.to_csv(OUT / f"{name}_group_summary.csv", index=False)
        print(f"\n== {name}")
        print(sub[["subject", "region", *METRICS]].round(3).to_string(index=False))
        print(grp.round(4).to_string(index=False))
