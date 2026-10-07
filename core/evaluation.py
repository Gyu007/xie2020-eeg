"""학습이 끝난 분류 실험을 test fold로 평가하고 참가자·그룹 수준으로 요약한다.

test 입력도 학습 때와 같은 규칙으로 만든다: test 원래 시행 안에서만 같은 클래스
pseudo_trial_size개씩 묶어 평균하고, train으로 구한 표준화 값을 쓴다. 묶는 방식에 따른
우연한 차이를 줄이려고 ``repeats``번 다르게 묶어 정확도를 평균한다.
평가 전에 입력(전처리 설정, 시간축, 채널, 모양)이 학습 때 기록과 같은지 확인한다.

요약 순서: 반복 평균 → fold 평균(참가자별 정확도) → 참가자 간 검정.
참가자가 독립 표본이므로 그룹 검정은 참가자별 정확도로 한다.
"""

import itertools
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy import stats

from .dataset import (TaskInput, discover_preprocessed_subjects, fixed_groupings, load_task_input,
                      make_pseudo_trials, restrict_scope, stable_seed, standardize)
from .models import build_model, predict
from .utils import resolve_device

ROOT = Path(__file__).resolve().parents[1]  # github/


def resolve_path(path: str) -> Path:
    """설정의 상대 경로는 github/ 폴더 기준으로 해석한다."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_experiment_config(exp_dir: Path) -> Dict[str, Any]:
    return OmegaConf.to_container(OmegaConf.load(exp_dir / "config.yaml"), resolve=True)


def result_files(exp_dir: Path, repeats: int) -> Dict[str, Path]:
    """반복 수마다 평가 결과 파일을 따로 둔다 (반복 수를 바꿔도 학습은 다시 하지 않는다)."""
    return {"results": exp_dir / f"test_results_r{repeats}.csv", "confusion": exp_dir / f"confusion_r{repeats}.npz"}


def find_experiments(output_dir: Path) -> pd.DataFrame:
    """결과 폴더 안의 실험 목록과 끝난 fold 수를 표로 돌려준다."""
    rows = []
    for config_file in sorted(Path(output_dir).glob("*/config.yaml")):
        exp_dir = config_file.parent
        cfg = load_experiment_config(exp_dir)
        rows.append({
            "experiment": exp_dir.name,
            "method": cfg["dataset"]["name"], "band": cfg["dataset"]["band"],
            "scope": cfg["dataset"]["scope"], "model": cfg["model"]["name"],
            "per_window": cfg["dataset"]["per_window"], "img_window": cfg["dataset"]["img_window"],
            "code_version": cfg["code_version"],
            "complete_folds": len(list(exp_dir.glob("subj*/*/fold*/complete.json"))),
            "evaluated_repeats": sorted(int(f.stem.split("_r")[-1]) for f in exp_dir.glob("test_results_r*.csv")),
        })
    return pd.DataFrame(rows)


def check_same_input(data: TaskInput, recorded: Dict[str, Any], run_dir: Path) -> None:
    """평가 입력이 학습 때 manifest에 기록한 입력(recorded)과 같은지 확인한다.

    학습 뒤 같은 폴더를 다시 전처리했으면 다른 입력으로 평가하게 되므로 멈춘다.
    """
    checks = {
        "preprocessing": (json.loads(json.dumps(data.preprocessing)), recorded["preprocessing"]),
        "shape": (list(data.x.shape), recorded["shape"]),
        "channel_names": (data.channel_names, recorded["channel_names"]),
        "times": (np.round(data.times, 6).tolist(), np.round(recorded["times"], 6).tolist()),
    }
    differs = [name for name, (now, then) in checks.items() if now != then]
    if differs:
        raise ValueError(f"Input differs from training for {run_dir}: {differs}. "
                         "The data folder was probably re-preprocessed after training.")


def evaluate_experiment(exp_dir: Path, repeats: int = 20, device: str = "auto", overwrite: bool = False) -> pd.DataFrame:
    """실험 하나의 끝난 fold를 모두 test로 평가한다.

    repeats: test pseudo-trial을 몇 번 다르게 묶어 평가할지 (pseudo_trial_size=0이면 1번이면 충분)
    결과는 ``test_results_r<반복수>.csv``(참가자, 과제, fold, 반복, test 수, 정확도)와
    ``confusion_r<반복수>.npz``(과제별 실제 x 예측 횟수 합)로 저장하고, 이미 있으면 다시 읽는다.
    끝난 fold 수가 달라졌거나, 평가 뒤에 다시 학습한 fold(complete.json이 더 새로움)가 있으면
    다시 계산한다.
    """
    exp_dir = Path(exp_dir)
    files = result_files(exp_dir, repeats)
    completions = sorted(exp_dir.glob("subj*/*/fold*/complete.json"))
    runs = [path.parent for path in completions]
    if not runs:
        raise FileNotFoundError(f"No finished runs under {exp_dir}")
    if files["results"].exists() and files["confusion"].exists() and not overwrite:
        cached = pd.read_csv(files["results"])
        evaluated_at = min(files["results"].stat().st_mtime, files["confusion"].stat().st_mtime)
        if (len(cached.groupby(["subject", "task", "fold"])) == len(runs)
                and all(path.stat().st_mtime < evaluated_at for path in completions)):
            return cached

    cfg = load_experiment_config(exp_dir)
    data_cfg = cfg["dataset"]
    torch_device = resolve_device(device)
    subject_dirs = {path.name: path for path in discover_preprocessed_subjects(resolve_path(data_cfg["data_dir"]))}
    rows: List[Dict[str, Any]] = []
    confusion: Dict[str, np.ndarray] = {}
    # runs는 .../subjXX/<과제>/foldK 순으로 정렬되어 있어 참가자·과제별로 이어진다
    for (subject, task), task_runs in itertools.groupby(runs, key=lambda path: (path.parts[-3], path.parts[-2])):
        data = restrict_scope(load_task_input(subject_dirs[subject], task, data_cfg["name"], data_cfg["band"],
                                              data_cfg[f"{task}_window"], data_cfg.get("filter")),
                              data_cfg["scope"])
        n_classes = int(data.y.max()) + 1
        matrix = confusion.setdefault(task, np.zeros((n_classes, n_classes), dtype=np.int64))
        for run_dir in task_runs:
            manifest, split, state = (json.loads((run_dir / name).read_text(encoding="utf-8"))
                                      for name in ("manifest.json", "split.json", "standardizer.json"))
            check_same_input(data, manifest["input"], run_dir)
            model = build_model(manifest["model"], data.x.shape[1], n_classes, data.sfreq).to(torch_device)
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location=torch_device)["model_state"])
            fold = manifest["fold"]
            for repeat in range(repeats):
                seed = stable_seed(cfg["training"]["split_seed"], subject, task, fold, "pseudo", "test", repeat)
                test_x, test_y = make_pseudo_trials(data.x, data.y, np.asarray(split["test"]),
                                                    data_cfg["pseudo_trial_size"], seed)
                predicted = predict(model, standardize(test_x, state), torch_device)
                np.add.at(matrix, (test_y, predicted), 1)
                rows.append({"subject": subject, "task": task, "fold": fold, "repeat": repeat,
                             "n_test": len(test_y), "accuracy": float((predicted == test_y).mean())})
    results = pd.DataFrame(rows)
    np.savez(files["confusion"], **confusion)
    results.to_csv(files["results"], index=False)
    return results


def subject_summary(results: pd.DataFrame) -> pd.DataFrame:
    """반복 평균 → fold 평균으로 참가자·과제별 정확도를 만든다."""
    per_fold = results.groupby(["subject", "task", "fold"], as_index=False)["accuracy"].mean()
    return per_fold.groupby(["subject", "task"], as_index=False).agg(
        accuracy=("accuracy", "mean"), n_folds=("fold", "nunique"))


def bootstrap_ci(values: np.ndarray, n_bootstrap: int = 10000, seed: int = 42, level: float = 0.95) -> List[float]:
    """참가자를 복원 추출해 평균의 신뢰구간을 구한다 (백분위 방식)."""
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n_bootstrap, len(values)), replace=True).mean(axis=1)
    return np.quantile(means, [(1 - level) / 2, (1 + level) / 2]).tolist()


def group_statistics(subjects: pd.DataFrame, chance: float) -> pd.DataFrame:
    """과제별로 참가자 정확도가 우연 수준보다 높은지 검정한다 (한쪽 검정).

    Wilcoxon 부호 순위 검정(분포 가정 없음)을 주 검정으로, 일표본 t검정을 참고로 함께 낸다.
    과제 2개(per, img)를 보므로 Bonferroni 보정 p(x2)도 함께 적는다.
    참가자가 2명 미만이면(시험 실행) 표준편차·신뢰구간·p값은 NaN으로 둔다.
    """
    rows = []
    tasks = sorted(subjects["task"].unique())
    for task in tasks:
        accuracy = subjects.loc[subjects["task"] == task, "accuracy"].to_numpy()
        enough = len(accuracy) >= 2
        low, high = bootstrap_ci(accuracy) if enough else (np.nan, np.nan)
        wilcoxon_p = stats.wilcoxon(accuracy - chance, alternative="greater").pvalue if enough else np.nan
        rows.append({
            "task": task, "n_subjects": len(accuracy), "chance": chance,
            "mean": accuracy.mean(), "sd": accuracy.std(ddof=1) if enough else np.nan,
            "ci95_low": low, "ci95_high": high, "n_above_chance": int((accuracy > chance).sum()),
            "wilcoxon_p": wilcoxon_p, "wilcoxon_p_bonferroni": min(1.0, wilcoxon_p * len(tasks)) if enough else np.nan,
            "t_p": stats.ttest_1samp(accuracy, chance, alternative="greater").pvalue if enough else np.nan,
        })
    return pd.DataFrame(rows)


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, label_a: str = "a", label_b: str = "b") -> pd.DataFrame:
    """두 실험의 참가자별 정확도를 같은 참가자끼리 짝지어 비교한다 (양쪽 Wilcoxon).

    참가자가 2명 미만이면 신뢰구간·p값은 NaN으로 둔다.
    """
    merged = a.merge(b, on=["subject", "task"], suffixes=(f"_{label_a}", f"_{label_b}"))
    rows = []
    for task, group in merged.groupby("task"):
        diff = group[f"accuracy_{label_a}"] - group[f"accuracy_{label_b}"]
        rows.append({"task": task, "n_subjects": len(group), f"mean_{label_a}": group[f"accuracy_{label_a}"].mean(),
                     f"mean_{label_b}": group[f"accuracy_{label_b}"].mean(), "mean_diff": diff.mean(),
                     "ci95_diff": bootstrap_ci(diff.to_numpy()) if len(diff) >= 2 else [np.nan, np.nan],
                     "wilcoxon_p": (np.nan if len(diff) < 2 else
                                    stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0)})
    return pd.DataFrame(rows)


def load_histories(exp_dir: Path) -> pd.DataFrame:
    """끝난 fold의 history.csv를 한 표로 모은다 (학습 곡선 그림용).

    best_epoch 열은 학습 때 실제로 고른 epoch (complete.json 기록)다.
    """
    frames = []
    for completion in sorted(Path(exp_dir).glob("subj*/*/fold*/complete.json")):
        frame = pd.read_csv(completion.parent / "history.csv")
        frame["subject"], frame["task"], frame["fold"] = completion.parts[-4], completion.parts[-3], int(completion.parts[-2][4:])
        frame["best_epoch"] = json.loads(completion.read_text(encoding="utf-8"))["best_epoch"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------
# 대조 학습 실험 (script/train_contrastive.py)
# --------------------------------------------------------------------------

CONTRASTIVE_STAGES = ("probe", "finetune", "prototype")


def find_contrastive_experiments(output_dir: Path) -> pd.DataFrame:
    """대조 학습 결과 폴더 안의 실험 목록과 끝난 fold 수를 표로 돌려준다."""
    rows = []
    for config_file in sorted(Path(output_dir).glob("*/config.yaml")):
        exp_dir, cfg = config_file.parent, load_experiment_config(config_file.parent)
        rows.append({
            "experiment": exp_dir.name, "imagery": cfg["imagery"]["name"], "band": cfg["imagery"]["band"],
            "scope": cfg["imagery"]["scope"], "img_window": cfg["imagery"]["img_window"],
            "model": cfg["model_img"]["name"], "perception_mode": cfg["perception"]["mode"],
            "perception_experiment": cfg["perception"].get("experiment"),
            "probe": cfg["probe"]["enabled"], "finetune": cfg["finetune"]["enabled"],
            "code_version": cfg["code_version"],
            "complete_folds": len(list(exp_dir.glob("subj*/fold*/complete.json"))),
        })
    return pd.DataFrame(rows)


def _load_contrastive_input(subject_dir: Path, task: str, data_cfg: Dict[str, Any]) -> TaskInput:
    return restrict_scope(load_task_input(subject_dir, task, data_cfg["name"], data_cfg["band"],
                                          data_cfg[f"{task}_window"], data_cfg.get("filter")), data_cfg["scope"])


def evaluate_contrastive(exp_dir: Path, repeats: int = 20, device: str = "auto", overwrite: bool = False,
                         perception_root: Path = None) -> pd.DataFrame:
    """대조 학습 실험의 끝난 fold를 심상 test로 평가한다.

    stage 열:
      probe      인코더 고정 + 분류층 (2단계 ①)
      finetune   인코더까지 학습 (2단계 ②)
      prototype  분류층 없이, 심상 test 임베딩을 지각 클래스 중심(지각 train)에 가장 가까운 클래스로 분류
                 (1단계 대조 학습만으로 얻은 표현의 참고용 지표)
    test pseudo-trial 묶음 seed는 train_classifier 평가와 같아서, 같은 fold의 분류 결과와 묶음까지 짝지어진다.
    결과: test_results_r<반복수>.csv, confusion_r<반복수>.npz (키: <stage>)
    perception_root: pretrained 지각 실험들이 있는 폴더 (예: outputs/classification). 주지 않으면
        학습 때 기록한 경로(github/ 기준 상대 경로는 github/에서 해석)를 쓴다.
    """
    from .models import ProjectionHead, class_prototypes, embed_all, prototype_predict

    exp_dir = Path(exp_dir)
    files = result_files(exp_dir, repeats)
    completions = sorted(exp_dir.glob("subj*/fold*/complete.json"))
    if not completions:
        raise FileNotFoundError(f"No finished runs under {exp_dir}")
    if files["results"].exists() and files["confusion"].exists() and not overwrite:
        cached = pd.read_csv(files["results"])
        evaluated_at = min(files["results"].stat().st_mtime, files["confusion"].stat().st_mtime)
        if (len(cached.groupby(["subject", "fold"])) == len(completions)
                and all(path.stat().st_mtime < evaluated_at for path in completions)):
            return cached

    cfg = load_experiment_config(exp_dir)
    img_cfg, per_info, t_cfg = cfg["imagery"], cfg["perception"], cfg["training"]
    per_cfg = per_info["dataset"]
    torch_device = resolve_device(device)
    img_dirs = {p.name: p for p in discover_preprocessed_subjects(resolve_path(img_cfg["data_dir"]))}
    per_dirs = {p.name: p for p in discover_preprocessed_subjects(resolve_path(per_cfg["data_dir"]))}
    rows: List[Dict[str, Any]] = []
    confusion: Dict[str, np.ndarray] = {}
    for subject, subject_runs in itertools.groupby([c.parent for c in completions], key=lambda p: p.parts[-2]):
        img = _load_contrastive_input(img_dirs[subject], "img", img_cfg)
        per = _load_contrastive_input(per_dirs[subject], "per", per_cfg)
        n_classes = int(img.y.max()) + 1
        for run_dir in subject_runs:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            check_same_input(img, manifest["input"]["img"], run_dir)
            check_same_input(per, manifest["input"]["per"], run_dir)
            fold = manifest["fold"]
            split_img = json.loads((run_dir / "split_img.json").read_text(encoding="utf-8"))
            split_per = json.loads((run_dir / "split_per.json").read_text(encoding="utf-8"))
            img_x = standardize(img.x, json.loads((run_dir / "standardizer_img.json").read_text(encoding="utf-8")))
            per_x = standardize(per.x, json.loads((run_dir / "standardizer_per.json").read_text(encoding="utf-8")))

            models: Dict[str, torch.nn.Module] = {}
            for stage in ("probe", "finetune"):
                if (run_dir / stage / "complete.json").exists():
                    model = build_model(cfg["model_img"], img_x.shape[1], n_classes, img.sfreq).to(torch_device)
                    model.load_state_dict(torch.load(run_dir / stage / "best.pt", map_location=torch_device)["model_state"])
                    models[stage] = model
            # prototype: 1단계 가중치로 지각 클래스 중심과 심상 임베딩을 만든다
            state = torch.load(run_dir / "contrastive" / "best.pt", map_location=torch_device)
            enc_img = build_model(cfg["model_img"], img_x.shape[1], n_classes, img.sfreq).to(torch_device)
            enc_img.load_state_dict(state["encoder_img"])
            enc_per = build_model(per_info["model"], per_x.shape[1], n_classes, per.sfreq).to(torch_device)
            if per_info["mode"] == "pretrained":
                # 지각 체크포인트 위치는 학습 때 manifest에 기록한 train_classifier 실험 폴더
                per_dir = (Path(perception_root) / per_info["experiment"] if perception_root
                           else resolve_path(manifest["perception_dir"]))
                per_ckpt = per_dir / subject / "per" / f"fold{fold}" / "best.pt"
                enc_per.load_state_dict(torch.load(per_ckpt, map_location=torch_device)["model_state"])
                head_per = None
            else:
                enc_per.load_state_dict(state["encoder_per"])
                head_per = ProjectionHead(enc_per.embedding_dim, cfg["contrastive"]["projection_dim"]).to(torch_device)
                head_per.load_state_dict(state["head_per"])
            space_dim = enc_per.embedding_dim if head_per is None else cfg["contrastive"]["projection_dim"]
            head_img = ProjectionHead(enc_img.embedding_dim, space_dim).to(torch_device)
            head_img.load_state_dict(state["head_img"])
            per_pseudo = stable_seed(t_cfg["split_seed"], subject, "per", fold, "pseudo")
            proto_x, proto_y = fixed_groupings(per_x, per.y, np.asarray(split_per["train"]), per_cfg["pseudo_trial_size"],
                                               t_cfg["validation_repeats"], stable_seed(per_pseudo, "prototype"))
            with torch.no_grad():
                prototypes = class_prototypes(embed_all(enc_per, head_per, proto_x, torch_device),
                                              torch.from_numpy(proto_y).to(torch_device), n_classes)

            for repeat in range(repeats):
                seed = stable_seed(t_cfg["split_seed"], subject, "img", fold, "pseudo", "test", repeat)
                test_x, test_y = make_pseudo_trials(img_x, img.y, np.asarray(split_img["test"]),
                                                    img_cfg["pseudo_trial_size"], seed)
                predictions = {stage: predict(model, test_x, torch_device) for stage, model in models.items()}
                with torch.no_grad():
                    predictions["prototype"] = prototype_predict(embed_all(enc_img, head_img, test_x, torch_device),
                                                                 prototypes).cpu().numpy()
                for stage, predicted in predictions.items():
                    matrix = confusion.setdefault(stage, np.zeros((n_classes, n_classes), dtype=np.int64))
                    np.add.at(matrix, (test_y, predicted), 1)
                    rows.append({"subject": subject, "task": "img", "stage": stage, "fold": fold, "repeat": repeat,
                                 "n_test": len(test_y), "accuracy": float((predicted == test_y).mean())})
    results = pd.DataFrame(rows)
    np.savez(files["confusion"], **confusion)
    results.to_csv(files["results"], index=False)
    return results


def load_stage_histories(exp_dir: Path, stage: str) -> pd.DataFrame:
    """대조 학습 실험에서 한 단계(contrastive, probe, finetune)의 history.csv를 모은다 (best_epoch 포함)."""
    frames = []
    for completion in sorted(Path(exp_dir).glob(f"subj*/fold*/{stage}/complete.json")):
        frame = pd.read_csv(completion.parent / "history.csv")
        frame["subject"], frame["fold"] = completion.parts[-4], int(completion.parts[-3][4:])
        frame["best_epoch"] = json.loads(completion.read_text(encoding="utf-8"))["best_epoch"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------
# 범주 분류 실험 (script/train_category.py)
# --------------------------------------------------------------------------

CATEGORY_NAMES = ("plant", "animal", "object", "body")   # 클래스 0-2, 3-5, 6-8, 9-11
ITEMS_PER_CATEGORY = 3
CATEGORY_TESTS = ("unseen", "seen")   # unseen: 학습에서 뺀 그림 (주 지표), seen: 본 그림의 다른 시행 (참고)
CATEGORY_CHANCE = {"accuracy": 1 / len(CATEGORY_NAMES), "auc": 0.5}


def find_category_experiments(output_dir: Path) -> pd.DataFrame:
    """범주 분류 결과 폴더 안의 실험 목록, 끝난 fold 수, 참가자 수를 표로 돌려준다."""
    rows = []
    for config_file in sorted(Path(output_dir).glob("*/config.yaml")):
        exp_dir, cfg = config_file.parent, load_experiment_config(config_file.parent)
        completions = list(exp_dir.glob("subj*/fold*/complete.json"))
        rows.append({
            "experiment": exp_dir.name, "input": cfg["dataset"]["name"], "band": cfg["dataset"]["band"],
            "scope": cfg["dataset"]["scope"], "model": cfg["model"]["name"], "img_window": cfg["dataset"]["img_window"],
            "code_version": cfg["code_version"], "complete_folds": len(completions),
            "n_subjects": len({path.parts[-3] for path in completions}),
        })
    return pd.DataFrame(rows)


@torch.no_grad()
def _predict_proba(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    return np.concatenate([torch.softmax(model(torch.from_numpy(x[i:i + batch_size]).to(device)), 1).cpu().numpy()
                           for i in range(0, len(x), batch_size)])


def evaluate_category(exp_dir: Path, repeats: int = 20, device: str = "auto", overwrite: bool = False) -> pd.DataFrame:
    """범주 분류 실험의 끝난 fold를 test_unseen·test_seen으로 평가한다.

    test 입력: 각 test 부분 안에서 같은 그림의 시행끼리 pseudo_trial_size개씩 묶어 평균 (``repeats``가지 묶음),
    train으로 구한 표준화 값. 지표: 정확도(우연 0.25), 범주별 one-vs-rest AUC 평균(우연 0.5).
    결과: test_results_r<반복수>.csv (참가자, fold, test, 반복, 정확도, AUC)와
          confusion_r<반복수>.npz (키: unseen, seen. 실제 그림 12 x 예측 범주 4 횟수 합 — 행을 범주로 더하면 4 x 4)
    결과가 있고 그 뒤 다시 학습한 fold가 없으면 다시 읽는다.
    """
    from sklearn.metrics import roc_auc_score

    exp_dir = Path(exp_dir)
    files = result_files(exp_dir, repeats)
    completions = sorted(exp_dir.glob("subj*/fold*/complete.json"))
    if not completions:
        raise FileNotFoundError(f"No finished runs under {exp_dir}")
    if files["results"].exists() and files["confusion"].exists() and not overwrite:
        cached = pd.read_csv(files["results"])
        evaluated_at = min(files["results"].stat().st_mtime, files["confusion"].stat().st_mtime)
        if (len(cached.groupby(["subject", "fold"])) == len(completions)
                and all(path.stat().st_mtime < evaluated_at for path in completions)):
            return cached

    cfg = load_experiment_config(exp_dir)
    data_cfg = cfg["dataset"]
    n_categories = len(CATEGORY_NAMES)
    torch_device = resolve_device(device)
    subject_dirs = {path.name: path for path in discover_preprocessed_subjects(resolve_path(data_cfg["data_dir"]))}
    rows: List[Dict[str, Any]] = []
    confusion = {test: np.zeros((n_categories * ITEMS_PER_CATEGORY, n_categories), dtype=np.int64)
                 for test in CATEGORY_TESTS}
    for subject, subject_runs in itertools.groupby([c.parent for c in completions], key=lambda p: p.parts[-2]):
        data = restrict_scope(load_task_input(subject_dirs[subject], "img", data_cfg["name"], data_cfg["band"],
                                              data_cfg["img_window"], data_cfg.get("filter")), data_cfg["scope"])
        for run_dir in subject_runs:
            manifest, split, state = (json.loads((run_dir / name).read_text(encoding="utf-8"))
                                      for name in ("manifest.json", "split.json", "standardizer.json"))
            check_same_input(data, manifest["input"], run_dir)
            model = build_model(manifest["model"], data.x.shape[1], n_categories, data.sfreq).to(torch_device)
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location=torch_device)["model_state"])
            fold = manifest["fold"]
            for test, repeat in itertools.product(CATEGORY_TESTS, range(repeats)):
                seed = stable_seed(cfg["training"]["split_seed"], subject, "category", fold, "pseudo", test, repeat)
                x, items = make_pseudo_trials(data.x, data.y, np.asarray(split[f"test_{test}"]),
                                              data_cfg["pseudo_trial_size"], seed)
                y = items // ITEMS_PER_CATEGORY
                proba = _predict_proba(model, standardize(x, state), torch_device)
                predicted = proba.argmax(1)
                np.add.at(confusion[test], (items, predicted), 1)
                rows.append({"subject": subject, "fold": fold, "test": test, "repeat": repeat, "n_test": len(y),
                             "accuracy": float((predicted == y).mean()),
                             "auc": float(roc_auc_score(y, proba, multi_class="ovr", average="macro",
                                                        labels=list(range(n_categories))))})
    results = pd.DataFrame(rows)
    np.savez(files["confusion"], **confusion)
    results.to_csv(files["results"], index=False)
    return results


def category_subject_summary(results: pd.DataFrame) -> pd.DataFrame:
    """묶음 평균 → fold 평균으로 참가자·test 종류별 정확도와 AUC를 만든다."""
    per_fold = results.groupby(["subject", "test", "fold"], as_index=False)[["accuracy", "auc"]].mean()
    return per_fold.groupby(["subject", "test"], as_index=False).agg(
        accuracy=("accuracy", "mean"), auc=("auc", "mean"), n_folds=("fold", "nunique"))


def category_group_statistics(subjects: pd.DataFrame, metric: str) -> Dict[str, Any]:
    """참가자 값(``metric``)이 우연 수준보다 높은지 한쪽 Wilcoxon으로 검정한다 (참가자 복원 추출 95% CI)."""
    score = subjects[metric].to_numpy()
    chance = CATEGORY_CHANCE[metric]
    enough = len(score) >= 2
    low, high = bootstrap_ci(score) if enough else (np.nan, np.nan)
    return {"n_subjects": len(score), "mean": score.mean(), "sd": score.std(ddof=1) if enough else np.nan,
            "ci95_low": low, "ci95_high": high, "n_above_chance": int((score > chance).sum()),
            "wilcoxon_p": stats.wilcoxon(score - chance, alternative="greater").pvalue if enough else np.nan}
