#!/usr/bin/env python3
"""참가자 합동 12-class 분류 학습: fold마다 모든 참가자의 train 시행으로 모델 하나를 학습한다.

train_classifier.py(참가자별 학습)와 같은 설정 파일(config/config.yaml)을 쓰고, 분할·묶음 규칙을 그대로 따른다.
test 평가는 하지 않는다. 평가는 script/eval_pooled.py에서 한다.

평가 설계
---------
- 참가자·과제마다 train_classifier.py와 **같은 seed로** 원래 시행을 train / 검증 / test로 나눈다.
  그래서 각 참가자의 test 시행은 참가자별 학습 실험과 똑같다 (같은 참가자끼리 바로 비교 가능).
- fold k 모델 하나 = 모든 참가자의 fold k train 시행으로 학습, 모든 참가자의 fold k 검증 시행으로 체크포인트 선택.
- 표준화(채널별 평균·표준편차)는 참가자마다 그 참가자의 train 원래 시행으로 따로 구한다.
- pseudo-trial은 같은 참가자·같은 분할·같은 클래스 안에서만 묶는다 (seed도 참가자별 학습과 같은 규칙).

출력: <run.output_dir>/<입력>_<대역>_<범위>_<모델>_pooled_<해시>/
        config.yaml, <과제>/foldK/{manifest.json, splits.json, standardizers.json, history.csv, best.pt, complete.json}

예시 (github/ 폴더에서)
----
    python script/train_pooled.py dataset=tfr "dataset.subjects=null" "dataset.tasks=[img]" \
        training.batch_size=64 training.epochs=100 run.output_dir=outputs/pooled_classification
"""

import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import ConcatDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hydra  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from core import Logger  # noqa: E402
from core.dataset import (PARTS, ClassificationDataset, discover_preprocessed_subjects,  # noqa: E402
                          fit_standardizer, load_task_input, make_loader, make_splits, restrict_scope, stable_seed)
from core.evaluation import resolve_path  # noqa: E402
from core.models import build_model  # noqa: E402
from core.train import is_better, run_epoch  # noqa: E402
from core.utils import config_hash, resolve_device, set_seed, source_hash, write_json  # noqa: E402

SOURCE_FILES = [ROOT / "script" / "train_pooled.py"] + sorted((ROOT / "core" / "dataset").glob("*.py")) + sorted(
    (ROOT / "core" / "models").glob("*.py")) + [ROOT / "core" / f"{name}.py" for name in ("train", "utils", "region", "preprocessing")]
EVAL_BATCH = 512   # 검증은 기울기가 없어 큰 배치로 빠르게 돈다 (결과는 배치 크기와 무관)


def load_subjects(cfg: DictConfig, identity: Dict[str, Any], task: str, logger) -> Dict[str, Dict[str, Any]]:
    """참가자마다 입력·분할을 읽는다. 분할 seed는 train_classifier.py와 같다."""
    data_cfg, train_cfg = identity["dataset"], identity["training"]
    subjects = {}
    for subject_dir in discover_preprocessed_subjects(resolve_path(data_cfg["data_dir"]), cfg.dataset.subjects):
        full = load_task_input(subject_dir, task, data_cfg["name"], data_cfg["band"], data_cfg[f"{task}_window"],
                               data_cfg.get("filter"))
        data = restrict_scope(full, data_cfg["scope"])
        splits = make_splits(data.y, train_cfg["n_folds"], train_cfg["validation_fraction"],
                             stable_seed(train_cfg["split_seed"], subject_dir.name, task))
        subjects[subject_dir.name] = {"x": data.x, "y": data.y, "splits": splits, "sfreq": data.sfreq,
                                      "trials_per_class": data.trials_per_class}
        logger.info("%s %s: input %s, %d trials/class", subject_dir.name, task, data.x.shape, data.trials_per_class)
    shapes = {s["x"].shape[1:] for s in subjects.values()}
    if len(shapes) != 1 or len({s["sfreq"] for s in subjects.values()}) != 1:
        raise ValueError(f"Participants differ in input shape or sampling rate: {shapes}")
    return subjects


def train_fold(subjects: Dict[str, Dict[str, Any]], identity: Dict[str, Any], task: str, fold: int,
               run_dir: Path, device: torch.device, logger, overwrite: bool = False) -> None:
    if (run_dir / "complete.json").exists() and not overwrite:
        logger.info("Skip finished run: %s", run_dir)
        return
    train_cfg, pseudo_size = identity["training"], identity["dataset"]["pseudo_trial_size"]
    seed = stable_seed(train_cfg["seed"], "pooled", task, fold)
    generator = set_seed(seed, train_cfg["deterministic"])

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "complete.json").unlink(missing_ok=True)
    names = sorted(subjects)
    write_json(run_dir / "manifest.json", {**identity, "task": task, "fold": fold, "subjects": names})
    write_json(run_dir / "splits.json", {name: {part: subjects[name]["splits"][fold][part].tolist() for part in PARTS}
                                         for name in names})
    states = {name: fit_standardizer(subjects[name]["x"], subjects[name]["splits"][fold]["train"]) for name in names}
    write_json(run_dir / "standardizers.json", states)

    repeats = train_cfg["validation_repeats"] if pseudo_size else 1
    train_sets, val_sets, pseudo_seeds = [], [], {}
    for name in names:
        s, split = subjects[name], subjects[name]["splits"][fold]
        pseudo_seeds[name] = stable_seed(train_cfg["split_seed"], name, task, fold, "pseudo")
        train_sets.append(ClassificationDataset(s["x"], s["y"], split["train"], pseudo_size, states[name]))
        val_sets.append(ClassificationDataset(s["x"], s["y"], split["validation"], pseudo_size, states[name]).regroup(
            [stable_seed(pseudo_seeds[name], "validation", r) for r in range(repeats)]))
    val_loader = make_loader(ConcatDataset(val_sets), EVAL_BATCH, False, generator)
    first = subjects[names[0]]
    model = build_model(identity["model"], first["x"].shape[1], int(first["y"].max()) + 1, first["sfreq"]).to(device)
    model.constrain_weights()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    logger.info("Train %s | %d participants | validation %d inputs | parameters %d", run_dir, len(names),
                sum(len(v) for v in val_sets), sum(p.numel() for p in model.parameters()))

    best, best_epoch, stale = {"accuracy": -1.0, "loss": float("inf")}, 0, 0
    started = time.perf_counter()
    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy"])
        for epoch in range(1, train_cfg["epochs"] + 1):
            for name, train_set in zip(names, train_sets):
                train_set.regroup([stable_seed(pseudo_seeds[name], "train", epoch)])
            train = run_epoch(model, make_loader(ConcatDataset(train_sets), train_cfg["batch_size"], True, generator),
                              device, optimizer, train_cfg["grad_clip"])
            val = run_epoch(model, val_loader, device)
            writer.writerow([epoch, train["loss"], train["accuracy"], val["loss"], val["accuracy"]])
            handle.flush()
            if is_better(val, best, train_cfg["selection_metric"]):
                best, best_epoch, stale = val, epoch, 0
                torch.save({"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "best_epoch": epoch}, run_dir / "best.pt.tmp")
                (run_dir / "best.pt.tmp").replace(run_dir / "best.pt")
            else:
                stale += 1
            if epoch % 5 == 0 or stale == 0:
                logger.info("epoch %3d | train loss %.4f acc %.3f | val loss %.4f acc %.3f%s", epoch,
                            train["loss"], train["accuracy"], val["loss"], val["accuracy"], " *" if stale == 0 else "")
            if train_cfg["patience"] is not None and stale >= train_cfg["patience"]:
                logger.info("Early stop at epoch %d (best %d)", epoch, best_epoch)
                break
    write_json(run_dir / "complete.json", {
        "best_epoch": best_epoch, "best_validation_accuracy": best["accuracy"],
        "best_validation_loss": best["loss"], "effective_seed": seed,
        "elapsed_seconds": time.perf_counter() - started, "device": str(device), "torch_version": torch.__version__,
    })
    if device.type == "cuda":
        torch.cuda.empty_cache()


def experiment_identity(cfg: DictConfig) -> Dict[str, Any]:
    container = OmegaConf.to_container(cfg, resolve=True)
    base = {key: dict(container[key]) for key in ("dataset", "model", "training")}
    for key in ("subjects", "tasks"):
        base["dataset"].pop(key)
    base["training"].pop("folds")
    bands, scopes = base["dataset"].pop("bands"), base["dataset"].pop("scopes")
    if len(bands) != 1 or len(scopes) != 1:
        raise ValueError("train_pooled.py trains one (band, scope) at a time")
    base["dataset"].update(band=bands[0], scope=scopes[0])
    # 참가자 목록은 모델을 바꾸므로 실험을 정한다 (일부 참가자만 합친 실험과 섞이지 않게)
    base["subjects"] = cfg.dataset.subjects if cfg.dataset.subjects is None else list(cfg.dataset.subjects)
    return {**base, "code_version": source_hash(SOURCE_FILES)}


@hydra.main(version_base="1.3", config_path="../config", config_name="config")
def main(cfg: DictConfig) -> None:
    logger = Logger(Path(__file__).name, resolve_path(cfg.run.log_dir))
    try:
        identity = experiment_identity(cfg)
        d = identity["dataset"]
        exp_dir = resolve_path(cfg.run.output_dir) / (
            f"{d['name']}_{d['band']}_{d['scope']}_{identity['model']['name']}_pooled_{config_hash(identity)}")
        logger.info("Config:\n%s\nExperiment %s", OmegaConf.to_yaml(cfg), exp_dir)
        exp_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(identity), exp_dir / "config.yaml")
        device = resolve_device(cfg.run.device)
        folds = list(cfg.training.folds) if cfg.training.folds is not None else list(range(identity["training"]["n_folds"]))
        for task in cfg.dataset.tasks:
            subjects = load_subjects(cfg, identity, task, logger)
            for fold in folds:
                train_fold(subjects, identity, task, fold, exp_dir / task / f"fold{fold}", device, logger,
                           overwrite=cfg.run.overwrite)
        logger.info("Finished: %s", exp_dir)
    except Exception as error:
        logger.exception("Execution failed: %s", error)
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
