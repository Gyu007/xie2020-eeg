#!/usr/bin/env python3
"""참가자별 심상 범주(4-class) 분류 학습: 범주마다 그림 하나를 학습에서 완전히 빼고 그 그림으로 test한다.

클래스마다 그림이 1장뿐이라, 같은 그림의 다른 시행으로 test하면 그림을 알아보기만 해도 범주를 맞힐 수 있다.
그래서 fold마다 범주별로 그림 하나(클래스 3c + fold)를 빼서 test(unseen)로만 쓰고, 나머지 8장으로 학습한다.
범주 정의와 빼는 순서는 config/category.yaml에 결과를 보기 전에 고정해 두었다.
test 평가는 하지 않는다. 평가는 script/eval_category.py에서 한다.

분할 (참가자·fold마다, 입력·대역·범위·모델이 달라도 같다)
----
- test_unseen: 뺀 그림 4장의 모든 시행 (주 지표)
- 학습에 쓰는 그림 8장의 시행을 그림 단위로 층화해 train / validation / test_seen으로 나눈다
  (test_seen = 본 그림의 처음 보는 시행, 참고용. validation = 체크포인트 선택용)
- pseudo-trial은 각 부분 안에서 **같은 그림의 시행끼리만** 묶어 평균한 뒤 범주 번호를 붙인다.
- 표준화(채널별 평균·표준편차)는 train 원래 시행으로만 구한다.

출력: <run.output_dir>/<입력>_<대역>_<범위>_<모델>_<해시>/
        config.yaml
        subjXX/foldK/   manifest.json, split.json, standardizer.json, history.csv, best.pt, complete.json

예시 (github/ 폴더에서)
----
    python script/train_category.py dataset=tfr "dataset.subjects=[subj01, subj05]"
    python script/train_category.py dataset=voltage "dataset.bands=[alpha]" "dataset.scopes=[posterior]"
    python script/train_category.py dataset.subjects=[subj01] training.folds=[0] training.epochs=5   # 시험 실행
"""

import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hydra  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from core import Logger  # noqa: E402
from core.dataset import (ClassificationDataset, discover_preprocessed_subjects, fit_standardizer,  # noqa: E402
                          load_task_input, make_loader, restrict_scope, stable_seed)
from core.evaluation import resolve_path  # noqa: E402
from core.models import build_model  # noqa: E402
from core.train import is_better, run_epoch  # noqa: E402
from core.utils import config_hash, resolve_device, set_seed, source_hash, write_json  # noqa: E402

SOURCE_FILES = [ROOT / "script" / "train_category.py"] + sorted((ROOT / "core" / "dataset").glob("*.py")) + sorted(
    (ROOT / "core" / "models").glob("*.py")) + [ROOT / "core" / f"{name}.py" for name in ("train", "utils", "region", "preprocessing")]
RUN_SELECTION = {"dataset": ("subjects", "tasks"), "training": ("folds",)}

CATEGORIES = ("plant", "animal", "object", "body")   # 클래스 0-2, 3-5, 6-8, 9-11
ITEMS_PER_CATEGORY = 3
N_FOLDS = ITEMS_PER_CATEGORY                          # fold k = 범주마다 k번째 그림을 뺀다
SPLIT_PARTS = ("train", "validation", "test_seen", "test_unseen")


def heldout_items(fold: int) -> List[int]:
    """fold에서 학습에서 빼는 클래스(그림) 번호: 범주마다 하나씩."""
    return [category * ITEMS_PER_CATEGORY + fold for category in range(len(CATEGORIES))]


def make_category_splits(y: np.ndarray, validation_fraction: float, seen_test_fraction: float,
                         seed: int) -> List[Dict[str, np.ndarray]]:
    """fold마다 원래 시행 번호를 train / validation / test_seen / test_unseen으로 나눈다.

    y는 클래스(그림) 번호다. 학습에 쓰는 그림의 시행은 그림 단위로 층화해 나눈다.
    """
    if not 0 < validation_fraction < 1 or not 0 < seen_test_fraction < 1:
        raise ValueError("validation_fraction and seen_test_fraction must be in (0, 1)")
    if int(y.max()) + 1 != len(CATEGORIES) * ITEMS_PER_CATEGORY:
        raise ValueError(f"Expected {len(CATEGORIES) * ITEMS_PER_CATEGORY} classes, got {int(y.max()) + 1}")
    splits = []
    for fold in range(N_FOLDS):
        unseen = np.isin(y, heldout_items(fold))
        seen = np.flatnonzero(~unseen)
        development, test_seen = train_test_split(
            seen, test_size=seen_test_fraction, stratify=y[seen],
            random_state=stable_seed(seed, "seen_test", fold) % (2**32 - 1))
        train, validation = train_test_split(
            development, test_size=validation_fraction, stratify=y[development],
            random_state=stable_seed(seed, "validation", fold) % (2**32 - 1))
        split = {"train": np.sort(train), "validation": np.sort(validation), "test_seen": np.sort(test_seen),
                 "test_unseen": np.flatnonzero(unseen)}
        sets = [set(split[part].tolist()) for part in SPLIT_PARTS]
        if any(sets[i] & sets[j] for i in range(len(sets)) for j in range(i + 1, len(sets))):
            raise AssertionError("Trials overlap between parts")
        if np.isin(y[np.concatenate([train, validation, test_seen])], heldout_items(fold)).any():
            raise AssertionError("A held-out item leaked into the seen parts")
        splits.append(split)
    return splits


class CategoryDataset(ClassificationDataset):
    """같은 그림(클래스)의 시행끼리 묶어 평균한 뒤 라벨을 범주 번호(클래스 // 3)로 바꾼다."""

    def regroup(self, seeds: Sequence[int]) -> "CategoryDataset":
        super().regroup(seeds)
        self.labels = self.labels // ITEMS_PER_CATEGORY
        return self


def train_fold(x: np.ndarray, y: np.ndarray, split: Dict[str, np.ndarray], sfreq: float,
               manifest: Dict[str, Any], run_dir: Path, device: torch.device, logger, overwrite: bool = False) -> None:
    """fold 하나를 학습해 ``run_dir``에 저장한다. 끝난 fold(complete.json)는 건너뛴다."""
    if (run_dir / "complete.json").exists() and not overwrite:
        logger.info("Skip finished run: %s", run_dir)
        return
    train_cfg, pseudo_size = manifest["training"], manifest["dataset"]["pseudo_trial_size"]
    seed = stable_seed(train_cfg["seed"], manifest["subject"], "category", manifest["fold"])
    generator = set_seed(seed, train_cfg["deterministic"])
    pseudo_seed = stable_seed(train_cfg["split_seed"], manifest["subject"], "category", manifest["fold"], "pseudo")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "complete.json").unlink(missing_ok=True)
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "split.json", {part: split[part].tolist() for part in SPLIT_PARTS})
    state = (fit_standardizer(x, split["train"]) if train_cfg["standardize"]
             else {"mean": [0.0] * x.shape[1], "std": [1.0] * x.shape[1]})
    write_json(run_dir / "standardizer.json", state)

    repeats = train_cfg["validation_repeats"] if pseudo_size else 1
    val_set = CategoryDataset(x, y, split["validation"], pseudo_size, state).regroup(
        [stable_seed(pseudo_seed, "validation", r) for r in range(repeats)])
    val_loader = make_loader(val_set, train_cfg["batch_size"], False, generator)
    train_set = CategoryDataset(x, y, split["train"], pseudo_size, state)
    model = build_model(manifest["model"], x.shape[1], len(CATEGORIES), sfreq).to(device)
    model.constrain_weights()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    logger.info(
        "Train %s | held-out items %s | original trials train/val/test_seen/test_unseen %d/%d/%d/%d"
        " | pseudo_trial_size %d | validation %d groupings x %d inputs | parameters %d",
        run_dir, manifest["heldout_items"], *(len(split[part]) for part in SPLIT_PARTS), pseudo_size, repeats,
        len(val_set) // repeats, sum(p.numel() for p in model.parameters()),
    )

    best, best_epoch, stale = {"accuracy": -1.0, "loss": float("inf")}, 0, 0
    started = time.perf_counter()
    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy"])
        for epoch in range(1, train_cfg["epochs"] + 1):
            train_set.regroup([stable_seed(pseudo_seed, "train", epoch)])
            train = run_epoch(model, make_loader(train_set, train_cfg["batch_size"], True, generator),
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
            if epoch % 10 == 0 or stale == 0:
                logger.info("epoch %3d | train loss %.4f acc %.3f | val loss %.4f acc %.3f%s", epoch,
                            train["loss"], train["accuracy"], val["loss"], val["accuracy"], " *" if stale == 0 else "")
            if train_cfg["patience"] is not None and stale >= train_cfg["patience"]:
                logger.info("Early stop at epoch %d (best %d)", epoch, best_epoch)
                break
    write_json(run_dir / "complete.json", {
        "best_epoch": best_epoch, "best_validation_accuracy": best["accuracy"],
        "best_validation_loss": best["loss"], "effective_seed": seed,
        "pseudo_seed": pseudo_seed, "elapsed_seconds": time.perf_counter() - started,
        "device": str(device), "torch_version": torch.__version__,
    })
    if device.type == "cuda":
        torch.cuda.empty_cache()


def experiment_configs(cfg: DictConfig) -> List[Dict[str, Any]]:
    """(대역, 범위) 조합마다 실험을 정하는 설정 사전을 만든다 (train_classifier.py와 같은 규칙)."""
    container = OmegaConf.to_container(cfg, resolve=True)
    base = {key: dict(container[key]) for key in ("dataset", "model", "training", "category")}
    for section, keys in RUN_SELECTION.items():
        for key in keys:
            base[section].pop(key)
    base["training"].pop("n_folds")  # fold 수는 범주당 그림 수(3)로 정해진다
    base["dataset"].pop("per_window")  # 심상만 쓴다
    bands, scopes = base["dataset"].pop("bands"), base["dataset"].pop("scopes")
    if not bands or not scopes or len(set(bands)) != len(bands) or len(set(scopes)) != len(scopes):
        raise ValueError("dataset.bands and dataset.scopes need unique, non-empty lists")
    code_version = source_hash(SOURCE_FILES)
    return [{**base, "dataset": dict(base["dataset"], band=band, scope=scope), "code_version": code_version}
            for band in bands for scope in scopes]


def experiment_dir(cfg: DictConfig, identity: Dict[str, Any]) -> Path:
    data_cfg = identity["dataset"]
    name = f"{data_cfg['name']}_{data_cfg['band']}_{data_cfg['scope']}_{identity['model']['name']}"
    return resolve_path(cfg.run.output_dir) / f"{name}_{config_hash(identity)}"


def run(cfg: DictConfig, logger: Logger) -> List[Path]:
    identities = experiment_configs(cfg)
    exp_dirs = [experiment_dir(cfg, identity) for identity in identities]
    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))
    logger.info("Code version %s | experiments:\n  %s", identities[0]["code_version"],
                "\n  ".join(str(path) for path in exp_dirs))
    train_cfg, category_cfg = identities[0]["training"], identities[0]["category"]
    folds = list(cfg.training.folds) if cfg.training.folds is not None else list(range(N_FOLDS))
    if any(fold not in range(N_FOLDS) for fold in folds):
        raise ValueError(f"training.folds must be within 0..{N_FOLDS - 1}, got {folds}")
    device = resolve_device(cfg.run.device)

    for band in dict.fromkeys(identity["dataset"]["band"] for identity in identities):
        group = [(identity, path) for identity, path in zip(identities, exp_dirs)
                 if identity["dataset"]["band"] == band]
        data_cfg = group[0][0]["dataset"]
        subject_dirs = discover_preprocessed_subjects(resolve_path(data_cfg["data_dir"]), cfg.dataset.subjects)
        logger.info("Band %s: %s | participants %d x scopes %s x folds %s | device %s", band, data_cfg["data_dir"],
                    len(subject_dirs), [identity["dataset"]["scope"] for identity, _ in group], folds, device)
        for subject_dir in subject_dirs:
            full = load_task_input(subject_dir, "img", data_cfg["name"], band, data_cfg["img_window"],
                                   data_cfg.get("filter"))
            logger.info("%s img %s: input %s (trial x channel x time), %.3f~%.3f s at %.0f Hz, %d trials/class",
                        subject_dir.name, band, full.x.shape, full.times[0], full.times[-1], full.sfreq,
                        full.trials_per_class)
            splits = make_category_splits(full.y, train_cfg["validation_fraction"], category_cfg["seen_test_fraction"],
                                          stable_seed(train_cfg["split_seed"], subject_dir.name, "category"))
            for identity, exp_dir in group:
                data = restrict_scope(full, identity["dataset"]["scope"])
                if not (exp_dir / "config.yaml").exists():
                    exp_dir.mkdir(parents=True, exist_ok=True)
                    OmegaConf.save(OmegaConf.create(identity), exp_dir / "config.yaml")
                for fold in folds:
                    manifest = {
                        **identity, "experiment": exp_dir.name, "subject": subject_dir.name, "task": "img",
                        "fold": fold, "categories": list(CATEGORIES), "heldout_items": heldout_items(fold),
                        "input": {"shape": list(data.x.shape), "times": data.times.tolist(),
                                  "sfreq": data.sfreq, "channel_names": data.channel_names,
                                  "trials_per_class": data.trials_per_class,
                                  "preprocessing": data.preprocessing},
                    }
                    train_fold(data.x, data.y, splits[fold], data.sfreq, manifest,
                               exp_dir / subject_dir.name / f"fold{fold}", device, logger, overwrite=cfg.run.overwrite)
    logger.info("Finished:\n  %s", "\n  ".join(str(path) for path in exp_dirs))
    return exp_dirs


@hydra.main(version_base="1.3", config_path="../config", config_name="category")
def main(cfg: DictConfig) -> None:
    logger = Logger(Path(__file__).name, resolve_path(cfg.run.log_dir))
    try:
        run(cfg, logger)
    except Exception as error:
        logger.exception("Execution failed: %s", error)
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
