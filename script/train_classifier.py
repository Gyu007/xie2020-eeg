#!/usr/bin/env python3
"""참가자·과제별 독립 12-class 분류 학습 (TFR 또는 전압 입력, EEGNet 또는 EEG-Conformer).

설정은 config/config.yaml(메인)과 config/dataset/*.yaml, config/model/*.yaml을 hydra로 읽는다.
dataset.bands와 dataset.scopes에 여러 값을 적으면 모든 (대역, 범위) 조합을 차례로 학습한다.
test 평가는 하지 않는다. 평가는 notebook/classification_results.ipynb에서 한다.

출력: (대역, 범위) 조합마다 실험 폴더 하나
      <run.output_dir>/<입력>_<대역>_<범위>_<모델>_<해시>/
        config.yaml                       이 실험을 정하는 설정과 코드 버전
        subjXX/<과제>/foldK/              manifest.json, split.json, standardizer.json,
                                           history.csv, best.pt, complete.json
해시는 설정(시간 구간, 학습률 등)과 학습 코드(SOURCE_FILES)의 내용으로 만든다.
설정이나 코드가 하나라도 바뀌면 새 폴더에 저장되므로, 옛 코드의 결과와 섞이지 않는다.
같은 설정·코드로 다시 실행하면 끝난 fold는 건너뛴다 (run.overwrite=true면 다시 학습).

평가 설계
---------
- 참가자·과제마다 따로 학습한다 (피험자 내 분류).
- 원래 시행을 StratifiedKFold로 train+검증 / test로 나누고, train+검증 안에서 다시
  검증 세트를 층화 추출한다. 세 부분은 원래 시행 단위로 겹치지 않는다.
- pseudo-trial은 각 부분 **안에서만** 같은 클래스 시행을 묶어 평균한다
  (train은 epoch마다 새로 묶고, 검증은 처음에 validation_repeats가지로 묶어 끝까지 고정,
  test는 평가 때 여러 번 묶음). 크기로 나누어떨어지지 않는 클래스별 나머지 시행은 버린다.
- 표준화(채널별 평균·표준편차)는 train 원래 시행으로만 구한다 (training.standardize=false면
  하지 않고, 입력 단위(TFR dB, 전압) 그대로 쓴다).
- 체크포인트는 검증으로만 고른다 (기본: 묶음 평균 정확도, 같으면 손실이 낮은 쪽).
  검증 손실은 과신 때문에 학습 초반부터 오르므로, 손실만으로 고르면 우연 수준 근처의
  초반 epoch가 뽑힌다 (참가자 4명 진단, 2026-09-27). test는 학습 중에 쓰지 않는다
  (평가는 ``core/evaluation.py``).

예시 (github/ 폴더에서)
----
    python script/train_classifier.py                                   # TFR alpha, posterior, EEGNet
    python script/train_classifier.py "dataset.bands=[theta,alpha,beta]" "dataset.scopes=[whole,posterior]"
    python script/train_classifier.py dataset=voltage model=eegconformer
    python script/train_classifier.py dataset.subjects=[subj01] training.folds=[0] training.epochs=5
    python script/train_classifier.py -m dataset=tfr,voltage model=eegnet,eegconformer
    python script/train_classifier.py --cfg job                          # 합쳐진 설정만 출력
"""

import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

# 어느 위치에서 실행하든 github/ 폴더를 기준으로 core/와 config/를 찾도록 한다.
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

# 학습 결과를 바꿀 수 있는 코드. 이 중 하나라도 바뀌면 실험 폴더가 새로 생긴다.
SOURCE_FILES = [ROOT / "script" / "train_classifier.py"] + sorted((ROOT / "core" / "dataset").glob("*.py")) + sorted(
    (ROOT / "core" / "models").glob("*.py")) + [ROOT / "core" / f"{name}.py" for name in ("train", "utils", "region", "preprocessing")]
# 실험 폴더를 정하지 않는 설정: 일부 참가자·과제·fold만 돌려도 같은 실험 폴더에 이어서 쌓인다.
RUN_SELECTION = {"dataset": ("subjects", "tasks"), "training": ("folds",)}


def train_fold(
    x: np.ndarray, y: np.ndarray, split: Dict[str, np.ndarray], sfreq: float,
    manifest: Dict[str, Any], run_dir: Path, device: torch.device, logger, overwrite: bool = False,
) -> None:
    """fold 하나를 학습해 ``run_dir``에 저장한다. 끝난 fold(complete.json)는 건너뛴다.

    manifest: 참가자·과제·fold, 모델·학습·입력 설정을 담은 사전 (그대로 저장된다)
    저장 파일: manifest.json, split.json(원래 시행 번호), standardizer.json,
               history.csv(epoch별 손실·정확도, 검증은 묶음 평균), best.pt(선택 기준 최고 가중치),
               complete.json
    """
    if (run_dir / "complete.json").exists() and not overwrite:
        logger.info("Skip finished run: %s", run_dir)
        return
    train_cfg, pseudo_size = manifest["training"], manifest["dataset"]["pseudo_trial_size"]
    seed = stable_seed(train_cfg["seed"], manifest["subject"], manifest["task"], manifest["fold"])
    generator = set_seed(seed, train_cfg["deterministic"])
    pseudo_seed = stable_seed(train_cfg["split_seed"], manifest["subject"], manifest["task"], manifest["fold"], "pseudo")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "complete.json").unlink(missing_ok=True)
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "split.json", {part: split[part].tolist() for part in PARTS})
    # standardize=false면 평균 0, 표준편차 1로 기록해 평가 코드가 같은 방식으로 읽게 한다 (값은 그대로)
    state = (fit_standardizer(x, split["train"]) if train_cfg["standardize"]
             else {"mean": [0.0] * x.shape[1], "std": [1.0] * x.shape[1]})
    write_json(run_dir / "standardizer.json", state)

    # 검증 시행을 여러 가지로 묶어 이어 붙이고 끝까지 고정한다. 묶음마다 입력 수가 같으므로
    # 전체 손실·정확도가 곧 묶음별 값의 평균이다 (어떻게 묶였는지에 따른 우연을 줄임).
    repeats = train_cfg["validation_repeats"] if pseudo_size else 1
    val_set = ClassificationDataset(x, y, split["validation"], pseudo_size, state).regroup(
        [stable_seed(pseudo_seed, "validation", r) for r in range(repeats)])
    val_loader = make_loader(val_set, train_cfg["batch_size"], False, generator)
    train_set = ClassificationDataset(x, y, split["train"], pseudo_size, state)
    model = build_model(manifest["model"], x.shape[1], int(y.max()) + 1, sfreq).to(device)
    model.constrain_weights()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    logger.info(
        "Train %s | original trials train/val/test %d/%d/%d | pseudo_trial_size %d | validation %d groupings"
        " x %d inputs | select by %s | parameters %d",
        run_dir, *(len(split[part]) for part in PARTS), pseudo_size, repeats, len(val_set) // repeats,
        train_cfg["selection_metric"], sum(p.numel() for p in model.parameters()),
    )

    best, best_epoch, stale = {"accuracy": -1.0, "loss": float("inf")}, 0, 0
    started = time.perf_counter()
    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy"])
        for epoch in range(1, train_cfg["epochs"] + 1):
            # train pseudo-trial은 epoch마다 새로 묶는다 (같은 시행 조합만 외우지 않도록)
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
            # patience가 null이면 조기 종료 없이 epochs까지 학습한다 (체크포인트 선택은 그대로)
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
    """(대역, 범위) 조합마다 실험을 정하는 설정 사전을 만든다.

    dataset.bands/scopes 목록은 band/scope 한 값으로 바꾼다.
    run.*과 참가자·과제·fold 목록은 빼고, 학습 코드 버전(code_version)을 넣는다.
    """
    container = OmegaConf.to_container(cfg, resolve=True)
    base = {key: dict(container[key]) for key in ("dataset", "model", "training")}
    for section, keys in RUN_SELECTION.items():
        for key in keys:
            base[section].pop(key)
    bands, scopes = base["dataset"].pop("bands"), base["dataset"].pop("scopes")
    if not bands or not scopes or len(set(bands)) != len(bands) or len(set(scopes)) != len(scopes):
        raise ValueError("dataset.bands and dataset.scopes need unique, non-empty lists")
    code_version = source_hash(SOURCE_FILES)
    identities = []
    for band in bands:
        for scope in scopes:
            dataset = dict(base["dataset"], band=band, scope=scope)
            identities.append({**base, "dataset": dataset, "code_version": code_version})
    return identities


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
    train_cfg = identities[0]["training"]
    folds = list(cfg.training.folds) if cfg.training.folds is not None else list(range(train_cfg["n_folds"]))
    device = resolve_device(cfg.run.device)

    # 입력은 대역마다 다르므로(TFR 주파수 평균, 전압 대역통과) 대역 단위로 읽는다
    for band in dict.fromkeys(identity["dataset"]["band"] for identity in identities):
        group = [(identity, path) for identity, path in zip(identities, exp_dirs)
                 if identity["dataset"]["band"] == band]
        data_cfg = group[0][0]["dataset"]
        subject_dirs = discover_preprocessed_subjects(resolve_path(data_cfg["data_dir"]), cfg.dataset.subjects)
        logger.info("Band %s: %s | participants %d x tasks %s x scopes %s x folds %s | device %s",
                    band, data_cfg["data_dir"], len(subject_dirs), list(cfg.dataset.tasks),
                    [identity["dataset"]["scope"] for identity, _ in group], folds, device)
        for subject_dir in subject_dirs:
            for task in cfg.dataset.tasks:
                full = load_task_input(subject_dir, task, data_cfg["name"], band, data_cfg[f"{task}_window"],
                                       data_cfg.get("filter"))
                logger.info("%s %s %s: input %s (trial x channel x time), %.3f~%.3f s at %.0f Hz, %d trials/class",
                            subject_dir.name, task, band, full.x.shape, full.times[0], full.times[-1],
                            full.sfreq, full.trials_per_class)
                # 분할은 참가자·과제마다 고정 (입력·대역·범위·모델이 달라도 같은 fold를 쓴다)
                splits = make_splits(full.y, train_cfg["n_folds"], train_cfg["validation_fraction"],
                                     stable_seed(train_cfg["split_seed"], subject_dir.name, task))
                for identity, exp_dir in group:
                    data = restrict_scope(full, identity["dataset"]["scope"])
                    # 입력을 한 번 제대로 읽은 뒤에 실험 폴더를 만든다 (설정 오류로 빈 폴더가 남지 않게)
                    if not (exp_dir / "config.yaml").exists():
                        exp_dir.mkdir(parents=True, exist_ok=True)
                        OmegaConf.save(OmegaConf.create(identity), exp_dir / "config.yaml")
                    for fold in folds:
                        manifest = {
                            **identity, "experiment": exp_dir.name, "subject": subject_dir.name,
                            "task": task, "fold": fold,
                            "input": {"shape": list(data.x.shape), "times": data.times.tolist(),
                                      "sfreq": data.sfreq, "channel_names": data.channel_names,
                                      "trials_per_class": data.trials_per_class,
                                      "preprocessing": data.preprocessing},
                        }
                        train_fold(data.x, data.y, splits[fold], data.sfreq, manifest,
                                   exp_dir / subject_dir.name / task / f"fold{fold}", device, logger,
                                   overwrite=cfg.run.overwrite)
    logger.info("Finished:\n  %s", "\n  ".join(str(path) for path in exp_dirs))
    return exp_dirs


@hydra.main(version_base="1.3", config_path="../config", config_name="config")
def main(cfg: DictConfig) -> None:
    logger = Logger(Path(__file__).name, resolve_path(cfg.run.log_dir))
    try:
        run(cfg, logger)
    except Exception as error:
        logger.exception("Execution failed: %s", error)  # 오류 내용과 위치를 로그 파일에도 남긴다
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
