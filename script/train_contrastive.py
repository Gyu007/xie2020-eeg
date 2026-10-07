#!/usr/bin/env python3
"""지각-심상 교차 대조 학습 → 심상 분류 학습 (참가자·fold별, 피험자 내).

설정은 config/contrastive.yaml(메인)을 hydra로 읽는다. 심상·지각 입력과 모델은
config/dataset/*.yaml, config/model/*.yaml을 그대로 쓴다.
  1단계 대조 학습: 심상 인코더를 지각 임베딩 공간에 클래스 단위로 맞춘다
                   (perception.mode = pretrained: train_classifier 지각 체크포인트 고정 / scratch: 함께 학습)
  2단계 심상 분류: probe(인코더 고정 + 분류층), finetune(인코더까지 학습). 켜고 끌 수 있다.
test 평가는 하지 않는다. 평가는 notebook/contrastive_results.ipynb에서 한다.

분할은 train_classifier와 같은 규칙(stable_seed(split_seed, 참가자, 과제))이라, 분할 설정이 같으면
같은 fold 번호가 같은 시행 분할이다. pretrained 모드는 지각 실험과 분할 설정이 다르면 멈춘다.

출력: <run.output_dir>/<심상입력>_<대역>_<범위>_<모델>_<지각모드>_<해시>/
        config.yaml
        subjXX/foldK/  manifest.json, split_{per,img}.json, standardizer_{per,img}.json,
                       contrastive/, probe/, finetune/ (history.csv, best.pt, complete.json), complete.json
해시는 설정과 학습 코드(SOURCE_FILES), pretrained 지각 실험(이름·설정·코드 버전)으로 만든다.

흐름
----
1단계 대조 학습
  - 지각 인코더: pretrained = train_classifier 체크포인트를 불러와 고정 (투영 없음, 임베딩을
    그대로 기준 공간으로 씀) / scratch = 무작위 초기값에서 심상 인코더와 함께 학습 (투영층 있음)
  - 심상 인코더 → 투영층 → 지각 임베딩 공간
  - 손실: 클래스 단위 교차 대조. 지각과 심상은 같은 시행이 아니므로 클래스로만 짝짓는다.
    심상 입력마다 같은 클래스의 지각 입력은 모두 양성, 다른 클래스는 음성 (온도 τ).
  - 배치: 심상 train pseudo-trial contrastive.batch_size개 + 지각 train pseudo-trial 전체 (모든 심상 입력이
    양성 짝을 갖도록). 두 과제 모두 train pseudo-trial은 epoch마다 새로 묶는다.
  - 체크포인트: 심상 검증 입력(고정된 여러 묶음)을 지각 클래스 중심(지각 train 임베딩의 클래스별
    평균)에 가장 가까운 클래스로 분류한 정확도, 같으면 검증 대조 손실이 낮은 쪽.
2단계 심상 분류 (대조 학습 가중치에서 시작, 분류층은 새로 초기화)
  - probe: 심상 인코더 고정, 분류층만 학습
  - finetune: 인코더와 분류층을 함께 학습
  - 체크포인트: 검증 정확도(같으면 손실).

누수 방지: 표준화는 과제별 train 원래 시행으로만 구한다 (pretrained 지각은 체크포인트의 값).
지각 test 시행과 심상 test 시행은 학습에 쓰지 않는다 (심상 test 평가는 core/evaluation.py).

예시 (github/ 폴더에서)
----
    python script/train_contrastive.py perception.experiment=outputs/classification/<지각 실험 폴더>   # github/ 기준 상대 경로 권장
    python script/train_contrastive.py perception.experiment=... "imagery.dataset.subjects=[subj01]" "training.folds=[0]"
    python script/train_contrastive.py perception.mode=scratch
    python script/train_contrastive.py dataset@imagery.dataset=tfr "imagery.dataset.bands=[alpha]" perception.experiment=...
    python script/train_contrastive.py --cfg job                          # 합쳐진 설정만 출력
"""

import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch import nn

# 어느 위치에서 실행하든 github/ 폴더를 기준으로 core/와 config/를 찾도록 한다.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hydra  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from core import Logger  # noqa: E402
from core.dataset import (PARTS, ClassificationDataset, ContrastiveDataset, TaskInput,  # noqa: E402
                          discover_preprocessed_subjects, fit_standardizer, fixed_groupings, load_task_input,
                          make_loader, make_splits, restrict_scope, stable_seed, standardize)
from core.evaluation import load_experiment_config, resolve_path  # noqa: E402
from core.loss import SupervisedContrastiveLoss  # noqa: E402
from core.models import (FrozenEncoderClassifier, ProjectionHead, build_model, class_prototypes,  # noqa: E402
                         embed_all, load_pretrained_perception, prototype_predict)
from core.train import is_better, run_epoch  # noqa: E402
from core.utils import config_hash, resolve_device, set_seed, source_hash, write_json  # noqa: E402

SOURCE_FILES = [ROOT / "script" / "train_contrastive.py"] + sorted((ROOT / "core" / "dataset").glob("*.py")) + sorted(
    (ROOT / "core" / "models").glob("*.py")) + [
    ROOT / "core" / f"{name}.py" for name in ("train", "utils", "region", "preprocessing", "loss")
]
SPLIT_KEYS = ("n_folds", "validation_fraction", "split_seed")  # 이 값들이 같아야 fold가 같다


def write_history(path: Path, header: List[str]):
    handle = open(path, "w", newline="", encoding="utf-8")
    writer = csv.writer(handle)
    writer.writerow(header)
    return handle, writer


def train_contrastive_stage(
    per: Dict[str, Any], img: Dict[str, Any], cfg: Dict[str, Any], stage_dir: Path,
    device: torch.device, logger,
) -> Dict[str, Any]:
    """1단계 대조 학습. 가장 좋은 심상 인코더(+투영층) 상태를 stage_dir/best.pt에 저장한다.

    per/img: {"x": 표준화된 입력, "y", "split", "sfreq", "pseudo_size", "pseudo_seed"} (+ per["encoder"] 고정 인코더)
    cfg: {"model_img", "model_per", "mode", "contrastive", "training"}
    """
    c_cfg, t_cfg = cfg["contrastive"], cfg["training"]
    n_classes = int(img["y"].max()) + 1
    generator = set_seed(stable_seed(t_cfg["seed"], cfg["subject"], cfg["fold"], "contrastive"), t_cfg["deterministic"])
    enc_img = build_model(cfg["model_img"], img["x"].shape[1], n_classes, img["sfreq"]).to(device)
    enc_img.constrain_weights()
    pretrained = cfg["mode"] == "pretrained"
    if pretrained:
        enc_per, head_per = per["encoder"], None
        space_dim = enc_per.embedding_dim
    else:
        enc_per = build_model(cfg["model_per"], per["x"].shape[1], n_classes, per["sfreq"]).to(device)
        enc_per.constrain_weights()
        space_dim = c_cfg["projection_dim"]
        head_per = ProjectionHead(enc_per.embedding_dim, space_dim).to(device)
    head_img = ProjectionHead(enc_img.embedding_dim, space_dim).to(device)
    trainable = list(enc_img.parameters()) + list(head_img.parameters())
    if not pretrained:
        trainable += list(enc_per.parameters()) + list(head_per.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=c_cfg["learning_rate"], weight_decay=t_cfg["weight_decay"])
    criterion = SupervisedContrastiveLoss(c_cfg["temperature"], c_cfg["symmetric"])

    # 검증: 심상 검증 입력과 지각 train 입력(클래스 중심용)을 각각 여러 가지로 묶어 고정
    val_x, val_y = fixed_groupings(img["x"], img["y"], img["split"]["validation"], img["pseudo_size"],
                                   t_cfg["validation_repeats"], stable_seed(img["pseudo_seed"], "validation"))
    proto_x, proto_y = fixed_groupings(per["x"], per["y"], per["split"]["train"], per["pseudo_size"],
                                       t_cfg["validation_repeats"], stable_seed(per["pseudo_seed"], "prototype"))
    val_yt, proto_yt = torch.from_numpy(val_y).to(device), torch.from_numpy(proto_y).to(device)

    def validate() -> Dict[str, float]:
        with torch.no_grad():
            z_per = embed_all(enc_per, head_per, proto_x, device)
            z_img = embed_all(enc_img, head_img, val_x, device)
            loss = criterion(z_img, val_yt, z_per, proto_yt)
            accuracy = (prototype_predict(z_img, class_prototypes(z_per, proto_yt, n_classes)) == val_yt).float().mean()
        return {"loss": loss.item(), "accuracy": accuracy.item()}

    best, best_epoch = {"accuracy": -1.0, "loss": float("inf")}, 0
    handle, writer = write_history(stage_dir / "history.csv",
                                   ["epoch", "train_loss", "validation_loss", "validation_accuracy"])
    started = time.perf_counter()
    train_set = ContrastiveDataset(per, img)
    for epoch in range(1, c_cfg["epochs"] + 1):
        train_set.regroup(stable_seed(per["pseudo_seed"], "contrastive-train", epoch),
                          stable_seed(img["pseudo_seed"], "contrastive-train", epoch))
        per_xt, per_yt = (t.to(device) for t in train_set.perception_set())
        if pretrained:
            with torch.no_grad():
                z_per_fixed = enc_per.embed(per_xt)  # 고정 인코더: epoch마다 한 번만 계산
        enc_img.train(), head_img.train()
        if not pretrained:
            enc_per.train(), head_per.train()
        total, count = 0.0, 0
        # 대조 학습 단계만 따로 정한 배치 크기를 쓴다 (probe·finetune은 training.batch_size)
        for xb, yb in make_loader(train_set, c_cfg["batch_size"], True, generator):
            xb, yb = xb.to(device), yb.to(device)
            z_per = z_per_fixed if pretrained else head_per(enc_per.embed(per_xt))
            loss = criterion(head_img(enc_img.embed(xb)), yb, z_per, per_yt)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite contrastive loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, t_cfg["grad_clip"])
            optimizer.step()
            enc_img.constrain_weights()
            if not pretrained:
                enc_per.constrain_weights()
            total, count = total + loss.item() * len(yb), count + len(yb)
        val = validate()
        writer.writerow([epoch, total / count, val["loss"], val["accuracy"]])
        handle.flush()
        if is_better(val, best, t_cfg["selection_metric"]):
            best, best_epoch = val, epoch
            state = {"encoder_img": enc_img.state_dict(), "head_img": head_img.state_dict()}
            if not pretrained:
                state |= {"encoder_per": enc_per.state_dict(), "head_per": head_per.state_dict()}
            torch.save({k: {n: t.detach().cpu() for n, t in v.items()} for k, v in state.items()} | {"best_epoch": epoch},
                       stage_dir / "best.pt.tmp")
            (stage_dir / "best.pt.tmp").replace(stage_dir / "best.pt")
        if epoch % 20 == 0 or epoch == best_epoch:
            logger.info("contrastive epoch %3d | train loss %.4f | val loss %.4f prototype acc %.3f%s", epoch,
                        total / count, val["loss"], val["accuracy"], " *" if epoch == best_epoch else "")
    handle.close()
    summary = {"best_epoch": best_epoch, "best_validation_accuracy": best["accuracy"],
               "best_validation_loss": best["loss"], "elapsed_seconds": time.perf_counter() - started}
    write_json(stage_dir / "complete.json", summary)
    return summary


def train_classification_stage(
    img: Dict[str, Any], cfg: Dict[str, Any], stage: str, contrastive_dir: Path, stage_dir: Path,
    device: torch.device, logger,
) -> Dict[str, Any]:
    """2단계 심상 분류 (stage = "probe" 또는 "finetune"). 대조 학습의 심상 인코더에서 시작한다."""
    s_cfg, t_cfg = cfg[stage], cfg["training"]
    n_classes = int(img["y"].max()) + 1
    generator = set_seed(stable_seed(t_cfg["seed"], cfg["subject"], cfg["fold"], stage), t_cfg["deterministic"])
    encoder = build_model(cfg["model_img"], img["x"].shape[1], n_classes, img["sfreq"]).to(device)
    encoder.load_state_dict(torch.load(contrastive_dir / "best.pt", map_location=device)["encoder_img"])
    encoder.classifier.reset_parameters()  # 분류층은 새로 시작 (대조 학습은 분류층을 쓰지 않았다)
    model = FrozenEncoderClassifier(encoder) if stage == "probe" else encoder
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=s_cfg["learning_rate"], weight_decay=t_cfg["weight_decay"])
    # 검증 묶음은 1단계와 같은 seed 규칙 (fixed_groupings와 같은 묶음)
    val_seed = stable_seed(img["pseudo_seed"], "validation")
    val_set = ClassificationDataset(img["x"], img["y"], img["split"]["validation"], img["pseudo_size"]).regroup(
        [stable_seed(val_seed, r) for r in range(t_cfg["validation_repeats"] if img["pseudo_size"] else 1)])
    val_loader = make_loader(val_set, t_cfg["batch_size"], False, generator)
    train_set = ClassificationDataset(img["x"], img["y"], img["split"]["train"], img["pseudo_size"])
    best, best_epoch = {"accuracy": -1.0, "loss": float("inf")}, 0
    handle, writer = write_history(stage_dir / "history.csv", ["epoch", "train_loss", "train_accuracy",
                                                               "validation_loss", "validation_accuracy"])
    started = time.perf_counter()
    for epoch in range(1, s_cfg["epochs"] + 1):
        train_set.regroup([stable_seed(img["pseudo_seed"], f"{stage}-train", epoch)])
        train = run_epoch(model, make_loader(train_set, t_cfg["batch_size"], True, generator),
                          device, optimizer, t_cfg["grad_clip"])
        val = run_epoch(model, val_loader, device)
        writer.writerow([epoch, train["loss"], train["accuracy"], val["loss"], val["accuracy"]])
        handle.flush()
        if is_better(val, best, t_cfg["selection_metric"]):
            best, best_epoch = val, epoch
            torch.save({"model_state": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                        "best_epoch": epoch}, stage_dir / "best.pt.tmp")
            (stage_dir / "best.pt.tmp").replace(stage_dir / "best.pt")
        if epoch % 20 == 0 or epoch == best_epoch:
            logger.info("%s epoch %3d | train loss %.4f acc %.3f | val loss %.4f acc %.3f%s", stage, epoch,
                        train["loss"], train["accuracy"], val["loss"], val["accuracy"],
                        " *" if epoch == best_epoch else "")
    handle.close()
    summary = {"best_epoch": best_epoch, "best_validation_accuracy": best["accuracy"],
               "best_validation_loss": best["loss"], "elapsed_seconds": time.perf_counter() - started}
    write_json(stage_dir / "complete.json", summary)
    return summary


def contrastive_fold(
    per: Dict[str, Any], img: Dict[str, Any], cfg: Dict[str, Any], manifest: Dict[str, Any],
    run_dir: Path, device: torch.device, logger, overwrite: bool = False,
) -> None:
    """참가자·fold 하나: 1단계 대조 학습 → 켜진 2단계(probe, finetune). 끝난 fold는 건너뛴다.

    저장: manifest.json, split_{per,img}.json, standardizer_{per,img}.json,
          contrastive/, probe/, finetune/ (각각 history.csv, best.pt, complete.json), complete.json
    """
    if (run_dir / "complete.json").exists() and not overwrite:
        logger.info("Skip finished run: %s", run_dir)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "complete.json").unlink(missing_ok=True)
    write_json(run_dir / "manifest.json", manifest)
    for name, task in (("per", per), ("img", img)):
        write_json(run_dir / f"split_{name}.json", {part: task["split"][part].tolist() for part in PARTS})
        write_json(run_dir / f"standardizer_{name}.json", task["standardizer"])
    logger.info("Contrastive %s | mode %s | original trials per %s / img %s", run_dir, cfg["mode"],
                "/".join(str(len(per["split"][p])) for p in PARTS), "/".join(str(len(img["split"][p])) for p in PARTS))
    summaries = {}
    (run_dir / "contrastive").mkdir(exist_ok=True)
    summaries["contrastive"] = train_contrastive_stage(per, img, cfg, run_dir / "contrastive", device, logger)
    for stage in ("probe", "finetune"):
        if cfg[stage]["enabled"]:
            (run_dir / stage).mkdir(exist_ok=True)
            summaries[stage] = train_classification_stage(img, cfg, stage, run_dir / "contrastive",
                                                          run_dir / stage, device, logger)
    write_json(run_dir / "complete.json", summaries | {"torch_version": torch.__version__, "device": str(device)})
    if device.type == "cuda":
        torch.cuda.empty_cache()


def input_record(data: TaskInput) -> Dict[str, Any]:
    return {"shape": list(data.x.shape), "times": data.times.tolist(), "sfreq": data.sfreq,
            "channel_names": data.channel_names, "trials_per_class": data.trials_per_class,
            "preprocessing": data.preprocessing}


def resolve_perception(cfg: DictConfig) -> Dict[str, Any]:
    """지각 쪽 설정. pretrained는 지각 실험 폴더의 config.yaml을 그대로 따른다."""
    mode = cfg.perception.mode
    if mode == "pretrained":
        if not cfg.perception.experiment:
            raise ValueError("perception.mode=pretrained needs perception.experiment (a train_classifier folder)")
        exp_dir = resolve_path(cfg.perception.experiment)
        exp_cfg = load_experiment_config(exp_dir)
        mismatch = [k for k in SPLIT_KEYS if exp_cfg["training"][k] != cfg.training[k]]
        if mismatch:
            raise ValueError(f"Split settings differ from the perception experiment ({exp_dir.name}): {mismatch}. "
                             "Folds would not match.")
        # 경로는 입력한 그대로 기록한다 (github/ 기준 상대 경로면 다른 사람 환경에서도 그대로 쓸 수 있다)
        return {"mode": mode, "experiment": exp_dir.name, "experiment_dir": str(cfg.perception.experiment),
                "dataset": exp_cfg["dataset"], "model": exp_cfg["model"],
                "experiment_code_version": exp_cfg["code_version"]}
    if mode == "scratch":
        dataset = OmegaConf.to_container(cfg.perception.dataset, resolve=True)
        if len(dataset["bands"]) != 1 or len(dataset["scopes"]) != 1:
            raise ValueError("perception.dataset needs exactly one band and one scope in scratch mode")
        dataset = dict(dataset, band=dataset.pop("bands")[0], scope=dataset.pop("scopes")[0])
        for key in ("subjects", "tasks"):
            dataset.pop(key, None)
        return {"mode": mode, "dataset": dataset, "model": OmegaConf.to_container(cfg.perception.model, resolve=True)}
    raise ValueError(f"perception.mode must be pretrained or scratch, got {mode!r}")


def experiment_configs(cfg: DictConfig) -> List[Dict[str, Any]]:
    """심상 (대역, 범위) 조합마다 실험을 정하는 설정 사전 (참가자·fold 목록, run.* 제외)."""
    container = OmegaConf.to_container(cfg, resolve=True)
    imagery = dict(container["imagery"]["dataset"])
    bands, scopes = imagery.pop("bands"), imagery.pop("scopes")
    for key in ("subjects", "tasks"):
        imagery.pop(key, None)
    training = dict(container["training"])
    training.pop("folds")
    perception = resolve_perception(cfg)
    base = {"perception": {k: v for k, v in perception.items() if k != "experiment_dir"},
            "model_img": container["imagery"]["model"], "training": training,
            "contrastive": container["contrastive"], "probe": container["probe"], "finetune": container["finetune"],
            "code_version": source_hash(SOURCE_FILES)}
    return [dict(base, imagery=dict(imagery, band=b, scope=s), perception_dir=perception.get("experiment_dir"))
            for b in bands for s in scopes]


def experiment_dir(cfg: DictConfig, identity: Dict[str, Any]) -> Path:
    data = identity["imagery"]
    hashed = {k: v for k, v in identity.items() if k != "perception_dir"}
    name = f"{data['name']}_{data['band']}_{data['scope']}_{identity['model_img']['name']}_{identity['perception']['mode']}"
    return resolve_path(cfg.run.output_dir) / f"{name}_{config_hash(hashed)}"


def load_task(subject_dir: Path, task: str, data_cfg: Dict[str, Any]) -> TaskInput:
    return restrict_scope(load_task_input(subject_dir, task, data_cfg["name"], data_cfg["band"],
                                          data_cfg[f"{task}_window"], data_cfg.get("filter")), data_cfg["scope"])


def run(cfg: DictConfig, logger: Logger) -> List[Path]:
    identities = experiment_configs(cfg)
    exp_dirs = [experiment_dir(cfg, identity) for identity in identities]
    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))
    logger.info("Code version %s | perception %s | experiments:\n  %s", identities[0]["code_version"],
                identities[0]["perception"], "\n  ".join(str(p) for p in exp_dirs))
    t_cfg = identities[0]["training"]
    folds = list(cfg.training.folds) if cfg.training.folds is not None else list(range(t_cfg["n_folds"]))
    device = resolve_device(cfg.run.device)
    per_cfg = identities[0]["perception"]["dataset"]
    per_dirs = {p.name: p for p in discover_preprocessed_subjects(resolve_path(per_cfg["data_dir"]))}

    for identity, exp_dir in zip(identities, exp_dirs):
        img_cfg = identity["imagery"]
        subject_dirs = discover_preprocessed_subjects(resolve_path(img_cfg["data_dir"]), cfg.imagery.dataset.subjects)
        for subject_dir in subject_dirs:
            subject = subject_dir.name
            per_data, img_data = load_task(per_dirs[subject], "per", per_cfg), load_task(subject_dir, "img", img_cfg)
            logger.info("%s: perception %s at %.0f Hz, imagery %s at %.0f Hz (%.3f~%.3f s)", subject,
                        per_data.x.shape, per_data.sfreq, img_data.x.shape, img_data.sfreq,
                        img_data.times[0], img_data.times[-1])
            # train_classifier와 같은 분할 규칙
            splits = {task: make_splits(data.y, t_cfg["n_folds"], t_cfg["validation_fraction"],
                                        stable_seed(t_cfg["split_seed"], subject, task))
                      for task, data in (("per", per_data), ("img", img_data))}
            if not (exp_dir / "config.yaml").exists():
                exp_dir.mkdir(parents=True, exist_ok=True)
                OmegaConf.save(OmegaConf.create({k: v for k, v in identity.items() if k != "perception_dir"}),
                               exp_dir / "config.yaml")
            for fold in folds:
                tasks = {}
                for task, data, data_cfg in (("per", per_data, per_cfg), ("img", img_data, img_cfg)):
                    split = splits[task][fold]
                    tasks[task] = {"y": data.y, "split": split, "sfreq": data.sfreq,
                                   "pseudo_size": data_cfg["pseudo_trial_size"],
                                   "pseudo_seed": stable_seed(t_cfg["split_seed"], subject, task, fold, "pseudo")}
                    if task == "per" and identity["perception"]["mode"] == "pretrained":
                        run_dir = resolve_path(identity["perception_dir"]) / subject / "per" / f"fold{fold}"
                        if not (run_dir / "complete.json").exists():
                            raise FileNotFoundError(f"No finished perception checkpoint: {run_dir}")
                        encoder, state = load_pretrained_perception(run_dir, data.x, int(data.y.max()) + 1,
                                                                    data.sfreq, input_record(data), device)
                        tasks[task]["encoder"] = encoder
                    else:
                        state = (fit_standardizer(data.x, split["train"]) if t_cfg["standardize"]
                                 else {"mean": [0.0] * data.x.shape[1], "std": [1.0] * data.x.shape[1]})
                    tasks[task]["standardizer"], tasks[task]["x"] = state, standardize(data.x, state)
                stage_cfg = {"mode": identity["perception"]["mode"], "model_img": identity["model_img"],
                             "model_per": identity["perception"]["model"], "subject": subject, "fold": fold,
                             **{k: identity[k] for k in ("contrastive", "probe", "finetune", "training")}}
                manifest = {**{k: v for k, v in identity.items() if k != "perception_dir"},
                            "experiment": exp_dir.name, "subject": subject, "fold": fold,
                            "perception_dir": identity["perception_dir"],  # pretrained 체크포인트 위치 (평가용)
                            "input": {"per": input_record(per_data), "img": input_record(img_data)}}
                contrastive_fold(tasks["per"], tasks["img"], stage_cfg, manifest, exp_dir / subject / f"fold{fold}",
                                 device, logger, overwrite=cfg.run.overwrite)
    logger.info("Finished:\n  %s", "\n  ".join(str(p) for p in exp_dirs))
    return exp_dirs


@hydra.main(version_base="1.3", config_path="../config", config_name="contrastive")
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
