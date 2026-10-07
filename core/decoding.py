"""교차 과제 시간 일반화 디코딩 (Xie et al., 2020, Figure 2·S1)과 한 과제 안 쌍별 분류 (Figure S1H–N).

지각 데이터로 학습해 심상 데이터를 분류하고, 반대로도 한 뒤 두 결과를 평균한다.
학습 시점 x 시험 시점의 모든 조합을 평가하므로 결과는 지각 시간 x 심상 시간 행렬이다.

절차 (참가자 한 명, 반복 한 번):
1. 조건(물체)마다 시행을 무작위로 4묶음으로 나눠 평균한다 (pseudo-trial).
2. 12개 물체의 모든 쌍(66쌍)마다 선형 SVM으로 두 물체를 구분한다.
3. 66쌍의 정답률 평균을 그 시점 조합의 정확도로 삼는다 (우연 수준 50%).
이 과정을 무작위 묶음을 바꿔 100번 반복해 평균한다.

속도: 학습 시점마다 12클래스 ``SVC(decision_function_shape="ovo")``를 한 번 학습한다.
LibSVM이 안에서 66개 쌍별 분류기를 그대로 만들기 때문에, 쌍마다 따로 학습한 것과
같은 분류기를 훨씬 적은 호출로 얻는다.
"""

import itertools
import os
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.svm import SVC


def make_pseudotrials(data: np.ndarray, n_pseudo: int, rng: np.random.Generator) -> np.ndarray:
    """조건마다 시행을 무작위로 ``n_pseudo``묶음으로 나눠 평균한다.

    data: 조건 x 시행 x 특징(채널) x 시간
    반환: 조건 x n_pseudo x 특징 x 시간 (float32)
    """
    if data.ndim != 4:
        raise ValueError(f"Expected condition x trial x feature x time, got {data.shape}")
    if data.shape[1] < n_pseudo:
        raise ValueError(f"Only {data.shape[1]} trials available for {n_pseudo} pseudo-trials")
    output = np.empty((data.shape[0], n_pseudo, data.shape[2], data.shape[3]), np.float32)
    for condition in range(data.shape[0]):
        groups = np.array_split(rng.permutation(data.shape[1]), n_pseudo)
        for group_index, indices in enumerate(groups):
            output[condition, group_index] = data[condition, indices].mean(axis=0)
    return output


def _ovo_scoring_masks(n_conditions: int, n_pseudo: int) -> Tuple[np.ndarray, np.ndarray]:
    """쌍별 채점용 표시를 만든다 (행: 표본, 열: 물체 쌍).

    target_first: 표본이 그 쌍의 첫 번째 물체인가
    valid: 표본이 그 쌍에 속하는가 (속하지 않는 표본은 채점하지 않음)
    """
    labels = np.repeat(np.arange(n_conditions), n_pseudo)
    pairs = list(itertools.combinations(range(n_conditions), 2))
    target_first = np.zeros((len(labels), len(pairs)), dtype=bool)
    valid = np.zeros_like(target_first)
    for pair_index, (first, second) in enumerate(pairs):
        target_first[:, pair_index] = labels == first
        valid[:, pair_index] = (labels == first) | (labels == second)
    return target_first, valid


def ovo_time_generalization(train: np.ndarray, test: np.ndarray, svm_c: float = 1.0) -> np.ndarray:
    """모든 쌍별 선형 SVM을 학습하고, 학습 시점 x 시험 시점 조합마다 채점한다.

    train, test: 조건 x pseudo-trial x 특징 x 시간 (시간 길이는 서로 달라도 됨)
    반환: 학습 시점 x 시험 시점의 쌍별 정확도 평균
    """
    if train.shape[:3] != test.shape[:3]:
        raise ValueError(f"Train/test condition, pseudo-trial and feature axes differ: {train.shape}, {test.shape}")
    n_conditions, n_pseudo, n_features, n_train_times = train.shape
    n_test_times = test.shape[-1]
    n_samples = n_conditions * n_pseudo
    labels = np.repeat(np.arange(n_conditions), n_pseudo)
    target_first, valid = _ovo_scoring_masks(n_conditions, n_pseudo)

    train_2d = train.reshape(n_samples, n_features, n_train_times)
    test_2d = test.reshape(n_samples, n_features, n_test_times)
    # 모든 시험 시점을 한 번의 decision_function 호출로 평가하도록 (표본 x 시점) 행으로 편다
    test_flat = test_2d.transpose(0, 2, 1).reshape(n_samples * n_test_times, n_features)
    scores = np.empty((n_train_times, n_test_times), dtype=np.float32)
    denominator = valid.sum()

    for train_time in range(n_train_times):
        x_train = train_2d[:, :, train_time]
        classifier = SVC(
            C=svm_c,
            kernel="linear",
            decision_function_shape="ovo",
            cache_size=512,
        ).fit(x_train, labels)

        # OVO 출력의 열은 물체 쌍의 사전순이고, 양수는 첫 번째 물체 쪽이다.
        # API가 바뀌어도 틀리지 않도록 학습 데이터로 부호 방향을 직접 확인한다.
        train_margin = classifier.decision_function(x_train)
        first_mean = np.divide(
            (train_margin * target_first).sum(axis=0),
            target_first.sum(axis=0),
        )
        second_mask = valid & ~target_first
        second_mean = np.divide(
            (train_margin * second_mask).sum(axis=0),
            second_mask.sum(axis=0),
        )
        orientation = np.where(first_mean >= second_mean, 1.0, -1.0)

        margin = classifier.decision_function(test_flat)
        margin = margin.reshape(n_samples, n_test_times, -1) * orientation[None, None, :]
        # 그 쌍에 속한 표본만, 부호가 정답 쪽이면 맞춘 것으로 센다
        correct = ((margin > 0) == target_first[:, None, :]) & valid[:, None, :]
        scores[train_time] = correct.sum(axis=(0, 2)) / denominator
    return scores


def _oriented_ovo_margin(classifier: SVC, x_train: np.ndarray, train_first: np.ndarray, train_valid: np.ndarray,
                         x_test: np.ndarray) -> np.ndarray:
    """학습 데이터로 OVO 출력의 부호 방향을 확인한 뒤, 양수가 쌍의 첫 번째 물체가 되도록 맞춘 시험 margin."""
    train_margin = classifier.decision_function(x_train)
    second = train_valid & ~train_first
    first_mean = (train_margin * train_first).sum(axis=0) / train_first.sum(axis=0)
    second_mean = (train_margin * second).sum(axis=0) / second.sum(axis=0)
    return classifier.decision_function(x_test) * np.where(first_mean >= second_mean, 1.0, -1.0)[None, :]


def within_task_time_course(pseudo: np.ndarray, svm_c: float = 1.0) -> np.ndarray:
    """한 과제 안 쌍별 분류 (Xie et al., 2020, Figure S1H–N): 묶음 하나를 빼고 학습, 뺀 묶음으로 시험.

    pseudo: 조건 x pseudo-trial x 특징 x 시간. 학습·시험 시점은 같다 (yoked).
    반환: 시간별 쌍별 정확도 평균 (묶음 n_pseudo개를 한 번씩 시험으로 쓴 평균)
    """
    n_conditions, n_pseudo, n_features, n_times = pseudo.shape
    if n_pseudo < 2:
        raise ValueError("Leave-one-pseudo-trial-out needs at least 2 pseudo-trials")
    train_labels = np.repeat(np.arange(n_conditions), n_pseudo - 1)
    train_first, train_valid = _ovo_scoring_masks(n_conditions, n_pseudo - 1)
    test_first, test_valid = _ovo_scoring_masks(n_conditions, 1)
    scores = np.zeros(n_times, dtype=np.float64)
    for held_out in range(n_pseudo):
        keep = [index for index in range(n_pseudo) if index != held_out]
        train = pseudo[:, keep].reshape(n_conditions * (n_pseudo - 1), n_features, n_times)
        test = pseudo[:, held_out]
        for time in range(n_times):
            classifier = SVC(C=svm_c, kernel="linear", decision_function_shape="ovo").fit(train[:, :, time], train_labels)
            margin = _oriented_ovo_margin(classifier, train[:, :, time], train_first, train_valid, test[:, :, time])
            correct = ((margin > 0) == test_first) & test_valid
            scores[time] += correct.sum() / test_valid.sum()
    return (scores / n_pseudo).astype(np.float32)


def one_within_task_repeat(data: np.ndarray, seed: int, n_pseudo: int = 4, svm_c: float = 1.0) -> np.ndarray:
    """반복 한 번: pseudo-trial을 새로 만들고 한 과제 안 쌍별 분류 시간 곡선을 구한다."""
    return within_task_time_course(make_pseudotrials(data, n_pseudo, np.random.default_rng(seed)), svm_c)


def one_cross_task_repeat(
    perception: np.ndarray,
    imagery: np.ndarray,
    seed: int,
    n_pseudo: int = 4,
    svm_c: float = 1.0,
) -> np.ndarray:
    """반복 한 번: pseudo-trial을 새로 만들고 양방향 교차 디코딩 결과를 평균한다.

    perception, imagery: 조건 x 시행 x 채널 x 시간
    반환: 지각 시간 x 심상 시간 정확도
    """
    rng = np.random.default_rng(seed)
    per_pseudo = make_pseudotrials(perception, n_pseudo, rng)
    img_pseudo = make_pseudotrials(imagery, n_pseudo, rng)
    per_to_img = ovo_time_generalization(per_pseudo, img_pseudo, svm_c)       # 지각 학습 → 심상 시험
    img_to_per = ovo_time_generalization(img_pseudo, per_pseudo, svm_c).T     # 심상 학습 → 지각 시험
    return (0.5 * (per_to_img + img_to_per)).astype(np.float32)


def _atomic_savez(path: Path, **arrays: Any) -> None:
    """임시 파일에 먼저 쓰고 이름을 바꿔, 중간에 멈춰도 망가진 파일이 남지 않게 한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


def decode_subject(
    perception: np.ndarray,
    imagery: np.ndarray,
    checkpoint: Path,
    n_repeats: int = 100,
    n_pseudo: int = 4,
    svm_c: float = 1.0,
    base_seed: int = 42,
    repeat_batch: int = 10,
    n_jobs: int = -1,
    overwrite: bool = False,
) -> np.ndarray:
    """참가자 한 명의 교차 과제 디코딩. 반복 평균(지각 시간 x 심상 시간)을 돌려준다.

    반복 r의 seed는 ``base_seed + r``이다. ``repeat_batch``번마다 누적 합을
    ``checkpoint``(.npz)에 저장하므로, 중간에 멈춰도 다시 실행하면 이어서 계산한다.
    저장된 설정(n_pseudo, svm_c, base_seed)이 다르면 섞이지 않도록 멈춘다.
    """
    expected_shape = (perception.shape[-1], imagery.shape[-1])
    completed = 0
    score_sum = np.zeros(expected_shape, dtype=np.float64)

    if checkpoint.exists() and not overwrite:
        saved = np.load(checkpoint)
        saved_config = (
            int(saved["n_pseudo"]), float(saved["svm_c"]), int(saved["base_seed"])
        )
        requested_config = (n_pseudo, svm_c, base_seed)
        if saved_config != requested_config or tuple(saved["score_sum"].shape) != expected_shape:
            raise ValueError(f"Checkpoint configuration mismatch: {checkpoint}")
        completed = int(saved["completed"])
        score_sum = saved["score_sum"].astype(np.float64)
        if completed >= n_repeats:
            return (score_sum / completed).astype(np.float32)

    while completed < n_repeats:
        stop = min(completed + repeat_batch, n_repeats)
        seeds = [base_seed + repeat for repeat in range(completed, stop)]
        # 반복들을 병렬로 계산한다. 작업자마다 BLAS 스레드를 1개로 묶어 CPU 과점유를 막고,
        # 10 MB가 넘는 입력은 복사 대신 메모리 매핑으로 넘겨 메모리를 아낀다.
        with parallel_config(backend="loky", inner_max_num_threads=1):
            batch_results = Parallel(n_jobs=n_jobs, max_nbytes="10M", mmap_mode="r")(
                delayed(one_cross_task_repeat)(
                    perception, imagery, seed, n_pseudo=n_pseudo, svm_c=svm_c
                )
                for seed in seeds
            )
        score_sum += np.sum(batch_results, axis=0, dtype=np.float64)
        completed = stop
        _atomic_savez(
            checkpoint,
            score_sum=score_sum,
            completed=np.asarray(completed),
            n_pseudo=np.asarray(n_pseudo),
            svm_c=np.asarray(svm_c),
            base_seed=np.asarray(base_seed),
        )
    return (score_sum / completed).astype(np.float32)
