"""Fast, paper-faithful cross-task MVPA for Xie et al. (2020).

The main acceleration is exact: one multiclass linear SVC is fitted per
training time. LibSVM constructs all 66 one-vs-one classifiers internally,
instead of invoking Python ``SVC.fit`` 66 separate times.
"""

import itertools
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy import ndimage
from sklearn.svm import SVC


def make_pseudotrials(data: np.ndarray, n_pseudo: int, rng: np.random.Generator) -> np.ndarray:
    """Average randomly partitioned trials within each condition.

    Parameters
    ----------
    data
        condition x trial x feature x time.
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
    labels = np.repeat(np.arange(n_conditions), n_pseudo)
    pairs = list(itertools.combinations(range(n_conditions), 2))
    target_first = np.zeros((len(labels), len(pairs)), dtype=bool)
    valid = np.zeros_like(target_first)
    for pair_index, (first, second) in enumerate(pairs):
        target_first[:, pair_index] = labels == first
        valid[:, pair_index] = (labels == first) | (labels == second)
    return target_first, valid


def ovo_time_generalization(train: np.ndarray, test: np.ndarray, svm_c: float = 1.0) -> np.ndarray:
    """Fit all pairwise linear SVMs and score every train/test time combination.

    ``train`` and ``test`` are condition x pseudo-trial x feature x time.
    The result is train-time x test-time mean pairwise accuracy.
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

        # For multiclass SVC's OVO output, each column follows the lexicographic
        # class-pair order. Positive margins favor the first class. Determine
        # orientation from training data as a guard against API changes.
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
        correct = ((margin > 0) == target_first[:, None, :]) & valid[:, None, :]
        scores[train_time] = correct.sum(axis=(0, 2)) / denominator
    return scores


def one_cross_task_repeat(
    perception: np.ndarray,
    imagery: np.ndarray,
    seed: int,
    n_pseudo: int = 4,
    svm_c: float = 1.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    per_pseudo = make_pseudotrials(perception, n_pseudo, rng)
    img_pseudo = make_pseudotrials(imagery, n_pseudo, rng)
    per_to_img = ovo_time_generalization(per_pseudo, img_pseudo, svm_c)
    img_to_per = ovo_time_generalization(img_pseudo, per_pseudo, svm_c).T
    return (0.5 * (per_to_img + img_to_per)).astype(np.float32)


def _atomic_savez(path: Path, **arrays: Any) -> None:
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
    base_seed: int = 2020,
    repeat_batch: int = 10,
    n_jobs: int = -1,
    overwrite: bool = False,
) -> np.ndarray:
    """Decode one subject with resumable repeat-level checkpoints."""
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


def _t_from_signed_sums(signed_sums: np.ndarray, sum_squares: np.ndarray, n: int) -> np.ndarray:
    denominator_sq = (n * sum_squares[None, :] - signed_sums**2) / (n - 1)
    denominator = np.sqrt(np.maximum(denominator_sq, np.finfo(np.float32).tiny))
    return signed_sums / denominator


def _max_cluster_sizes_chunk(
    null_t: np.ndarray,
    critical: np.ndarray,
    map_shape: Tuple[int, int],
    start: int,
    stop: int,
) -> np.ndarray:
    structure = ndimage.generate_binary_structure(2, 1)
    maxima = np.zeros(stop - start, dtype=np.int32)
    critical_map = critical.reshape(map_shape)
    for output_index, permutation_index in enumerate(range(start, stop)):
        labels, n_labels = ndimage.label(
            null_t[permutation_index].reshape(map_shape) > critical_map,
            structure=structure,
        )
        if n_labels:
            maxima[output_index] = np.bincount(labels.ravel())[1:].max(initial=0)
    return maxima


def empirical_signflip_cluster_test(
    accuracies: np.ndarray,
    n_permutations: int = 10_000,
    point_alpha: float = 0.05,
    cluster_alpha: float = 0.05 / 3,
    seed: int = 2020,
    n_jobs: int = -1,
    chunk_size: int = 250,
) -> Dict[str, Any]:
    """Paper-style one-sided sign permutation plus 2-D cluster-size inference."""
    if accuracies.ndim != 3:
        raise ValueError("accuracies must be subject x perception-time x imagery-time")
    centered = np.asarray(accuracies - 0.5, dtype=np.float32)
    n_subjects, n_per, n_img = centered.shape
    flat = centered.reshape(n_subjects, -1)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], np.float32), (n_permutations, n_subjects))
    signed_sums = signs @ flat
    sum_squares = np.square(flat, dtype=np.float32).sum(axis=0)
    null_t = _t_from_signed_sums(signed_sums, sum_squares, n_subjects).astype(np.float32)
    observed_sum = flat.sum(axis=0, keepdims=True)
    observed_t = _t_from_signed_sums(observed_sum, sum_squares, n_subjects)[0]

    # Pointwise empirical threshold corresponds to the paper's p<.05
    # cluster-definition threshold based on the sign-permutation distribution.
    critical = np.quantile(null_t, 1.0 - point_alpha, axis=0).astype(np.float32)
    ranges = [
        (start, min(start + chunk_size, n_permutations))
        for start in range(0, n_permutations, chunk_size)
    ]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        chunks = Parallel(n_jobs=n_jobs, max_nbytes="10M", mmap_mode="r")(
            delayed(_max_cluster_sizes_chunk)(
                null_t, critical, (n_per, n_img), start, stop
            )
            for start, stop in ranges
        )
    null_max_sizes = np.concatenate(chunks)

    structure = ndimage.generate_binary_structure(2, 1)
    observed_mask = observed_t.reshape(n_per, n_img) > critical.reshape(n_per, n_img)
    labels, n_labels = ndimage.label(observed_mask, structure=structure)
    significant_mask = np.zeros((n_per, n_img), dtype=bool)
    cluster_table: List[Dict[str, Union[float, int]]] = []
    for label_index in range(1, n_labels + 1):
        cluster = labels == label_index
        size = int(cluster.sum())
        p_value = float((1 + np.count_nonzero(null_max_sizes >= size)) / (n_permutations + 1))
        cluster_table.append({"label": label_index, "size": size, "p_value": p_value})
        if p_value < cluster_alpha:
            significant_mask |= cluster

    return {
        "t_obs": observed_t.reshape(n_per, n_img),
        "pointwise_critical_t": critical.reshape(n_per, n_img),
        "significant_mask": significant_mask,
        "clusters": cluster_table,
        "null_max_sizes": null_max_sizes,
        "point_alpha": point_alpha,
        "cluster_alpha": cluster_alpha,
    }
