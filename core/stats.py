"""그룹 통계: 부호 뒤집기 순열 검정 + 2차원 클러스터 크기 추론 (Xie et al., 2020).

참가자별 정확도 행렬(지각 시간 x 심상 시간)이 우연 수준 50%보다 높은 영역을 찾는다.

1. 각 참가자의 (정확도 - 0.5) 부호를 무작위로 뒤집어 10,000번 t값을 다시 계산한다
   (귀무가설: 우연 수준과 차이 없음 → 부호가 +든 -든 같은 분포).
2. 시점마다 순열 분포의 상위 5%를 문턱으로 삼아, 문턱을 넘는 점을 표시한다 (한쪽 검정).
3. 상하좌우로 이어진 표시 점들을 클러스터로 묶고, 순열마다 가장 큰 클러스터 크기를 모은다.
4. 관측 클러스터 크기가 그 최대 크기 분포에서 얼마나 드문지로 p값을 구한다.
   이 방식이 행렬 전체의 다중비교를 보정한다. 논문은 대역 3개를 함께 보므로 0.05/3을 기준으로 쓴다.
"""

from typing import Any, Dict, List, Tuple, Union

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy import ndimage


def _t_from_signed_sums(signed_sums: np.ndarray, sum_squares: np.ndarray, n: int) -> np.ndarray:
    """부호를 뒤집은 합과 제곱합으로 일표본 t값을 한꺼번에 계산한다.

    부호를 뒤집어도 제곱합은 그대로이므로, 순열마다 합만 새로 구하면 된다.
    """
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
    """순열 ``start``~``stop-1``마다 문턱을 넘는 가장 큰 클러스터의 크기(점 수)를 구한다."""
    structure = ndimage.generate_binary_structure(2, 1)  # 상하좌우 이웃만 연결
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


def signflip_cluster_test(
    accuracies: np.ndarray,
    n_permutations: int = 10_000,
    point_alpha: float = 0.05,
    cluster_alpha: float = 0.05 / 3,
    seed: int = 42,
    n_jobs: int = -1,
    chunk_size: int = 250,
) -> Dict[str, Any]:
    """참가자 x 지각 시간 x 심상 시간 정확도에 논문 방식의 클러스터 검정을 한다.

    point_alpha: 점 단위 문턱 (한쪽 p < .05)
    cluster_alpha: 클러스터 유의 기준 (기본 .05/3, 대역 3개 Bonferroni)
    반환 사전:
        t_obs                 관측 t값 행렬
        pointwise_critical_t  점마다의 문턱 t값
        significant_mask      유의한 클러스터에 속한 점 (True)
        clusters              관측 클러스터 목록 [{label, size, p_value}]
        null_max_sizes        순열마다의 최대 클러스터 크기
    """
    if accuracies.ndim != 3:
        raise ValueError("accuracies must be subject x perception-time x imagery-time")
    centered = np.asarray(accuracies - 0.5, dtype=np.float32)  # 우연 수준 50%를 뺀다
    n_subjects, n_per, n_img = centered.shape
    flat = centered.reshape(n_subjects, -1)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], np.float32), (n_permutations, n_subjects))
    signed_sums = signs @ flat  # 순열 x 점
    sum_squares = np.square(flat, dtype=np.float32).sum(axis=0)
    null_t = _t_from_signed_sums(signed_sums, sum_squares, n_subjects).astype(np.float32)
    observed_sum = flat.sum(axis=0, keepdims=True)
    observed_t = _t_from_signed_sums(observed_sum, sum_squares, n_subjects)[0]

    # 점 단위 문턱: 부호 순열 분포의 상위 point_alpha 지점 (논문의 p < .05 클러스터 정의 문턱)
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
        # 관측 크기 이상인 순열 최대 크기의 비율 (+1은 관측값 자신을 포함하는 보정)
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
