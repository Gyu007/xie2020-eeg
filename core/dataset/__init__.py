"""분석·학습 입력 데이터.

- ``subjects``: 전처리 결과 폴더에서 참가자 찾기, 참가자 간 metadata 확인
- ``inputs``: TFR·전압 전처리 결과를 시행 x 채널 x 시간 입력으로 읽기 (전압 대역통과, 시간 구간, 채널 범위),
  교차 과제 분석용 TFR 대역 평균
- ``splits``: train / validation / test 분할, 이름으로 seed 만들기
- ``transforms``: 4시행 평균(pseudo-trial), 채널별 표준화
- ``datasets``: torch Dataset (ClassificationDataset, ContrastiveDataset)과 DataLoader

채널 범위 정의는 ``core/region.py``에 있다.
"""

from .datasets import ClassificationDataset, ContrastiveDataset, make_loader
from .inputs import (BANDS, METHODS, TASKS, TaskInput, band_range, bandpass, load_band_task, load_task_input,
                     restrict_scope, select_times)
from .splits import PARTS, make_splits, stable_seed
from .subjects import check_consistent_metadata, discover_preprocessed_subjects
from .transforms import fit_standardizer, fixed_groupings, make_pseudo_trials, standardize
