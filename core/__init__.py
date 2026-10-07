"""Xie, Kaiser & Cichy (2020) 재현에 쓰는 공용 모듈.

- ``logger``: 콘솔·파일 로그 (``Logger``)
- ``preprocessing``: TFR·전압 전처리와 결과 읽기 (``load_preprocessed``)
- ``dataset``: 입력 데이터 (참가자 찾기, TFR·전압 입력 읽기, 분할, 4시행 평균·표준화,
  torch Dataset ``ClassificationDataset``·``ContrastiveDataset``)
- ``region``: 채널 범위 정의 (whole, 전방/후방, 뇌엽 5개; ``scope_channel_indices``)
- ``decoding``: pseudo-trial과 교차 과제 시간 일반화 디코딩 (``decode_subject``)
- ``stats``: 부호 뒤집기 순열 + 2차원 클러스터 검정 (``signflip_cluster_test``)
- ``models``: EEGNet·EEG-Conformer, 투영층 등 부품, 모델 생성·불러오기·예측 (``build_model``)
- ``train``: 한 epoch 돌리기, 체크포인트 비교 (``run_epoch``, ``is_better``)
- ``utils``: seed·장치, 해시, JSON 저장
- ``evaluation``: test 평가와 참가자·그룹 요약 (``evaluate_experiment``)
- ``loss``: 학습 손실 (``SupervisedContrastiveLoss``)
"""

from .logger import Logger
