"""EEGNet, EEG-Conformer 분류 모델과 관련 부품 (입력: 배치 x 채널 x 시간).

- ``eegnet``: EEGNet / ``eegconformer``: EEG-Conformer
- ``layers``: 시간 구간 평균, 입력 모양 검사, 투영층(ProjectionHead), 인코더 고정 분류기(FrozenEncoderClassifier)
- ``utils``: build_model, 체크포인트에서 지각 인코더 불러오기, 임베딩·예측 계산, 클래스 중심 예측

원 논문 모델(원시 EEG, 128/250 Hz)을 그대로 옮긴 것이 아니라, TFR(50 Hz 대역 진폭)과
전압(100 Hz)을 모두 받도록 줄인 변형이다.

- 시간 합성곱 길이는 초 단위(``*_kernel_s``)로 받아 입력 표본화율로 바꾼다.
  예: 0.22 s → TFR 11칸, 전압 23점. 그래서 같은 yaml로 두 입력의 시간 범위가 같아진다.
- 풀링 크기(pool1, pool2, pool, stride)는 표본 수 단위다.
- 마지막에 시간축을 ``n_bins``개 구간으로 평균하므로, 과제마다 시간 길이가 달라도
  분류층의 크기가 같다.
- ``embed``는 분류층 바로 앞의 임베딩(``embedding_dim``차원)을 돌려준다 (대조 학습용).
  ``forward``는 ``classifier(embed(x))``다.
"""

from .eegconformer import EEGConformer
from .eegnet import EEGNet
from .layers import FrozenEncoderClassifier, ProjectionHead, check_input, pool_time_bins
from .utils import (build_model, class_prototypes, embed_all, load_pretrained_perception, predict,
                    prototype_predict, seconds_to_odd_samples)
