# Xie2020 심상 EEG: 후반 구간 지각 → 심상 대조 학습

Xie, Kaiser & Cichy (2020) 공개 EEG(지각·심상, 사물 12개, 참가자 36명)로,
**지각 0.2–0.5 s**에서 학습한 지각 인코더를 기준으로 **심상 2.0–2.5 s**를 대조 학습해 분류하는 실험 코드다.

**처음이라면 [`GUIDE.md`](GUIDE.md)부터 읽는다.** 실험의 목적, 대조 학습 개념, 구간을 고른 이유, Colab 실행 방법, 결과 보고 방법이 모두 들어 있다.

## 빠른 시작

1. **데이터 접근**: [공유 구글 드라이브 폴더](https://drive.google.com/drive/folders/1AR_bowLzXRgb3N8dv4s3E6dMBc-gLaBb?usp=sharing)의 접근 권한을 받고, **"드라이브에 바로가기 추가"** 로 `내 드라이브/xie2020_data`를 만든다 (안에 `PreprocVoltage_v2`, `PreprocTFR_v2`).
2. **코드 올리기**: 이 폴더(`seunghyun`)를 `내 드라이브` 바로 아래에 올린다.
3. **학습**: 드라이브에서 [`colab_late_window_contrastive.ipynb`](colab_late_window_contrastive.ipynb)를 Colab으로 열고, GPU 런타임에서 셀을 위에서부터 차례로 실행한다. 데이터는 드라이브에서 바로 읽는다.
4. **평가**: 학습이 끝나면 [`notebook/classification_results.ipynb`](notebook/classification_results.ipynb)(분류·지각 인코더 확인)와 [`notebook/contrastive_results.ipynb`](notebook/contrastive_results.ipynb)(대조 학습 vs 기준선)를 Colab으로 열어 실행한다.

경로가 다르면 학습 노트북 0번 셀의 `PROJECT_DIR`(이 폴더)·`DATA_SOURCE`(데이터 폴더), 평가 노트북 첫 코드 셀의 `PROJECT_DIR`만 바꾼다.

## 폴더 구성

```
seunghyun/
├── GUIDE.md                              실험 설명서 (먼저 읽기)
├── colab_late_window_contrastive.ipynb   Colab 학습 노트북 (드라이브 마운트 → 데이터 확인 → Step 1 분류 → Step 2 대조 학습)
├── assets/                               설명서 그림 (.png, .pdf)과 그림 생성 스크립트
├── script/                               실행 스크립트
│   ├── train_classifier.py               참가자·과제별 12-class 분류 (Step 1)
│   ├── train_contrastive.py              지각 → 심상 대조 학습 + 심상 분류 (Step 2)
│   └── …                                 그 밖의 분석 스크립트 (이 실험에서는 쓰지 않음)
├── config/                               hydra 설정 (학습·입력·모델 기본값)
├── core/                                 공용 코드 (데이터 읽기, 모델, 손실, 평가)
├── notebook/                             평가 노트북 (classification_results, contrastive_results는 Colab에서 바로 실행 가능, 출력은 지워 둠)
├── train_*.sh                            로컬에서 일괄 실행하는 셸 스크립트 (참고)
└── requirements.txt, environment.yaml, setup.sh, data_download.sh   로컬 환경 (Colab에서는 필요 없음)
```

학습 결과(`outputs/`)와 로그(`logs/`)는 실행하면 이 폴더 안에 생긴다. 데이터·결과·로그는 git에 올리지 않는다(`.gitignore`).

## 환경

- Colab: 노트북이 `hydra-core==1.3.6`, `mne==1.12.0`만 설치하고 나머지는 Colab 기본 패키지를 쓴다.
- 로컬: `bash setup.sh`로 conda 환경(`xie2020`, Python 3.10, `requirements.txt`)을 만든다.

## 참고문헌

- Xie, S., Kaiser, D., & Cichy, R. M. (2020). Visual imagery and perception share neural representations in the alpha frequency band. *Current Biology*. 데이터: OSF [ykp9w](https://osf.io/ykp9w/)
- Lawhern, V. J., et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*.
