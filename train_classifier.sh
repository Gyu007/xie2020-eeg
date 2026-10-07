#!/usr/bin/env bash
# 참가자별 12-class 분류 (지각·심상): 전체 참가자(36명) x 대역 4개 x 범위 3개
# dataset.subjects=null 이면 data_dir 안의 subjXX 전부를 학습한다.
# 참가자 목록은 실험 폴더를 정하지 않으므로, 일부 참가자로 학습한 같은 설정의 폴더에 이어서 쌓인다 (끝난 fold는 건너뜀).
# train_contrastive.sh(pretrained)는 여기서 학습한 지각 체크포인트를 쓰므로 이 스크립트를 먼저 실행한다.
# for D in voltage; do
#     python script/train_classifier.py dataset=$D \
#         "dataset.bands=[broadband,theta,alpha,beta]" \
#         "dataset.scopes=[whole,posterior,anterior]" \
#         "dataset.subjects=null" \
#         training.batch_size=16 \
#         training.epochs=300;
# done


for D in tfr voltage; do
    python script/train_classifier.py dataset=$D \
        "dataset.bands=[broadband,theta,alpha,beta]" \
        "dataset.scopes=[whole,posterior,anterior]" \
        "dataset.subjects=null" \
        training.batch_size=16 \
        training.epochs=300;
done