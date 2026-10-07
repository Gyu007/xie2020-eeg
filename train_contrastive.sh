#!/usr/bin/env bash
# 지각 → 심상 교차 대조 학습 (pretrained): 전체 참가자(36명) x 대역 4개 x 범위 3개
# PER: 고정해서 쓸 지각 체크포인트의 입력 (train_classifier.sh로 같은 참가자의 지각 학습을 먼저 끝내야 한다)
# D:   심상 입력 (voltage | tfr)
# 같은 이름의 지각 실험 폴더가 여러 개면 가장 최근에 수정된 폴더를 쓴다.
PER=voltage
for D in tfr; do
  for B in broadband theta alpha beta; do
    for S in whole posterior anterior; do
      PER_DIR=$(ls -td outputs/classification/${PER}_${B}_${S}_eegnet_* | head -1)
      python script/train_contrastive.py \
        dataset@imagery.dataset=$D \
        "imagery.dataset.bands=[$B]" \
        "imagery.dataset.scopes=[$S]" \
        "imagery.dataset.subjects=null" \
        perception.mode=pretrained \
        perception.experiment=$PER_DIR \
        training.batch_size=32 \
        contrastive.epochs=300;
    done
  done
done
