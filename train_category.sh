#!/usr/bin/env bash
# 심상 범주(4-class) 분류: 입력 2종 x 대역 4개 x 범위 3개 = 24개 실험, 참가자 8명 x fold 3개
for D in tfr voltage; do
    python script/train_category.py dataset=$D \
        "dataset.bands=[broadband,theta,alpha,beta]" \
        "dataset.scopes=[whole,posterior,anterior]" \
        "dataset.subjects=[subj01, subj05, subj10, subj15, subj20, subj25, subj30, subj35]" \
        "dataset.img_window=[2.0,2.5]" \
        training.batch_size=16 \
        training.epochs=300;
done
