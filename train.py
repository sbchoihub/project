#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HAZOP Competition – Train (제출용)
- 전처리 → TF-IDF(문자2-5 + 단어1-2) → LR, LinearSVC(필요 시 보정)
- 학습 아티팩트(models/*.pkl) 저장
- 상대경로/UTF-8
"""

import argparse, os, re, joblib
import numpy as np
import pandas as pd
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# -----------------------
# 전처리
# -----------------------
def clean_text(x: str) -> str:
    if not isinstance(x, str):
        return ""
    x = x.lower()
    x = re.sub(r"\s+", " ", x)                  # 공백/줄바꿈 정리
    x = re.sub(r"[^가-힣a-z0-9\s/.\-]", "", x)  # 불필요 특수문자 제거 (/,.- 보존)
    x = x.strip()
    # 가벼운 영→한 용어치환(정보보존)
    repl = {
        "fire": "화재",
        "leak": "누출",
        "explosion": "폭발",
        "valve": "밸브",
        "pump": "펌프",
        "pressure": "압력",
        "temperature": "온도"
    }
    for k, v in repl.items():
        x = x.replace(k, v)
    return x

def combine_inputs(df: pd.DataFrame, input_cols) -> pd.Series:
    parts = [df[c].fillna("").astype(str).map(clean_text) for c in input_cols]
    s = parts[0]
    for p in parts[1:]:
        s = s + " [SEP] " + p
    return s

def make_text_union():
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2,5),
                               min_df=2, max_features=150000)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1,2),
                               min_df=2, max_features=80000)
    return FeatureUnion([("char", char_vec), ("word", word_vec)])

# -----------------------
# 학습 루틴
# -----------------------
def train_one(X_text, y, out_path):
    vec = make_text_union()
    Xv_tr = vec.fit_transform(X_text)

    # 1) Logistic Regression
    lr = LogisticRegression(max_iter=600, class_weight="balanced", C=2.0, n_jobs=1)
    lr.fit(Xv_tr, y)
    lr_classes = lr.classes_

    # 2) LinearSVC (+ 필요 시 보정)
    svc_base = LinearSVC(C=1.0, class_weight="balanced")
    min_count = min(Counter(y).values())
    if min_count < 2:
        # 보정 불가: 추론에서 decision_function → softmax 근사 사용
        svc_or_cal = svc_base.fit(Xv_tr, y)
        classes = svc_or_cal.classes_
        calibrated = False
    else:
        cal = CalibratedClassifierCV(svc_base, cv=min(3, min_count))
        cal.fit(Xv_tr, y)
        svc_or_cal = cal
        classes = cal.classes_
        calibrated = True

    art = {
        "vec": vec,
        "lr": lr,
        "svc_or_cal": svc_or_cal,   # CalibratedClassifierCV or LinearSVC
        "classes_svc": np.array(classes),
        "classes_lr": np.array(lr_classes),
        "calibrated": calibrated,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(art, out_path, compress=3)
    print(f"[저장] {out_path}")

def main(args):
    train = pd.read_csv(args.train)

    # 입력 컬럼 자동 매핑
    possible_inputs = [
        "이탈","원인","결과","안전조치",
        "이탈(DEVIATION)","원인(CAUSE)","결과(CONSEQUENCE)",
        "현재 안전조치(SAFETY/MANAGEMENT)",
        "Deviation","Cause","Consequence","Safeguard"
    ]
    input_cols = [c for c in possible_inputs if c in train.columns]
    if not input_cols:
        input_cols = list(train.select_dtypes("object").columns)
        print("[경고] 예상 입력 컬럼을 찾지 못해 전체 문자열 컬럼 사용:", input_cols)

    X_text = combine_inputs(train, input_cols)
    y_freq = train["빈도"].astype(str)
    y_sev  = train["강도"].astype(str)

    os.makedirs(args.outdir, exist_ok=True)
    train_one(X_text, y_freq, os.path.join(args.outdir, "freq_artifacts.pkl"))
    train_one(X_text, y_sev,  os.path.join(args.outdir, "sev_artifacts.pkl"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="상대경로 예) data/train.csv")
    p.add_argument("--outdir", default="models", help="학습 아티팩트 저장 폴더")
    args = p.parse_args()
    main(args)
