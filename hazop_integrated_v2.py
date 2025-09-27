#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HAZOP Competition – 통합 베이스라인 스크립트 (희귀 클래스 안전 처리 버전)
"""

import argparse, re, os
import pandas as pd
import numpy as np
from scipy.sparse import hstack
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


# ------------------------------------------------
# 1. 전처리
# ------------------------------------------------
def clean_text(x: str) -> str:
    if not isinstance(x, str):
        return ""
    x = x.lower()
    x = re.sub(r"\s+", " ", x)                  # 줄바꿈/공백 정리
    x = re.sub(r"[^가-힣a-z0-9\s/.\-]", "", x)  # 불필요 특수문자 제거
    x = x.strip()
    replacements = {
        "fire": "화재",
        "leak": "누출",
        "explosion": "폭발",
        "valve": "밸브",
        "pump": "펌프",
        "pressure": "압력",
        "temperature": "온도"
    }
    for k, v in replacements.items():
        x = x.replace(k, v)
    return x

def combine_inputs(df: pd.DataFrame, input_cols) -> pd.Series:
    parts = [df[c].fillna("").astype(str).map(clean_text) for c in input_cols]
    combo = parts[0]
    for p in parts[1:]:
        combo = combo + " [SEP] " + p
    return combo


# ------------------------------------------------
# 2. 피처 엔지니어링
# ------------------------------------------------
hazop_keywords = [
    "폭발","누출","화재","과압","압력상승","과온","냉각불능",
    "밸브","차단","인터록","경보","센서","가스","독성","질식"
]

def numeric_feats(series: pd.Series):
    s = series.fillna("")
    L = s.str.len().values.reshape(-1,1)
    digits = s.str.count(r"\d").values.reshape(-1,1)
    seps = s.str.count(r"\[SEP\]").values.reshape(-1,1)
    kw = s.apply(lambda x: sum(x.count(k) for k in hazop_keywords)).values.reshape(-1,1)
    return np.hstack([L, digits, seps, kw])


def make_text_union():
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2,5),
                               min_df=2, max_features=150000)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1,2),
                               min_df=2, max_features=80000)
    union = FeatureUnion([("char", char_vec), ("word", word_vec)])
    return union


# ------------------------------------------------
# 3. 모델 학습 함수
# ------------------------------------------------
def fit_models(X_train, y_train, X_test):
    """
    Logistic Regression + LinearSVC(+보정 가능) → 확률 앙상블
    """
    # Logistic Regression
    pipe_lr = Pipeline([
        ("tfidf", make_text_union()),
        ("clf", LogisticRegression(max_iter=600, class_weight="balanced", C=2.0, n_jobs=1))
    ])
    pipe_lr.fit(X_train, y_train)
    prob_lr = pipe_lr.predict_proba(X_test)

    # LinearSVC
    vec = make_text_union()
    Xv_tr = vec.fit_transform(X_train)
    Xv_te = vec.transform(X_test)
    svc = LinearSVC(C=1.0, class_weight="balanced")

    min_count = min(Counter(y_train).values())
    if min_count < 2:
        print("[경고] 일부 클래스 샘플 수 < 2 → CalibratedClassifierCV 생략, LinearSVC 단독 사용")
        svc.fit(Xv_tr, y_train)
        dec = svc.decision_function(Xv_te)
        if dec.ndim == 1:
            dec = dec.reshape(-1,1)
        expd = np.exp(dec - dec.max(axis=1, keepdims=True))
        prob_svc = expd / expd.sum(axis=1, keepdims=True)
        classes = svc.classes_
    else:
        from sklearn.calibration import CalibratedClassifierCV
        cv_val = min(3, min_count)  # 최소 2 이상
        cal = CalibratedClassifierCV(svc, cv=cv_val)
        cal.fit(Xv_tr, y_train)
        prob_svc = cal.predict_proba(Xv_te)
        classes = cal.classes_

    # 앙상블 (단순 평균)
    prob_ens = (prob_lr + prob_svc) / 2
    pred = prob_ens.argmax(axis=1)
    return classes[pred]
    
# ------------------------------------------------
# 4. 안전 저장 함수 (output 폴더 + 버전 넘버링)
# ------------------------------------------------
def save_with_versioning(df, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    base, ext = os.path.splitext(out_path)
    final_path = out_path
    counter = 1
    while os.path.exists(final_path):
        final_path = f"{base}_v{counter}{ext}"
        counter += 1

    df.to_csv(final_path, index=False, encoding="utf-8-sig")
    print(f"[저장 완료] {final_path}")


# ------------------------------------------------
# 5. 메인 실행
# ------------------------------------------------
def main(args):
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    sample = pd.read_csv(args.sample)

    # 입력/타깃 (실제 컬럼명 대응)
    possible_inputs = [
        "이탈","원인","결과","안전조치",
        "이탈(DEVIATION)", "원인(CAUSE)", "결과(CONSEQUENCE)",
        "현재 안전조치(SAFETY/MANAGEMENT)",
        "Deviation","Cause","Consequence","Safeguard"
    ]
    input_cols = [c for c in possible_inputs if c in train.columns]
    if not input_cols:
        input_cols = list(train.select_dtypes("object").columns)
        print("[경고] 예상 입력 컬럼을 찾지 못해 전체 문자열 컬럼 사용:", input_cols)

    X_text = combine_inputs(train, input_cols)
    X_test_text = combine_inputs(test, input_cols)

    # target
    y_freq = train["빈도"].astype(str)
    y_sev  = train["강도"].astype(str)

    # --- 빈도 ---
    print("[빈도] 학습 시작")
    pred_freq = fit_models(X_text, y_freq, X_test_text)

    # --- 강도 ---
    print("[강도] 학습 시작")
    pred_sev = fit_models(X_text, y_sev, X_test_text)

    # 제출 파일 → output 폴더 저장
    sub = sample.copy()
    sub["빈도"] = pred_freq
    sub["강도"] = pred_sev
    save_with_versioning(sub, os.path.join("output", args.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--out", default="submission.csv")
    args = p.parse_args()
    main(args)
