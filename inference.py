#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HAZOP Competition – Inference (제출용)
- 저장된 아티팩트(models/*.pkl) 로드
- 클래스 순서 정렬 후 LR/SVC 확률 평균
- output 폴더에 덮어쓰기 방지 저장(UTF-8-SIG)
"""

import argparse, os, re, joblib
import numpy as np
import pandas as pd

# -----------------------
# 전처리 (train과 동일)
# -----------------------
def clean_text(x: str) -> str:
    if not isinstance(x, str):
        return ""
    x = x.lower()
    x = re.sub(r"\s+", " ", x)
    x = re.sub(r"[^가-힣a-z0-9\s/.\-]", "", x)
    x = x.strip()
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

# -----------------------
# 유틸
# -----------------------
def save_with_versioning(df, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    base, ext = os.path.splitext(out_path)
    final_path = out_path
    k = 1
    while os.path.exists(final_path):
        final_path = f"{base}_v{k}{ext}"
        k += 1
    df.to_csv(final_path, index=False, encoding="utf-8-sig")
    print(f"[저장 완료] {final_path}")

def predict_one(art_path, X_text_series):
    art = joblib.load(art_path)
    vec = art["vec"]
    lr = art["lr"]
    svc_or_cal = art["svc_or_cal"]
    classes_svc = art["classes_svc"]
    classes_lr  = art["classes_lr"]

    Xv_te = vec.transform(X_text_series)

    # LR 확률
    prob_lr = lr.predict_proba(Xv_te)

    # SVC 확률(보정 유무에 따라)
    if hasattr(svc_or_cal, "predict_proba"):
        prob_svc = svc_or_cal.predict_proba(Xv_te)
    else:
        # LinearSVC: margin → softmax 근사
        dec = svc_or_cal.decision_function(Xv_te)
        if dec.ndim == 1:
            dec = dec.reshape(-1,1)
        expd = np.exp(dec - dec.max(axis=1, keepdims=True))
        prob_svc = expd / expd.sum(axis=1, keepdims=True)

    # *** 클래스 순서 정렬 후 평균 (핵심 버그 방지) ***
    # prob_svc의 클래스 순서를 기준으로 prob_lr 정렬
    aligned_lr = np.zeros_like(prob_svc)
    for i, cls in enumerate(classes_svc):
        j = np.where(classes_lr == cls)[0][0]
        aligned_lr[:, i] = prob_lr[:, j]

    prob_ens = (aligned_lr + prob_svc) / 2
    pred_idx = prob_ens.argmax(axis=1)
    return classes_svc[pred_idx]

def main(args):
    test = pd.read_csv(args.test)
    sample = pd.read_csv(args.sample)

    possible_inputs = [
        "이탈","원인","결과","안전조치",
        "이탈(DEVIATION)","원인(CAUSE)","결과(CONSEQUENCE)",
        "현재 안전조치(SAFETY/MANAGEMENT)",
        "Deviation","Cause","Consequence","Safeguard"
    ]
    input_cols = [c for c in possible_inputs if c in test.columns]
    if not input_cols:
        input_cols = list(test.select_dtypes("object").columns)
        print("[경고] 예상 입력 컬럼을 찾지 못해 전체 문자열 컬럼 사용:", input_cols)

    X_test = combine_inputs(test, input_cols)

    # 예측
    pred_freq = predict_one(os.path.join(args.models_dir, "freq_artifacts.pkl"), X_test)
    pred_sev  = predict_one(os.path.join(args.models_dir, "sev_artifacts.pkl"),  X_test)

    sub = sample.copy()
    sub["빈도"] = pred_freq
    sub["강도"] = pred_sev

    save_with_versioning(sub, os.path.join("output", args.out))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", required=True, help="상대경로 예) data/test.csv")
    p.add_argument("--sample", required=True, help="상대경로 예) data/sample_submission.csv")
    p.add_argument("--models_dir", default="models", help="학습 아티팩트 폴더")
    p.add_argument("--out", default="submission.csv", help="output 폴더 아래 저장 파일명")
    args = p.parse_args()
    main(args)
