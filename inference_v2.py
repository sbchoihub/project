#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HAZOP – Inference
- 저장된 아티팩트(models/*.pkl) 로드 → test 예측 → submission 저장
- 동의어 정규화 + 룰 보정 + 싱글톤 코사인 부스팅
"""

import argparse, os, re, joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize


# ----- 동의어/정규화 (train과 동일해야 함) -----
SYNONYM_GROUPS = {
    "작동불가": [
        "작동하지 않는 경우", "작동하지 않", "작동 불가", "작동 안됨", "미작동",
        "열림 실패", "닫힘 실패", "open fail", "close fail", "고장"
    ],
    "purge불가": ["purge 불가", "purge 실패", "purge 안됨", "purge 미실시"],
    "누출": ["누출", "leakage", "leak"],
    "폭발": ["폭발", "explosion", "폭굉"],
    "화재": ["화재", "발화", "불꽃 발생", "fire"],
    "압력이상": ["압력상승", "과압", "압력 과다", "고압", "저압", "low pressure", "high pressure"],
    "유량이상": ["no flow", "low flow", "유량 없음", "유량 부족", "flow failure"],
    "수위이상": ["level high", "level low", "수위 상승", "수위 저하", "high level", "low level"],
    "차단": ["밸브 닫힘", "밸브 차단", "shut-off", "폐쇄", "차단"],
    "센서오류": ["센서 오류", "센서 이상", "계측기 고장", "detector failure", "instrument fail", "sensor fail"],
    "인터록/정지": ["인터록", "interlock", "trip", "shutdown"],
}
def normalize_with_synonyms(text: str) -> str:
    if not isinstance(text, str): return ""
    t = text
    for norm, variants in SYNONYM_GROUPS.items():
        for v in variants:
            pattern = re.escape(v).replace("\\ ", r"\s*").replace("\\-", r"[-\s]*")
            t = re.sub(pattern, norm, t, flags=re.IGNORECASE)
    return t

def clean_text(x: str) -> str:
    if not isinstance(x, str): return ""
    x = x.lower()
    x = re.sub(r"\s+", " ", x)
    x = re.sub(r"[^가-힣a-z0-9\s/.\-]", "", x)
    x = x.strip()
    for k, v in {"fire":"화재","leak":"누출","explosion":"폭발","valve":"밸브","pump":"펌프","pressure":"압력","temperature":"온도"}.items():
        x = x.replace(k, v)
    x = normalize_with_synonyms(x)
    return x

def combine_inputs(df: pd.DataFrame, cols) -> pd.Series:
    parts = [df[c].fillna("").astype(str).map(clean_text) for c in cols]
    s = parts[0]
    for p in parts[1:]:
        s = s + " [SEP] " + p
    return s

def postprocess_freq_rules(norm_text_series: pd.Series, pred_freq: np.ndarray) -> np.ndarray:
    out = []
    for s, y in zip(norm_text_series, pred_freq):
        ss = s.lower()
        newy = y
        if ("purge불가" in ss) and ("작동불가" in ss):
            newy = "5"
        elif "purge불가" in ss:
            newy = "5"
        elif ("prv" in ss) and (("작동불가" in ss) or ("압력이상" in ss) or ("저압" in ss) or ("low pressure" in ss)):
            newy = "5"
        out.append(newy)
    return np.array(out)

def cosine_boost(prob_mat, classes, Xv_te, singleton_protos, alpha=0.35):
    if not singleton_protos:
        return prob_mat
    Xv_te_n = normalize(Xv_te, copy=False)
    for lbl, proto in singleton_protos.items():
        sim = Xv_te_n.dot(proto.T).toarray().ravel()
        if lbl in classes:
            col = np.where(classes == lbl)[0][0]
            prob_mat[:, col] += alpha * sim
    prob_mat = np.maximum(prob_mat, 1e-12)
    prob_mat = prob_mat / prob_mat.sum(axis=1, keepdims=True)
    return prob_mat

def predict_with_artifacts(art, X_text_series):
    vec = art["vec"]
    lr = art["lr"]
    svc_or_cal = art["svc_or_cal"]
    classes = art["classes"]
    singleton_protos = art["singleton_protos"]

    Xv_te = vec.transform(X_text_series)
    prob_lr = lr.predict_proba(Xv_te)

    # SVC or Calibrated
    if hasattr(svc_or_cal, "predict_proba"):
        prob_svc = svc_or_cal.predict_proba(Xv_te)
    else:
        # LinearSVC (margin → softmax 근사)
        dec = svc_or_cal.decision_function(Xv_te)
        if dec.ndim == 1: dec = dec.reshape(-1,1)
        expd = np.exp(dec - dec.max(axis=1, keepdims=True))
        prob_svc = expd / expd.sum(axis=1, keepdims=True)

    prob = (prob_lr + prob_svc) / 2
    prob = cosine_boost(prob, classes, Xv_te, singleton_protos, alpha=0.35)
    pred = classes[prob.argmax(axis=1)]
    return pred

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

def main(args):
    test = pd.read_csv(args.test)
    sample = pd.read_csv(args.sample)

    possible = [
        "이탈","원인","결과","안전조치",
        "이탈(DEVIATION)","원인(CAUSE)","결과(CONSEQUENCE)",
        "현재 안전조치(SAFETY/MANAGEMENT)",
        "Deviation","Cause","Consequence","Safeguard"
    ]
    input_cols = [c for c in possible if c in test.columns]
    if not input_cols:
        input_cols = list(test.select_dtypes("object").columns)
        print("[경고] 예상 컬럼 없음 → 전체 문자열 컬럼 사용:", input_cols)

    X_test = combine_inputs(test, input_cols)

    # 아티팩트 로드
    freq_art = joblib.load(os.path.join(args.models_dir, "freq_artifacts.pkl"))
    sev_art  = joblib.load(os.path.join(args.models_dir, "sev_artifacts.pkl"))

    pred_freq = predict_with_artifacts(freq_art, X_test)
    # 빈도 룰 보정
    pred_freq = postprocess_freq_rules(X_test, pred_freq)

    pred_sev = predict_with_artifacts(sev_art, X_test)

    sub = sample.copy()
    sub["빈도"] = pred_freq
    sub["강도"] = pred_sev
    save_with_versioning(sub, os.path.join("output", args.out))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--models_dir", default="models")
    p.add_argument("--out", default="submission.csv")
    args = p.parse_args()
    main(args)
