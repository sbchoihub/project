#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HAZOP – Train
- 벡터라이저 + LR + (Calibrated)SVC 학습
- 싱글톤(샘플=1) 클래스 프로토타입 벡터 저장
- 아티팩트: models/freq_artifacts.pkl, models/sev_artifacts.pkl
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
from sklearn.preprocessing import normalize


# ------- 동의어/정규화 (inference와 동일해야 함) -------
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

def make_text_union():
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2,5), min_df=2, max_features=150000)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=2, max_features=80000)
    return FeatureUnion([("char", char_vec), ("word", word_vec)])


def train_one(X_text, y, out_path):
    vec = make_text_union()
    Xv_tr = vec.fit_transform(X_text)

    lr = LogisticRegression(max_iter=600, class_weight="balanced", C=2.0, n_jobs=1)
    lr.fit(Xv_tr, y)

    classes = None
    svc = LinearSVC(C=1.0, class_weight="balanced")
    min_count = min(Counter(y).values())
    if min_count < 2:
        # 보정X: 추론에서 margin→softmax 근사
        svc.fit(Xv_tr, y)
        classes = svc.classes_
        calibrated = None   # 표기용
    else:
        cal = CalibratedClassifierCV(svc, cv=min(3, min_count))
        cal.fit(Xv_tr, y)
        classes = cal.classes_
        svc = cal           # 추론에서 predict_proba 사용 가능
        calibrated = True

    # 싱글톤 프로토타입 저장
    cnt = Counter(y)
    singletons = [lbl for lbl, c in cnt.items() if c == 1]
    Xv_tr_n = normalize(Xv_tr, copy=False)
    singleton_protos = {}
    for lbl in singletons:
        tr_idx = np.where(y.values == lbl)[0][0]
        singleton_protos[lbl] = Xv_tr_n[tr_idx]  # CSR row

    art = {
        "vec": vec,
        "lr": lr,
        "svc_or_cal": svc,   # CalibratedClassifierCV 또는 LinearSVC
        "classes": np.array(classes),
        "calibrated": calibrated,
        "singleton_protos": singleton_protos,
        "y_train": y.values,  # 필요 시 디버깅/확인용
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(art, out_path, compress=3)
    print(f"[저장] {out_path}")


def main(args):
    train = pd.read_csv(args.train)
    possible = [
        "이탈","원인","결과","안전조치",
        "이탈(DEVIATION)","원인(CAUSE)","결과(CONSEQUENCE)",
        "현재 안전조치(SAFETY/MANAGEMENT)",
        "Deviation","Cause","Consequence","Safeguard"
    ]
    input_cols = [c for c in possible if c in train.columns]
    if not input_cols:
        input_cols = list(train.select_dtypes("object").columns)
        print("[경고] 예상 컬럼 없음 → 전체 문자열 컬럼 사용:", input_cols)

    X_text = combine_inputs(train, input_cols)
    y_freq = train["빈도"].astype(str)
    y_sev  = train["강도"].astype(str)

    os.makedirs(args.outdir, exist_ok=True)
    train_one(X_text, y_freq, os.path.join(args.outdir, "freq_artifacts.pkl"))
    train_one(X_text, y_sev,  os.path.join(args.outdir, "sev_artifacts.pkl"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--outdir", default="models")
    args = p.parse_args()
    main(args)
