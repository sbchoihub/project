import pandas as pd, re
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score
from collections import Counter

# 1) 로드
train = pd.read_csv("./data/train.csv")
test  = pd.read_csv("./data/test.csv")
sample = pd.read_csv("./data/sample_submission.csv")

# 2) 전처리 + 입력 결합
def clean(x):
    if pd.isna(x): return ""
    x = str(x)
    x = re.sub(r"\s+", " ", x).strip()
    return x

input_cols = [c for c in [
    "이탈(DEVIATION)",
    "원인(CAUSE)",
    "결과(CONSEQUENCE)",
    "현재 안전조치(SAFETY/MANAGEMENT)"
] if c in train.columns]
def combine(df):
    parts = [df[c].fillna("").astype(str).map(clean) for c in input_cols] or \
            [df[c].fillna("").astype(str).map(clean) for c in df.select_dtypes("object").columns]
    s = parts[0]
    for p in parts[1:]:
        s = s + " [SEP] " + p
    return s

X = combine(train)
X_test = combine(test)
y_freq = train["빈도"].astype(str)
y_sev  = train["강도"].astype(str)

# 3) fold 수를 희소 클래스에 맞춰 적응
def adaptive_splits(y):
    min_count = min(Counter(y).values())
    return 5 if min_count >= 5 else (4 if min_count==4 else (3 if min_count==3 else 2))

def train_one(y, label):
    n_splits = adaptive_splits(y)
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2,4), min_df=3, max_features=200_000)
    model = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=1)
    pipe = Pipeline([("tfidf", tfidf), ("clf", model)])
    # 가벼운 CV
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, f1s = [], []
    for tr, va in skf.split(X, y):
        pipe.fit(X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[va])
        accs.append((pred == y.iloc[va]).mean())
        f1s.append(f1_score(y.iloc[va], pred, average="macro"))
    print(f"[{label}] CV acc={sum(accs)/len(accs):.4f}, macroF1={sum(f1s)/len(f1s):.4f}")
    # 전체 재학습
    pipe.fit(X, y)
    return pipe

freq_model = train_one(y_freq, "빈도")
sev_model  = train_one(y_sev,  "강도")

# 4) 예측 + 제출
pred_freq = freq_model.predict(X_test)
pred_sev  = sev_model.predict(X_test)
sub = sample.copy()
sub["빈도"] = pred_freq
sub["강도"] = pred_sev
sub.to_csv("./output/submission_baseline2.csv", index=False)
print("Saved: submission_baseline2.csv")
