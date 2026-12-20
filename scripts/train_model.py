"""
락업 체크 - 리스크 등급 모델 학습 및 이벤트 스터디 요약

- 목표 변수: 해제일 전후 [-5, +10] 거래일 누적 초과수익률(CAR) <= -10%  ("큰 폭 하락" 이벤트)
- 모델: 로지스틱 회귀·의사결정나무·랜덤포레스트·XGBoost를 연도별 롤링 교차검증으로 비교해 가장 좋은 모델을 선택
        최종 성능은 학습에 쓰지 않은 최근 기간(시간 순 분할)으로 보고
- 신호등 등급: 학습 데이터 예측 확률의 분위수 기준 (하위 40% 안전, 중간 35% 주의, 상위 25% 경계)
- 출력: models/model.joblib, models/metrics.json, data/event_study.csv
"""
import os, json
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
os.makedirs(MODELS, exist_ok=True)

FEATURES = ["log_mcap", "kosdaq", "LockupMonths", "runup_since_list", "ret_20d",
            "vol_20d", "log_turnover", "drawdown_from_peak", "mkt_ret_20d"]
THRESH = -0.10
SPLIT_DATE = "2024-07-01"

ev = pd.read_csv(os.path.join(DATA, "events.csv"), parse_dates=["EventDate", "ListDate"])
ev["log_turnover"] = np.log10(ev["turnover_20d"].clip(lower=1e-5))
# 예탁결제원 보호예수 데이터가 있으면 해제 전 '묶여 있는 물량' 특성을 추가 (해제 전에 알 수 있는 정보만)
KSD_FEATURES = ["locked_total", "locked_major", "locked_inst", "locked_venture"]
HAS_KSD = all(c in ev for c in KSD_FEATURES) and ev.loc[~ev["Upcoming"], "locked_total"].notna().mean() > 0.5
if HAS_KSD:
    FEATURES = FEATURES + KSD_FEATURES
print("features:", FEATURES)

# ---------- 이벤트 스터디 요약 (해제 vs 비해제 시점 비교) ----------
done = ev[ev["CAR_m5_10"].notna()].copy()
# 실제 해제일 데이터는 차수가 다양하므로 가장 가까운 표준 차수(1·3·6·12개월)로 묶어서 집계
done["MonthBucket"] = np.where(done["Placebo"], done["LockupMonths"],
                               done["LockupMonths"].map(lambda m: min([1, 3, 6, 12], key=lambda x: abs(x - m))))
rows = []
for (plc, mth), g in done.groupby(["Placebo", "MonthBucket"]):
    rows.append(dict(Placebo=plc, LockupMonths=mth, n=len(g),
                     CAR_m5_10_mean=g["CAR_m5_10"].mean(), CAR_m5_10_median=g["CAR_m5_10"].median(),
                     CAR_0_20_mean=g["CAR_0_20"].mean(), big_drop_rate=(g["CAR_m5_10"] <= THRESH).mean()))
es = pd.DataFrame(rows)
es.to_csv(os.path.join(DATA, "event_study.csv"), index=False)
real, plc = done[~done["Placebo"]], done[done["Placebo"]]
tt = stats.ttest_ind(real["CAR_m5_10"], plc["CAR_m5_10"], equal_var=False)
mw = stats.mannwhitneyu(real["CAR_m5_10"], plc["CAR_m5_10"])

# 조건별 효과 (어떤 조건에서 해제 효과가 크게 나타나는가)
real = real.copy()
real["size_grp"] = pd.qcut(real["mcap_eok"], 3, labels=["소형", "중형", "대형"])
real["runup_grp"] = pd.qcut(real["runup_since_list"], 3, labels=["상장후 하락", "보합", "상장후 급등"])
cond = []
cond_cols = ["size_grp", "runup_grp", "Market"]
if "main_holder" in real and real["main_holder"].notna().any():
    cond_cols.append("main_holder")
    ur = real["unlock_ratio"]
    real["unlock_grp"] = pd.qcut(ur.rank(method="first"), 3, labels=["해제물량 적음", "보통", "해제물량 많음"]) if ur.notna().sum() > 30 else np.nan
    cond_cols.append("unlock_grp")
for col in cond_cols:
    for k, g in real.groupby(col, observed=True):
        cond.append(dict(group=col, level=str(k), n=len(g), CAR_mean=g["CAR_m5_10"].mean(),
                         CAR_median=g["CAR_m5_10"].median(), big_drop_rate=(g["CAR_m5_10"] <= THRESH).mean()))
pd.DataFrame(cond).to_csv(os.path.join(DATA, "condition_effects.csv"), index=False)

# ---------- 분류 모델 ----------
BASE = [f for f in FEATURES if f not in KSD_FEATURES]
data = real.dropna(subset=BASE + ["CAR_m5_10"]).copy()
data["y"] = (data["CAR_m5_10"] <= THRESH).astype(int)
# 시간 순 분할: 마지막 30% 기간을 검증용으로 사용 (데이터 기간이 달라도 동작)
SPLIT_DATE = str(data["EventDate"].quantile(0.7).date())
tr, te = data[data["EventDate"] < SPLIT_DATE], data[data["EventDate"] >= SPLIT_DATE]

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def make_logit(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=2000))


# ---------- 후보 모델 비교 ----------
# 학습 기간 안에서 연도별 롤링 교차검증(과거 연도로 학습 → 다음 연도 평가)으로 모델을 고르고,
# 고른 모델의 최종 성능은 한 번도 보지 않은 검증 기간(SPLIT_DATE 이후)으로 보고합니다.
CANDIDATES = {
    "로지스틱 회귀 (C=0.01)": lambda: make_logit(0.01),
    "로지스틱 회귀 (C=0.1)": lambda: make_logit(0.1),
    "로지스틱 회귀 (C=1)": lambda: make_logit(1.0),
    "의사결정나무 (깊이 3)": lambda: make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(max_depth=3, min_samples_leaf=60, random_state=0)),
    "의사결정나무 (깊이 4)": lambda: make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(max_depth=4, min_samples_leaf=60, random_state=0)),
    "랜덤포레스트 (깊이 6)": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=30, random_state=0, n_jobs=-1)),
    "XGBoost (깊이 2)": lambda: XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                                            min_child_weight=20, reg_lambda=5, random_state=42, eval_metric="logloss"),
    "XGBoost (깊이 3)": lambda: XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                                            min_child_weight=20, reg_lambda=5, random_state=42, eval_metric="logloss"),
}
years = sorted(tr["EventDate"].dt.year.unique())[2:]
compare = []
for name, mk in CANDIDATES.items():
    cv = []
    for y in years:
        a, b = tr[tr["EventDate"].dt.year < y], tr[tr["EventDate"].dt.year == y]
        if b["y"].nunique() < 2 or len(a) < 100:
            continue
        cv.append(roc_auc_score(b["y"], mk().fit(a[FEATURES], a["y"]).predict_proba(b[FEATURES])[:, 1]))
    m = mk().fit(tr[FEATURES], tr["y"])
    compare.append(dict(model=name, cv_auc=float(np.mean(cv)), test_auc=float(roc_auc_score(te["y"], m.predict_proba(te[FEATURES])[:, 1])),
                        train_auc=float(roc_auc_score(tr["y"], m.predict_proba(tr[FEATURES])[:, 1]))))
compare = pd.DataFrame(compare).sort_values("cv_auc", ascending=False)
compare.to_csv(os.path.join(MODELS, "model_compare.csv"), index=False)
BEST = compare.iloc[0]["model"]
print(compare.round(3).to_string(index=False)); print("선택된 모델:", BEST)

best = CANDIDATES[BEST]().fit(tr[FEATURES], tr["y"])
p_best, p_tr = best.predict_proba(te[FEATURES])[:, 1], best.predict_proba(tr[FEATURES])[:, 1]
q40, q75 = np.quantile(p_tr, [0.40, 0.75])

def grade(p):
    return np.where(p >= q75, "경계", np.where(p >= q40, "주의", "안전"))

te = te.copy()
te["grade"] = grade(p_best)
lift = te.groupby("grade").agg(n=("y", "size"), big_drop_rate=("y", "mean"), CAR_mean=("CAR_m5_10", "mean")).reindex(["안전", "주의", "경계"])
row_best = compare.iloc[0]

metrics = dict(
    target=f"CAR[-5,+10] <= {int(THRESH*100)}%", split_date=SPLIT_DATE, features=FEATURES, ksd_features=bool(HAS_KSD),
    model_name=BEST, cv_years=[int(y) for y in years],
    n_train=int(len(tr)), n_test=int(len(te)), base_rate_train=float(tr["y"].mean()), base_rate_test=float(te["y"].mean()),
    auc_best=float(row_best["test_auc"]), auc_best_cv=float(row_best["cv_auc"]), auc_best_train=float(row_best["train_auc"]),
    brier_best=float(brier_score_loss(te["y"], p_best)),
    model_compare=compare.to_dict(orient="records"),
    grade_thresholds=dict(q40=float(q40), q75=float(q75)),
    grade_lift={k: {kk: (None if pd.isna(vv) else float(vv)) for kk, vv in v.items()} for k, v in lift.to_dict(orient="index").items()},
    event_vs_placebo=dict(event_mean=float(real["CAR_m5_10"].mean()), placebo_mean=float(plc["CAR_m5_10"].mean()),
                          event_median=float(real["CAR_m5_10"].median()), placebo_median=float(plc["CAR_m5_10"].median()),
                          welch_t=float(tt.statistic), welch_p=float(tt.pvalue), mannwhitney_p=float(mw.pvalue),
                          n_event=int(len(real)), n_placebo=int(len(plc))),
    n_events_total=int(len(data)), period=f"{data['EventDate'].min().date()} ~ {data['EventDate'].max().date()}",
)
# 최종 모델은 전체 데이터로 재학습 (평가는 위 시간 분할 결과로 보고)
final = CANDIDATES[BEST]().fit(data[FEATURES], data["y"])
p_all = final.predict_proba(data[FEATURES])[:, 1]
q40f, q75f = np.quantile(p_all, [0.40, 0.75])
metrics["grade_thresholds_final"] = dict(q40=float(q40f), q75=float(q75f))
if "로지스틱" in BEST:
    lr, sc = final[-1], final[-2]
    metrics["logit_coefs_std"] = dict(zip(FEATURES, map(float, lr.coef_[0])))

# k-NN용 표준화 정보
knn_feats = ["log_mcap", "runup_since_list", "ret_20d", "vol_20d", "log_turnover", "drawdown_from_peak"] + (["locked_total"] if HAS_KSD else [])
mu, sd = data[knn_feats].mean(), data[knn_feats].std()

joblib.dump(dict(model=final, model_name=BEST, features=FEATURES, q40=q40f, q75=q75f,
                 knn_feats=knn_feats, knn_mu=mu.to_dict(), knn_sd=sd.to_dict()), os.path.join(MODELS, "model.joblib"))
json.dump(metrics, open(os.path.join(MODELS, "metrics.json"), "w"), ensure_ascii=False, indent=2)
print(json.dumps(metrics, ensure_ascii=False, indent=1))
print(es.round(3)); print(pd.DataFrame(cond).round(3))
