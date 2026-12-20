"""
CB 전환·BW 행사·제3자배정 유상증자 해제 이벤트 검증과 리스크 등급 모델

  1) 이벤트 스터디: 이벤트 vs 비교군(91일 전) 초과수익률 차이 검정 (종류별)
  2) 조건별 효과: 전환가 대비 주가(머니니스), 물량 비율, 거래량 대비 물량
  3) 8개 후보 모델을 연도별 롤링 교차검증으로 비교 → 1위 모델 저장
출력: models/model_dart.joblib, models/metrics_dart.json, models/model_compare_dart.csv, data/dart_condition_effects.csv
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA, MODELS = os.path.join(ROOT, "data"), os.path.join(ROOT, "models")
# 정답 기준: 해제 D-5 ~ D+10 시장 대비 누적 수익률이 −10% 이하이면 '큰 하락'(1)
#  · −5%는 해제가 없어도 42%가 해당해 평범한 흔들림과 구분이 안 되고, −15%는 학습할 사례가 1.6배 적음
#  · 근거 그래프와 표: analysis/모델링_과정.ipynb 2장
THRESH = -0.10

ev = pd.read_csv(os.path.join(DATA, "dart_events.csv"), parse_dates=["EventDate", "FeatureDate"], dtype={"Code": str})
ev["log_turnover"] = np.log10(ev["turnover_20d"].clip(lower=1e-5))
ev["log_unlock_days"] = np.log10(ev["unlock_vol_days"].clip(lower=0.01, upper=1000))
ev["moneyness"] = ev["moneyness"].clip(-0.9, 5)
for t, c in [("CB 전환", "is_cb"), ("BW 행사", "is_bw"), ("유상증자 제3자배정", "is_pi")]:
    ev[c] = (ev["EventType"] == t).astype(int)
done = ev[ev["CAR_m5_10"].notna()].copy()
real, plc = done[~done["Placebo"]], done[done["Placebo"]]

# ---------- 1) 이벤트 vs 비교군 ----------
by_type = {}
for t, g in real.groupby("EventType"):
    p = plc[plc["EventType"] == t]
    tt = stats.ttest_ind(g["CAR_m5_10"], p["CAR_m5_10"], equal_var=False)
    by_type[t] = dict(n_event=int(len(g)), n_placebo=int(len(p)), event_mean=float(g["CAR_m5_10"].mean()), placebo_mean=float(p["CAR_m5_10"].mean()),
                      event_0_20=float(g["CAR_0_20"].mean()), big_drop_event=float((g["CAR_m5_10"] <= THRESH).mean()),
                      big_drop_placebo=float((p["CAR_m5_10"] <= THRESH).mean()), welch_p=float(tt.pvalue))
tt_all = stats.ttest_ind(real["CAR_m5_10"], plc["CAR_m5_10"], equal_var=False)
print(pd.DataFrame(by_type).T.round(4).to_string())

# ---------- 2) 조건별 효과 ----------
rows = []
cb = real[real["EventType"].isin(["CB 전환", "BW 행사"]) & real["moneyness"].notna()]
for lvl, m in [("주가 < 전환가 (전환 유인 낮음)", cb["moneyness"] < 0), ("주가 0~30% 위", cb["moneyness"].between(0, 0.3)),
               ("주가 30% 이상 위 (전환 차익 큼)", cb["moneyness"] > 0.3)]:
    g = cb[m]; rows.append(dict(group="전환가 대비 주가", level=lvl, n=len(g), CAR_mean=g["CAR_m5_10"].mean(), big_drop_rate=(g["CAR_m5_10"] <= THRESH).mean()))
q = real["unlock_ratio"].quantile([1 / 3, 2 / 3]).values
for lvl, m in [("물량 적음", real["unlock_ratio"] < q[0]), ("보통", real["unlock_ratio"].between(q[0], q[1])), ("물량 많음", real["unlock_ratio"] > q[1])]:
    g = real[m]; rows.append(dict(group="발행주식 대비 물량", level=lvl, n=len(g), CAR_mean=g["CAR_m5_10"].mean(), big_drop_rate=(g["CAR_m5_10"] <= THRESH).mean()))
for t, g in real.groupby("EventType"):
    rows.append(dict(group="이슈 종류", level=t, n=len(g), CAR_mean=g["CAR_m5_10"].mean(), big_drop_rate=(g["CAR_m5_10"] <= THRESH).mean()))
cond = pd.DataFrame(rows)
cond.to_csv(os.path.join(DATA, "dart_condition_effects.csv"), index=False)
print(cond.round(4).to_string(index=False))

# ---------- 3) 모델 ----------
FEATURES = ["log_mcap", "kosdaq", "ret_20d", "ret_120d", "vol_20d", "log_turnover", "drawdown_from_peak", "mkt_ret_20d",
            "unlock_ratio", "log_unlock_days", "moneyness", "is_cb", "is_bw", "is_pi"]
data = real.dropna(subset=["vol_20d", "ret_20d"]).copy()
data["y"] = (data["CAR_m5_10"] <= THRESH).astype(int)
SPLIT = str(data["EventDate"].quantile(0.7).date())
tr, te = data[data["EventDate"] < SPLIT], data[data["EventDate"] >= SPLIT]


def logit(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=3000))


CAND = {
    "로지스틱 회귀 (C=0.01)": lambda: logit(0.01), "로지스틱 회귀 (C=0.1)": lambda: logit(0.1), "로지스틱 회귀 (C=1)": lambda: logit(1.0),
    "의사결정나무 (깊이 3)": lambda: make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(max_depth=3, min_samples_leaf=60, random_state=0)),
    "의사결정나무 (깊이 4)": lambda: make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(max_depth=4, min_samples_leaf=60, random_state=0)),
    "랜덤포레스트 (깊이 6)": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=30, random_state=0, n_jobs=-1)),
    "XGBoost (깊이 2)": lambda: XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, reg_lambda=5, random_state=42),
    "XGBoost (깊이 3)": lambda: XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, reg_lambda=5, random_state=42),
}
# 연도별 롤링 교차검증: 처음 2년은 학습만 하고, 그 뒤 해마다 '그 이전 연도들로 학습 → 그해 평가'
# 모델은 이 평균 AUC로만 고르고, 최근 30% 기간(te)의 점수는 보고용으로만 씀 (검증 점수로 고르면 '커닝')
years = sorted(tr["EventDate"].dt.year.unique())[2:]
cmp_ = []
for name, mk in CAND.items():
    cv = [roc_auc_score(b["y"], mk().fit(a[FEATURES], a["y"]).predict_proba(b[FEATURES])[:, 1])
          for y in years for a, b in [(tr[tr["EventDate"].dt.year < y], tr[tr["EventDate"].dt.year == y])] if b["y"].nunique() == 2 and len(a) > 200]
    m = mk().fit(tr[FEATURES], tr["y"])
    cmp_.append(dict(model=name, cv_auc=float(np.mean(cv)), test_auc=float(roc_auc_score(te["y"], m.predict_proba(te[FEATURES])[:, 1])),
                     train_auc=float(roc_auc_score(tr["y"], m.predict_proba(tr[FEATURES])[:, 1]))))
cmp_ = pd.DataFrame(cmp_).sort_values("cv_auc", ascending=False)
cmp_.to_csv(os.path.join(MODELS, "model_compare_dart.csv"), index=False)
print(cmp_.round(3).to_string(index=False))
BEST = cmp_.iloc[0]["model"]
best = CAND[BEST]().fit(tr[FEATURES], tr["y"])
p_tr, p_te = best.predict_proba(tr[FEATURES])[:, 1], best.predict_proba(te[FEATURES])[:, 1]
q40, q75 = np.quantile(p_tr, [0.4, 0.75])
te = te.assign(grade=np.where(p_te >= q75, "경계", np.where(p_te >= q40, "주의", "안전")))
lift = te.groupby("grade")["y"].agg(["size", "mean"]).reindex(["안전", "주의", "경계"])
final = CAND[BEST]().fit(data[FEATURES], data["y"])
p_all = final.predict_proba(data[FEATURES])[:, 1]
KNN = ["log_mcap", "ret_20d", "ret_120d", "vol_20d", "log_turnover", "drawdown_from_peak", "unlock_ratio", "moneyness"]
mu, sd = data[KNN].mean(), data[KNN].std()
joblib.dump(dict(model=final, model_name=BEST, features=FEATURES, q40=float(np.quantile(p_all, 0.4)), q75=float(np.quantile(p_all, 0.75)),
                 knn_feats=KNN, knn_mu=mu.to_dict(), knn_sd=sd.to_dict()), os.path.join(MODELS, "model_dart.joblib"))
metrics = dict(model_name=BEST, split_date=SPLIT, n_train=int(len(tr)), n_test=int(len(te)), base_rate=float(data["y"].mean()),
               auc_best=float(cmp_.iloc[0]["test_auc"]), auc_best_cv=float(cmp_.iloc[0]["cv_auc"]), auc_best_train=float(cmp_.iloc[0]["train_auc"]),
               model_compare=cmp_.to_dict(orient="records"), grade_lift={k: dict(n=int(v["size"]), big_drop_rate=float(v["mean"])) for k, v in lift.iterrows()},
               by_type=by_type, all_event_mean=float(real["CAR_m5_10"].mean()), all_placebo_mean=float(plc["CAR_m5_10"].mean()), all_welch_p=float(tt_all.pvalue),
               n_event=int(len(real)), n_placebo=int(len(plc)), period=f"{real['EventDate'].min():%Y-%m-%d} ~ {real['EventDate'].max():%Y-%m-%d}",
               features=FEATURES)
if "로지스틱" in BEST:
    metrics["coefs_std"] = dict(zip(FEATURES, map(float, final[-1].coef_[0])))
json.dump(metrics, open(os.path.join(MODELS, "metrics_dart.json"), "w"), ensure_ascii=False, indent=1)
print("선택:", BEST, "| 등급별 큰 하락:", lift["mean"].round(3).to_dict(), "| 전체 p:", round(tt_all.pvalue, 4))
