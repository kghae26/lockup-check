"""락업 체크 - 데이터 로딩, 리스크 등급, 유사 사례, 설명, 물량 소화 계산"""
import os, json
from datetime import date
import numpy as np
import pandas as pd
import joblib

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")

LOCKUP_LABEL = {
    1: "1개월 (기관 의무확약 해제)",
    3: "3개월 (기관 의무확약 해제)",
    6: "6개월 (최대주주·기관 의무보유 해제)",
    12: "12개월 (최대주주 등 장기 의무보유 해제)",
}
FEATURE_KO = {
    "log_mcap": "시가총액 규모",
    "kosdaq": "코스닥 상장 여부",
    "LockupMonths": "해제 차수(상장 후 경과 개월)",
    "runup_since_list": "상장 후 누적 상승률",
    "ret_20d": "최근 20일 수익률",
    "vol_20d": "주가 출렁임(최근 20일)",
    "log_turnover": "거래 활발도(최근 20일)",
    "drawdown_from_peak": "상장 후 고점 대비 하락폭",
    "mkt_ret_20d": "시장 분위기(최근 20일 지수 수익률)",
    "locked_total": "보호예수로 묶여 있는 물량 비율",
    "locked_major": "최대주주 보호예수 물량 비율",
    "locked_inst": "기관투자자 보호예수 물량 비율",
    "locked_venture": "벤처금융 보호예수 물량 비율",
    "ret_120d": "최근 6개월 수익률",
    "unlock_ratio": "발행주식 대비 풀리는 물량",
    "log_unlock_days": "풀리는 물량 ÷ 평소 거래량",
    "moneyness": "전환가 대비 현재 주가",
    "is_cb": "이슈 종류: CB 전환",
    "is_bw": "이슈 종류: BW 행사",
    "is_pi": "이슈 종류: 제3자배정 유상증자",
}
DART_TYPES = ["CB 전환", "BW 행사", "유상증자 제3자배정"]


def prep_dart(ev):
    ev = ev.copy()
    ev["log_turnover"] = np.log10(ev["turnover_20d"].clip(lower=1e-5))
    ev["log_unlock_days"] = np.log10(ev["unlock_vol_days"].clip(lower=0.01, upper=1000))
    ev["moneyness"] = ev["moneyness"].clip(-0.9, 5)
    for t, c in [("CB 전환", "is_cb"), ("BW 행사", "is_bw"), ("유상증자 제3자배정", "is_pi")]:
        ev[c] = (ev["EventType"] == t).astype(int)
    ev["Source"] = "공시"
    ev["LockupMonths"] = np.nan
    return ev
GRADE_COLOR = {"안전": "#2E9E5B", "주의": "#F2A93B", "경계": "#D9483B"}
GRADE_EMOJI = {"안전": "🟢", "주의": "🟡", "경계": "🔴"}
DISCLAIMER = ("본 서비스는 투자 권유가 아닌 정보 제공을 목적으로 합니다. 과거 사례와 통계에 기반한 참고 정보이며, "
              "투자 판단과 그 결과에 대한 책임은 투자자 본인에게 있습니다.")


def lockup_label(m):
    return LOCKUP_LABEL.get(int(m), f"{int(m)}개월 (의무보유 해제)")


def load_all():
    ev = pd.read_csv(os.path.join(DATA, "events.csv"), parse_dates=["EventDate", "ListDate", "FeatureDate"],
                     dtype={"Code": str})
    ev["log_turnover"] = np.log10(ev["turnover_20d"].clip(lower=1e-5))
    paths = pd.read_parquet(os.path.join(DATA, "event_paths.parquet"))
    lp = os.path.join(DATA, "locked_now.csv")
    locked = pd.read_csv(lp, dtype={"Code": str}) if os.path.exists(lp) else None
    names = pd.read_csv(os.path.join(DATA, "stock_names.csv"), dtype={"Code": str})
    es = pd.read_csv(os.path.join(DATA, "event_study.csv"))
    cond = pd.read_csv(os.path.join(DATA, "condition_effects.csv"))
    metrics = json.load(open(os.path.join(MODELS, "metrics.json"), encoding="utf-8"))
    bundle = joblib.load(os.path.join(MODELS, "model.joblib"))
    meta = dict(l.strip().split("=") for l in open(os.path.join(DATA, "META.txt")) if "=" in l)
    out = dict(ev=ev, paths=paths, locked=locked, names=names, es=es, cond=cond, metrics=metrics, bundle=bundle, meta=meta,
               dev=None, dbundle=None, dmetrics=None, dcond=None)
    dp = os.path.join(DATA, "dart_events.csv")
    if os.path.exists(dp) and os.path.exists(os.path.join(MODELS, "model_dart.joblib")):
        dev = prep_dart(pd.read_csv(dp, parse_dates=["EventDate", "FeatureDate", "DecisionDate"], dtype={"Code": str}))
        out.update(dev=dev, dbundle=joblib.load(os.path.join(MODELS, "model_dart.joblib")),
                   dmetrics=json.load(open(os.path.join(MODELS, "metrics_dart.json"), encoding="utf-8")),
                   dcond=pd.read_csv(os.path.join(DATA, "dart_condition_effects.csv")))
        out["paths"] = pd.concat([paths, pd.read_parquet(os.path.join(DATA, "dart_paths.parquet"))], ignore_index=True)
    return out


def grade_of(p, bundle):
    if p >= bundle["q75"]:
        return "경계"
    if p >= bundle["q40"]:
        return "주의"
    return "안전"


def score_events(ev, bundle):
    """모든 이벤트에 위험 점수와 신호등 등급을 부여"""
    X = ev[bundle["features"]]
    ok = X.notna().all(axis=1)
    ev = ev.copy()
    ev["risk_score"] = np.nan
    ev.loc[ok, "risk_score"] = bundle["model"].predict_proba(X[ok])[:, 1]
    ev["grade"] = ev["risk_score"].apply(lambda p: grade_of(p, bundle) if pd.notna(p) else "정보 부족")
    return ev


def upcoming(ev, today=None):
    today = pd.Timestamp(today or date.today())
    up = ev[ev["Upcoming"]].copy()
    up["D"] = (up["EventDate"] - today).dt.days
    return up.sort_values("EventDate")


def similar_cases(event_row, ev_done, bundle, k=10):
    """조건이 비슷한 과거 해제 사례 k개 (같은 해제 차수 우선, 표준화 거리 기준)"""
    feats = [f for f in bundle["knn_feats"] if pd.notna(pd.to_numeric(event_row.get(f, np.nan), errors="coerce"))]  # 값이 없는 변수(예: 전환가 미입력)는 거리 계산에서 제외
    mu, sd = pd.Series(bundle["knn_mu"])[feats], pd.Series(bundle["knn_sd"])[feats]
    pool = ev_done[(~ev_done["Placebo"]) & ev_done["CAR_m5_10"].notna()].dropna(subset=feats)
    pool = pool[pool["Code"] != event_row["Code"]]
    if event_row.get("Source") == "공시" and "EventType" in pool:
        same = pool[pool["EventType"] == event_row.get("EventType")]
    else:
        same = pool[pool["LockupMonths"] == event_row["LockupMonths"]]
    if len(same) >= k * 3:
        pool = same
    x = ((event_row[feats].astype(float) - mu) / sd).values
    Z = ((pool[feats] - mu) / sd).values
    dist = np.sqrt(((Z - x) ** 2).sum(axis=1))
    out = pool.assign(distance=dist).nsmallest(k, "distance")
    out["similarity"] = 100 / (1 + out["distance"])
    return out


def explain(event_row, bundle):
    """등급 점수(로그오즈)에 대한 변수별 기여도.
    - 로지스틱 회귀: 계수 × 표준화된 값 (모델 그 자체가 설명이므로 정확한 분해)
    - 트리 모델: SHAP TreeExplainer
    실패 시 (None, None)"""
    try:
        feats = bundle["features"]
        X = event_row[feats].astype(float).to_frame().T
        model = bundle["model"]
        if hasattr(model, "steps") and hasattr(model[-1], "coef_"):
            z = model[:-1].transform(X)[0]
            contrib = model[-1].coef_[0] * z
            base = float(model[-1].intercept_[0])
        else:
            import shap
            explainer = shap.TreeExplainer(model[-1] if hasattr(model, "steps") else model)
            Xt = model[:-1].transform(X) if hasattr(model, "steps") else X
            contrib = np.asarray(explainer.shap_values(Xt))
            contrib = contrib[..., 1][0] if contrib.ndim == 3 else contrib[0]
            base = float(np.ravel(explainer.expected_value)[-1])
        df = pd.DataFrame({"feature": feats, "value": X.iloc[0].values, "shap": contrib})
        df["name"] = df["feature"].map(FEATURE_KO)
        return df.sort_values("shap", key=abs, ascending=False), base
    except Exception:
        return None, None


def reason_sentence(feature, value, shap_val):
    up = shap_val > 0
    direction = "위험을 높이는" if up else "위험을 낮추는"
    if feature == "log_mcap":
        txt = f"시가총액 약 {10 ** value / 1e8:,.0f}억 원"
    elif feature == "kosdaq":
        txt = "코스닥 상장 종목" if value >= 0.5 else "코스피 상장 종목"
    elif feature == "LockupMonths":
        txt = f"상장 {int(value)}개월 차 해제 물량"
    elif feature == "runup_since_list":
        txt = f"상장 후 주가 {value * 100:+.0f}%"
    elif feature == "ret_20d":
        txt = f"최근 20일 주가 {value * 100:+.1f}%"
    elif feature == "vol_20d":
        txt = f"연간 기준 출렁임 {value * 100:.0f}%"
    elif feature == "log_turnover":
        txt = f"하루 평균 상장주식의 {10 ** value * 100:.2f}% 거래"
    elif feature == "drawdown_from_peak":
        txt = f"고점 대비 {value * 100:.0f}%"
    elif feature.startswith("locked_"):
        txt = f"상장주식의 {value * 100:.1f}%" if pd.notna(value) else "정보 없음"
    elif feature == "ret_120d":
        txt = f"최근 6개월 주가 {value * 100:+.0f}%"
    elif feature == "unlock_ratio":
        txt = f"발행주식의 {value * 100:.1f}%" if pd.notna(value) else "정보 없음"
    elif feature == "log_unlock_days":
        txt = f"평소 거래량의 {10 ** value:,.1f}일치" if pd.notna(value) else "정보 없음"
    elif feature == "moneyness":
        txt = (f"주가가 전환·행사가보다 {value * 100:+.0f}%" if pd.notna(value) else "전환가 정보 없음")
    elif feature.startswith("is_"):
        txt = "해당" if value >= 0.5 else "해당 없음"
    elif feature == "mkt_ret_20d":
        txt = f"시장 지수 최근 20일 {value * 100:+.1f}%"
    else:
        txt = f"{value:.2f}"
    return f"{FEATURE_KO.get(feature, feature)}: {txt} → {direction} 요인"


def digestion(event_row, ev_done, unlock_ratio):
    """해제 물량 소화 일수: 해제 주식수 ÷ (과거 유사 규모 종목의 해제 직후 일평균 거래량)"""
    pool = ev_done[(~ev_done["Placebo"]) & ev_done["post_turnover"].notna()]
    pool = pool[(pool["log_mcap"] - event_row["log_mcap"]).abs() < 0.3]
    q = pool["post_turnover"].quantile([0.25, 0.5, 0.75]).values  # 일평균 회전율
    shares = unlock_ratio * event_row["stocks"]
    days = {lbl: shares / (t * event_row["stocks"]) if t > 0 else np.nan for lbl, t in zip(["보수적(거래 적음)", "중간", "낙관적(거래 많음)"], q)}
    vol_days = shares / max(event_row["avg_volume_20d"], 1)
    days["현재 거래량 유지 시"] = vol_days
    return days, vol_days, len(pool)


def fmt_eok(x):
    if x >= 10000:
        return f"{x / 10000:,.1f}조 원"
    return f"{x:,.0f}억 원"


def dday_str(d):
    d = int(d)
    return "D-Day" if d == 0 else (f"D-{d}" if d > 0 else f"D+{-d}")
