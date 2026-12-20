"""
신규 상장 외 물량 이슈(CB 전환·BW 행사·제3자배정 유상증자 해제) 이벤트 스터디 데이터 만들기

입력
  - data_public/dart_events.csv : scripts/fetch_dart.py 결과 (OpenDART 주요사항보고서)
  - 시세: --public data_public (금융위원회 주식시세) 또는 --marcap DIR (KRX 공개 데이터셋)
출력
  - data/dart_events.csv   : 이벤트별 특성(해제 6거래일 전 기준)과 결과(초과수익률), 비교군 포함
  - data/dart_paths.parquet: 이벤트 전후 주가·누적 초과수익률 경로 (유사 사례 차트용)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dart", default="data_public/dart_events.csv")
ap.add_argument("--public")
ap.add_argument("--marcap")
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data")
FEAT_LAG, PRE, POST = 6, 20, 40
TYPE_CODE = {"CB 전환": "CB", "BW 행사": "BW", "유상증자 제3자배정": "PI"}

cols = ["Code", "Name", "Market", "Date", "Close", "Volume", "Amount", "ChangesRatio", "Marcap", "Stocks"]
if args.public:
    df = pd.read_parquet(os.path.join(args.public, "prices.parquet"))[cols]
else:
    files = [f for f in sorted(glob.glob(os.path.join(args.marcap, "marcap-20*.parquet"))) if int(f[-12:-8]) >= 2017]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
df["Code"] = df["Code"].astype(str).str.zfill(6)
df["Date"] = pd.to_datetime(df["Date"])
df = df[df["Market"].isin(["KOSPI", "KOSDAQ"])].dropna(subset=["Close", "Stocks"]).sort_values(["Code", "Date"]).reset_index(drop=True)
LAST_DATE = df["Date"].max()

ap_mkt = os.environ.get("MKT_INDEX", os.path.join(OUT, "market_index.csv"))
mkt = pd.read_csv(ap_mkt, index_col=0, parse_dates=True)

dart = pd.read_csv(os.path.join(ROOT, args.dart), dtype={"Code": str, "corp_code": str})
dart["Code"] = dart["Code"].astype(str).str.zfill(6)
dart["EventDate"] = pd.to_datetime(dart["EventDate"], errors="coerce")
dart["DecisionDate"] = pd.to_datetime(dart["DecisionDate"], errors="coerce")
dart = dart.dropna(subset=["EventDate"])
dart = dart[dart["EventType"].isin(TYPE_CODE) & dart["Code"].isin(df["Code"].unique())]
# 같은 종목·같은 종류·5일 이내 이벤트는 하나로 (회차가 다른 CB가 같은 날 전환 시작하는 경우 물량 합산)
dart = (dart.sort_values("EventDate").groupby(["Code", "EventType", pd.Grouper(key="EventDate", freq="7D")], as_index=False)
        .agg(Name=("Name", "first"), DecisionDate=("DecisionDate", "min"), Shares=("Shares", "sum"),
             RatioToTotal=("RatioToTotal", "sum"), ConvPrice=("ConvPrice", "min"), Method=("Method", "first"), n_issues=("rcept_no", "count")))
print("DART 이벤트", len(dart), dart["EventType"].value_counts().to_dict())

d = df[df["Code"].isin(dart["Code"].unique())].merge(mkt, left_on="Date", right_index=True, how="left")
d["mret"] = np.where(d["Market"] == "KOSPI", d["mkt_KOSPI"], d["mkt_KOSDAQ"])
d["ret"] = (d["ChangesRatio"] / 100).clip(-0.3, 0.3)
d["turn"] = d["Volume"] / d["Stocks"]
d["ar"] = d["ret"] - d["mret"]

events, paths = [], []
for code, g in d.groupby("Code"):
    g = g.reset_index(drop=True)
    g["Idx"] = (1 + g["ret"].fillna(0)).cumprod() * 100
    evc = dart[dart["Code"] == code]
    cands = [(r.EventDate, False, r) for r in evc.itertuples()]
    for r in evc.itertuples():  # 비교군: 이벤트 91일 전, 다른 이벤트와 45일 이상 떨어진 날
        t = r.EventDate - pd.Timedelta(days=91)
        if (evc["EventDate"] - t).abs().min() > pd.Timedelta(days=45):
            cands.append((t, True, r))
    for target, placebo, r in cands:
        if target > LAST_DATE + pd.DateOffset(months=13):
            continue
        idx = g.index[g["Date"] >= target]
        upcoming = len(idx) == 0
        if upcoming:
            if placebo:
                continue
            t0, fe, edate = len(g), len(g) - 1, target
        else:
            t0 = idx[0]; fe = t0 - FEAT_LAG; edate = g.loc[t0, "Date"]
            if (edate - target).days > 10:
                continue
        if fe < 130:
            continue
        hist = g.iloc[: fe + 1]
        last20 = hist.tail(20)
        px = hist["Close"].iloc[-1]
        avg_vol = last20["Volume"].mean()
        row = dict(
            Code=code, Name=r.Name, Market=hist["Market"].iloc[-1], EventType=r.EventType, Placebo=placebo,
            EventDate=edate, Upcoming=upcoming, FeatureDate=hist["Date"].iloc[-1], DecisionDate=r.DecisionDate,
            log_mcap=np.log10(hist["Marcap"].iloc[-1]), mcap_eok=hist["Marcap"].iloc[-1] / 1e8, kosdaq=int(hist["Market"].iloc[-1] == "KOSDAQ"),
            ret_20d=hist["Idx"].iloc[-1] / hist["Idx"].iloc[-21] - 1, ret_120d=hist["Idx"].iloc[-1] / hist["Idx"].iloc[-121] - 1,
            vol_20d=last20["ret"].std() * np.sqrt(252), turnover_20d=last20["turn"].mean(),
            drawdown_from_peak=hist["Idx"].iloc[-1] / hist["Idx"].tail(250).max() - 1,
            mkt_ret_20d=(1 + last20["mret"]).prod() - 1,
            avg_amount_eok_20d=last20["Amount"].mean() / 1e8, avg_volume_20d=avg_vol, stocks=hist["Stocks"].iloc[-1], price=px,
            unlock_ratio=min(float(r.RatioToTotal), 1.0) if pd.notna(r.RatioToTotal) and r.RatioToTotal > 0 else (r.Shares / hist["Stocks"].iloc[-1] if r.Shares else np.nan),
            unlock_vol_days=r.Shares / max(avg_vol, 1) if pd.notna(r.Shares) else np.nan,
            # 전환가 대비 현재 주가: 높을수록(주가 > 전환가) 전환해서 팔 유인이 큼
            moneyness=px / r.ConvPrice - 1 if pd.notna(r.ConvPrice) and r.ConvPrice > 0 else np.nan,
            n_issues=r.n_issues,
        )
        if not upcoming and t0 + 20 < len(g):
            ar = g["ar"]
            row.update(CAR_pre=ar.iloc[t0 - 5:t0].sum(), CAR_0_5=ar.iloc[t0:t0 + 6].sum(),
                       CAR_m5_10=ar.iloc[t0 - 5:t0 + 11].sum(), CAR_0_20=ar.iloc[t0:t0 + 21].sum(),
                       abn_volume=g["Volume"].iloc[t0:t0 + 6].mean() / max(g["Volume"].iloc[max(0, t0 - 30):t0 - 5].mean(), 1),
                       post_turnover=g["turn"].iloc[t0:t0 + 6].mean())
            if not placebo:
                lo, hi = max(0, t0 - PRE), min(len(g), t0 + POST + 1)
                base = g["Idx"].iloc[t0 - 1]
                car = g["ar"].iloc[lo:hi].fillna(0).cumsum()
                car = car - car.loc[t0 - 1]
                eid = f"{code}_{TYPE_CODE[r.EventType]}_{edate:%Y%m%d}"
                for i, (cl, c) in enumerate(zip(g["Idx"].iloc[lo:hi], car)):
                    paths.append((eid, lo + i - t0, cl / base * 100, c * 100))
        events.append(row)

ev = pd.DataFrame(events)
ev["EventId"] = (ev["Code"] + "_" + ev["EventType"].map(TYPE_CODE) + np.where(ev["Placebo"], "P", "") + "_"
                 + pd.to_datetime(ev["EventDate"]).dt.strftime("%Y%m%d"))
ev = ev.drop_duplicates("EventId")
ev.to_csv(os.path.join(OUT, "dart_events.csv"), index=False)
pd.DataFrame(paths, columns=["EventId", "t", "price_idx", "car_pct"]).drop_duplicates(["EventId", "t"]).to_parquet(os.path.join(OUT, "dart_paths.parquet"), index=False)
print("이벤트", int((~ev["Placebo"]).sum()), "비교군", int(ev["Placebo"].sum()), "완료", int(ev["CAR_0_20"].notna().sum()), "예정", int(ev["Upcoming"].sum()))
print(ev[~ev["Placebo"]].groupby("EventType")[["CAR_0_5", "CAR_m5_10", "CAR_0_20"]].mean().round(4))
