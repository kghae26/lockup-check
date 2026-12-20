"""
락업 체크 - 데이터 구축 스크립트

[기본] 공공데이터포털 API 데이터 (scripts/fetch_public_data.py 로 수집)
  python scripts/build_dataset.py --public data_public
    - prices.parquet        : 금융위원회_주식시세정보 (일별 전종목 시세)
    - ipo_info.csv          : 예탁결제원 주식상장정보·발행주식변동내역 (공모 상장 여부)
    - lockup_releases.csv   : 예탁결제원 의무보호예수 스냅샷에서 찾은 실제 해제일·해제 물량·해제 주체
    - lockup_snapshots.csv  : 기준일별 사유별 보호예수 잔량
[대체] KRX 시세 공개 데이터셋(FinanceData/marcap) 폴더
  python scripts/build_dataset.py --marcap /path/to/marcap/data

출력: data/ 폴더 (앱이 쓰는 가공 데이터. 원시 시세는 포함하지 않음)
  events.csv, event_paths.parquet, market_index.csv, ipo_list.csv, stock_names.csv,
  locked_now.csv (종목별 현재 보호예수 잔량·사유), META.txt
"""
import sys, glob, os, argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--public", help="fetch_public_data.py 결과 폴더 (data_public)")
ap.add_argument("--marcap", help="marcap parquet 폴더")
args = ap.parse_args()
if not args.public and not args.marcap:
    args.public = os.path.join(os.path.dirname(__file__), "..", "data_public")

OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)

LOCKUP_MONTHS = [1, 3, 6, 12]
PLACEBO_MONTHS = [2, 4, 5, 9]   # 해제가 없는 시점 (비교 기준, 위약 검정)
PRE, POST = 20, 40              # 경로 저장 구간 (거래일)
FEAT_LAG = 6                    # 특성은 해제일 6거래일 전 시점까지의 정보만 사용 (미래 정보 누설 방지)

# 보호예수 사유코드 → 해제 주체 그룹 (예탁결제원 사유코드표 기준)
HOLDER_GROUP = {
    **{c: "최대주주" for c in ["03", "04", "23", "31", "43", "46", "52"]},
    **{c: "기관투자자" for c in ["12", "21", "22", "44"]},
    **{c: "벤처금융" for c in ["11", "19", "20"]},
    **{c: "상장주선인" for c in ["09", "40", "47", "48", "50", "51"]},
}
GROUPS = ["최대주주", "기관투자자", "벤처금융", "상장주선인", "기타"]
GROUP_EN = {"최대주주": "major", "기관투자자": "inst", "벤처금융": "venture", "상장주선인": "arranger", "기타": "other"}

cols = ["Code", "Name", "Market", "Date", "Close", "Volume", "Amount", "ChangesRatio", "Marcap", "Stocks"]
if args.public:
    SRC = "public"
    df = pd.read_parquet(os.path.join(args.public, "prices.parquet"))[cols]
    df["Code"] = df["Code"].astype(str).str.zfill(6)
else:
    SRC = "marcap"
    files = [f for f in sorted(glob.glob(os.path.join(args.marcap, "marcap-20*.parquet"))) if int(f[-12:-8]) >= 2017]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
df["Date"] = pd.to_datetime(df["Date"])
df = df[df["Market"].isin(["KOSPI", "KOSDAQ", "KONEX"])].dropna(subset=["Close", "Stocks"])
df = df.sort_values(["Code", "Date"]).reset_index(drop=True)
FIRST_DATE, LAST_DATE = df["Date"].min(), df["Date"].max()
print("source", SRC, "rows", len(df), FIRST_DATE.date(), "~", LAST_DATE.date())

# ---------- 1) 시장 벤치마크 (시가총액 가중 수익률) ----------
m = df[df["Market"].isin(["KOSPI", "KOSDAQ"])].copy()
m["prev_cap"] = m.groupby("Code")["Marcap"].shift(1)
m["r"] = (m["ChangesRatio"] / 100).clip(-0.3, 0.3)
m = m.dropna(subset=["prev_cap"])
m["w"] = m["prev_cap"] * m["r"]
mkt = (m.groupby(["Date", "Market"])[["w", "prev_cap"]].sum().assign(v=lambda x: x["w"] / x["prev_cap"])["v"]
         .unstack("Market").sort_index())
mkt.columns = [f"mkt_{c}" for c in mkt.columns]
mkt.to_csv(os.path.join(OUT, "market_index.csv"))
trading_days = mkt.index
del m

# ---------- 2) 신규 상장 종목 ----------
first = df.groupby("Code").first()
konex_codes = set(df.loc[df["Market"] == "KONEX", "Code"])
cutoff = max(FIRST_DATE + pd.Timedelta(days=40), pd.Timestamp("2018-02-01"))
ipo = first[(first["Date"] >= cutoff) & first["Market"].isin(["KOSPI", "KOSDAQ"]) & (first.index.str[-1] == "0")
            & ~first["Name"].str.contains("스팩|리츠|SPAC|기업인수목적") & ~first.index.isin(konex_codes)].copy()
ipo = ipo.rename(columns={"Date": "ListDate"})[["Name", "Market", "ListDate", "Close", "Marcap", "Stocks"]]
ipo.columns = ["Name", "Market", "ListDate", "ListClose", "ListMarcap", "ListStocks"]
ipo.index.name = "Code"
ipo["ipo_verified"] = "미확인"

releases = snaps = None
if SRC == "public":
    p_info = os.path.join(args.public, "ipo_info.csv")
    if os.path.exists(p_info):
        info = pd.read_csv(p_info, dtype={"Code": str, "issucoCustno": str}).set_index("Code")
        info.index = info.index.str.zfill(6)
        if "is_ipo" in info:
            non_ipo = info.index[info["is_ipo"].astype(str) == "False"]
            ipo = ipo.drop([c for c in non_ipo if c in ipo.index])
            ipo.loc[ipo.index.isin(info.index[info["is_ipo"].astype(str) == "True"]), "ipo_verified"] = "공모 상장 확인"
            print("예탁원 발행사유로 제외한 비공모 상장:", len(non_ipo))
        if "apliDt" in info:
            ld = pd.to_datetime(info["apliDt"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
            ok = ld.dropna()
            ipo.loc[ipo.index.intersection(ok.index), "ListDate"] = ok[ipo.index.intersection(ok.index)]
    p_rel = os.path.join(args.public, "lockup_releases.csv")
    if os.path.exists(p_rel) and os.path.getsize(p_rel) > 10:
        releases = pd.read_csv(p_rel, dtype={"Code": str, "ReasonCode": str}, parse_dates=["ReleaseDate"])
        releases["Code"] = releases["Code"].str.zfill(6)
        releases["ReasonCode"] = releases["ReasonCode"].str.zfill(2)
        releases["Group"] = releases["ReasonCode"].map(HOLDER_GROUP).fillna("기타")
    p_snap = os.path.join(args.public, "lockup_snapshots.csv")
    if os.path.exists(p_snap) and os.path.getsize(p_snap) > 10:
        snaps = pd.read_csv(p_snap, dtype={"Code": str, "ReasonCode": str}, parse_dates=["SnapshotDate"])
        snaps["Code"] = snaps["Code"].str.zfill(6)
        snaps["ReasonCode"] = snaps["ReasonCode"].str.zfill(2)
        snaps["Group"] = snaps["ReasonCode"].map(HOLDER_GROUP).fillna("기타")
ipo.to_csv(os.path.join(OUT, "ipo_list.csv"))
HAS_KSD = releases is not None and snaps is not None
print("IPOs", len(ipo), "| 예탁원 보호예수 데이터:", "있음" if HAS_KSD else "없음 (표준 의무보유기간으로 해제일 추정)")


def locked_before(code, when, stocks):
    """when 시점에 알 수 있는 가장 최근 스냅샷 기준 그룹별 보호예수 잔량 비율"""
    s = snaps[(snaps["Code"] == code) & (snaps["SnapshotDate"] <= when)]
    out = {f"locked_{GROUP_EN[g]}": 0.0 for g in GROUPS}
    if s.empty or not stocks:
        return {k: np.nan for k in out} | {"locked_total": np.nan}
    s = s[s["SnapshotDate"] == s["SnapshotDate"].max()]
    for g, q in s.groupby("Group")["LockedQty"].sum().items():
        out[f"locked_{GROUP_EN[g]}"] = q / stocks
    out["locked_total"] = sum(out.values())
    return out


# ---------- 3) 이벤트 생성 ----------
d = df[df["Code"].isin(ipo.index)].copy()
d = d.merge(mkt, left_on="Date", right_index=True, how="left")
d["mret"] = np.where(d["Market"] == "KOSPI", d["mkt_KOSPI"], d["mkt_KOSDAQ"])
d["ret"] = (d["ChangesRatio"] / 100).clip(-0.3, 0.3)
d["turn"] = d["Volume"] / d["Stocks"]
d["ar"] = d["ret"] - d["mret"]

events, paths = [], []
for code, g in d.groupby("Code"):
    g = g.reset_index(drop=True)
    info = ipo.loc[code]
    g.loc[0, ["ret", "ar"]] = np.nan                      # 상장일 등락률(기준가 대비)은 제외
    g["Close"] = (1 + g["ret"].fillna(0)).cumprod() * 100  # 액면분할 영향 없는 수정주가 지수

    # 이벤트 후보: (기준일, 해제차수(개월), 비교군 여부, 실제 해제 정보)
    cands = []
    rel_c = releases[releases["Code"] == code] if HAS_KSD else None
    if HAS_KSD and rel_c is not None and len(rel_c):
        for rd, rg in rel_c.groupby("ReleaseDate"):
            mth = max(1, int(round((rd - info["ListDate"]).days / 30.44)))
            by_g = rg.groupby("Group")["ReleasedQty"].sum()
            cands.append((rd, mth, False, dict(
                actual=True, released_qty=rg["ReleasedQty"].sum(), main_holder=by_g.idxmax(),
                released_groups=",".join(by_g.index))))
    elif not HAS_KSD:
        for mth in LOCKUP_MONTHS:
            cands.append((info["ListDate"] + pd.DateOffset(months=mth), mth, False, dict(actual=False)))
    for mth in PLACEBO_MONTHS:  # 비교군: 실제 해제가 없는 시점
        t = info["ListDate"] + pd.DateOffset(months=mth)
        if HAS_KSD and rel_c is not None and len(rel_c) and (rel_c["ReleaseDate"] - t).abs().min() <= pd.Timedelta(days=14):
            continue
        cands.append((t, mth, True, dict(actual=False)))
    # 앞으로의 해제 예정 (데이터 마지막일 이후): 표준 의무보유기간 기준
    for mth in LOCKUP_MONTHS:
        t = info["ListDate"] + pd.DateOffset(months=mth)
        if t > LAST_DATE and not any((not c[2]) and abs((c[0] - t).days) <= 14 for c in cands):
            cands.append((t, mth, False, dict(actual=False)))

    for target, mth, placebo, extra in cands:
        if target > LAST_DATE + pd.DateOffset(months=13):
            continue
        idx = g.index[g["Date"] >= target]
        upcoming = len(idx) == 0
        if upcoming:
            if placebo or target <= LAST_DATE:
                continue
            t0, fe, edate = len(g), len(g) - 1, target
        else:
            t0 = idx[0]; fe = t0 - FEAT_LAG; edate = g.loc[t0, "Date"]
            if (edate - target).days > 10:
                continue
        if fe < 10:
            continue
        hist = g.iloc[: fe + 1]
        last20 = hist.tail(20)
        stocks = hist["Stocks"].iloc[-1]
        row = dict(
            Code=code, Name=info["Name"], Market=info["Market"], ListDate=info["ListDate"],
            LockupMonths=mth, Placebo=placebo, EventDate=edate, Upcoming=upcoming, FeatureDate=hist["Date"].iloc[-1],
            log_mcap=np.log10(hist["Marcap"].iloc[-1]), mcap_eok=hist["Marcap"].iloc[-1] / 1e8,
            kosdaq=int(info["Market"] == "KOSDAQ"),
            runup_since_list=hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1,
            ret_20d=hist["Close"].iloc[-1] / hist["Close"].iloc[max(0, len(hist) - 21)] - 1,
            vol_20d=last20["ret"].std() * np.sqrt(252), turnover_20d=last20["turn"].mean(),
            drawdown_from_peak=hist["Close"].iloc[-1] / hist["Close"].max() - 1,
            mkt_ret_20d=(1 + last20["mret"]).prod() - 1,
            avg_amount_eok_20d=last20["Amount"].mean() / 1e8, avg_volume_20d=last20["Volume"].mean(),
            stocks=stocks, last_close=hist["Close"].iloc[-1], actual_release=extra.get("actual", False),
        )
        if HAS_KSD:
            row.update(locked_before(code, hist["Date"].iloc[-1], stocks))
            if upcoming and row.get("locked_total") == 0:
                continue  # 예탁원 기준 더 이상 묶여 있는 물량이 없으면 해제 예정 이벤트로 보지 않음
            if extra.get("actual"):
                row.update(unlock_ratio=extra["released_qty"] / stocks, main_holder=extra["main_holder"],
                           released_groups=extra["released_groups"],
                           unlock_vol_days=extra["released_qty"] / max(row["avg_volume_20d"], 1))
        if not upcoming and t0 + 20 < len(g):
            ar = g["ar"]
            row.update(
                CAR_pre=ar.iloc[t0 - 5:t0].sum(), CAR_0_5=ar.iloc[t0:t0 + 6].sum(),
                CAR_m5_10=ar.iloc[t0 - 5:t0 + 11].sum(), CAR_0_20=ar.iloc[t0:t0 + 21].sum(),
                abn_volume=g["Volume"].iloc[t0:t0 + 6].mean() / max(g["Volume"].iloc[max(0, t0 - 30):t0 - 5].mean(), 1),
                post_turnover=g["turn"].iloc[t0:t0 + 6].mean(),
                excess_turnover=(g["turn"].iloc[t0:t0 + 6].mean() - g["turn"].iloc[max(0, t0 - 30):t0 - 5].mean()))
            if not placebo:
                lo, hi = max(0, t0 - PRE), min(len(g), t0 + POST + 1)
                base = g["Close"].iloc[t0 - 1]
                car = g["ar"].iloc[lo:hi].fillna(0).cumsum()
                car = car - car.loc[t0 - 1]
                eid = f"{code}_{mth}M_{edate:%Y%m%d}"
                for i, (cl, c) in enumerate(zip(g["Close"].iloc[lo:hi], car)):
                    paths.append((eid, lo + i - t0, cl / base * 100, c * 100))
        events.append(row)

ev = pd.DataFrame(events)
ev["EventId"] = ev["Code"] + "_" + ev["LockupMonths"].astype(str) + "M_" + pd.to_datetime(ev["EventDate"]).dt.strftime("%Y%m%d")
ev.to_csv(os.path.join(OUT, "events.csv"), index=False)
pd.DataFrame(paths, columns=["EventId", "t", "price_idx", "car_pct"]).to_parquet(os.path.join(OUT, "event_paths.parquet"), index=False)
print("events", len(ev), "completed", ev["CAR_0_20"].notna().sum(), "upcoming", ev["Upcoming"].sum(),
      "actual releases", int(ev["actual_release"].sum()))

# ---------- 4) 종목별 현재 보호예수 잔량 (앱 표시용) ----------
if HAS_KSD:
    last = snaps.groupby("Code")["SnapshotDate"].transform("max")
    now = snaps[snaps["SnapshotDate"] == last].groupby(["Code", "SnapshotDate", "Group"], as_index=False)["LockedQty"].sum()
    now.to_csv(os.path.join(OUT, "locked_now.csv"), index=False)

# ---------- 5) 검색용 종목 목록 (이름·시장만) ----------
latest = df[(df["Date"] == LAST_DATE) & df["Market"].isin(["KOSPI", "KOSDAQ"])]
latest[["Code", "Name", "Market"]].to_csv(os.path.join(OUT, "stock_names.csv"), index=False)
with open(os.path.join(OUT, "META.txt"), "w") as f:
    f.write(f"data_last_date={LAST_DATE.date()}\ndata_first_date={FIRST_DATE.date()}\nsource={SRC}\nksd_lockup={'yes' if HAS_KSD else 'no'}\n")
print("done")
