"""
공시에서 뽑은 보호예수 표(data_public/lockup_raw/*.json)로 차수별 실제 해제 물량을 계산해 이벤트 데이터에 붙인다

입력  data_public/lockup_raw/<종목코드>.json  (scripts/fetch_lockup_docs.py collect 결과)
출력  data/lockup_shares.csv                 종목별 · 해제 차수별 물량 (기관 의무보유확약 / 최대주주 등 보호예수)
      data/events.csv                        해제 이벤트에 아래 열을 추가
        inst_shares   기관 의무보유확약 해제 주식 수   (증권발행실적보고서 '의무보유확약기간별 배정현황')
        major_shares  최대주주·기존 주주 보호예수 해제 주식 수 (투자설명서 '매각제한·보호예수' 표, 읽힌 종목만)
        unlock_shares 위 두 값의 합 (해당 차수에 풀리는 공시상 물량)
        unlock_ratio  unlock_shares ÷ 상장주식수
        unlock_vol_days unlock_shares ÷ 해제 전 20거래일 평균 거래량 (물량이 평소 거래량의 며칠치인가)
        inst_ratio, major_ratio, main_holder (더 많이 풀리는 쪽)

사용법  python scripts/add_lockup_shares.py [lockup_raw 폴더 경로]
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data_public", "lockup_raw")
DATA = os.path.join(ROOT, "data")

NUM = re.compile(r"^-?\d{1,3}(?:,\d{3})+$|^-?\d+$")
INST_ROW = re.compile(r"^\s*(15\s*일|1\s*개월|3\s*개월|6\s*개월)\s*(이상)?\s*(확약)?\s*$")   # "6개월 확약" 또는 "6개월"
PERIOD_MONTHS = {"15일": 0.5, "1개월": 1, "3개월": 3, "6개월": 6}


def to_int(cell):
    c = cell.replace(" ", "").replace("주", "")
    return int(c.replace(",", "")) if NUM.match(c) else None


# ------------------------------------------------------------------ 1) 기관 의무보유확약
def parse_inst(tables):
    """'확약기간 | … | 합계 수량 | 합계 비중' 표에서 기간별 합계 수량을 읽는다.
       합계 수량은 행의 '끝에서 두 번째' 칸 (마지막 칸은 비중 %). 기간별 합이 '계' 행과 맞는지 검증한다."""
    best = None
    for t in tables:
        rows = t["rows"]
        got, total = {}, None
        for r in rows:
            if not r:
                continue
            head = r[0].replace(" ", "")
            m = INST_ROW.match(r[0])
            if m or head in ("계", "합계", "총계"):
                q = to_int(r[-2]) if len(r) >= 3 else None
                if q is None:                               # 양식이 다르면 행에서 가장 큰 정수
                    ints = [to_int(c) for c in r[1:]]
                    ints = [x for x in ints if x is not None]
                    q = max(ints) if ints else None
                if q is None:
                    continue
                if m:
                    got[PERIOD_MONTHS[re.sub(r"\s", "", m.group(1))]] = q
                else:
                    total = q
        if got:
            ok = total is not None and sum(got.values()) <= total * 1.001
            cand = dict(got=got, total=total, ok=ok)
            if best is None or (ok and not best["ok"]) or (ok == best["ok"] and sum(got.values()) > sum(best["got"].values())):
                best = cand
    return best


# ------------------------------------------------------------------ 2) 최대주주 등 보호예수 (투자설명서)
PER = [(r"(3\s*년|36\s*개월)", 36), (r"(2\s*년\s*6\s*개월|30\s*개월)", 30), (r"(2\s*년|24\s*개월)", 24),
       (r"(1\s*년\s*6\s*개월|18\s*개월)", 18), (r"(1\s*년|12\s*개월)", 12), (r"6\s*개월", 6), (r"3\s*개월", 3),
       (r"1\s*개월", 1), (r"15\s*일", 0.5)]


def period_of(text):
    for pat, m in PER:
        if re.search(pat, text):
            return m
    return None


PCT = re.compile(r"^-?\d+(\.\d+)?\s*%?$")


def share_pairs(row):
    """행에서 (주식수, 지분율) 짝을 순서대로 뽑는다. '-'는 0주. 병합 셀 때문에 앞쪽 칸 수가 달라도 끝쪽 짝은 같은 열이다."""
    out, i = [], 0
    while i < len(row) - 1:
        a, b = row[i].replace(" ", ""), row[i + 1].replace(" ", "")
        q = 0 if a == "-" else to_int(a)
        if q is not None and (b == "-" or ("." in b or "%" in b) and PCT.match(b.replace("%", ""))):
            out.append(q); i += 2
        else:
            i += 1
    return out


def parse_major(tables, list_stocks):
    """투자설명서 '상장 후 유통가능 물량' 표에서 매각제한(보호예수) 기간별 주식 수를 합한다.
       · 행마다 (주식수, 지분율) 짝 중 끝의 두 짝이 '매각제한물량'과 '유통가능물량' (순서는 머리행 글자 순서로 판단)
       · 합계·소계 행, 공모주식 행, 기간이 없는 행은 제외
       · 같은 표가 여러 번 나오므로 내용이 같은 표는 한 번만, 그중 '유통가능' 표를 우선하고 물량이 가장 큰 표 하나만 사용"""
    seen, best, best_key = set(), {}, (-1, 0)
    for t in tables:
        rows = t["rows"]
        if len(rows) < 3:
            continue
        hdr = " ".join(" ".join(r) for r in rows[:3])
        if not (re.search(r"매각\s*제한|보호\s*예수|의무\s*보유", hdr) and re.search(r"기간", hdr)):
            continue
        if re.search(r"확약기간|청약|배정|주식매수선택권|부여|행사가격|취득금액", hdr):
            continue                                        # 기관 확약표·공모 배정표·스톡옵션·주관사 의무인수 표 제외
        key = json.dumps(rows, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        h = hdr.replace(" ", "")
        i_lock = min([h.find(k) for k in ("매각제한물량", "매각제한주식", "보호예수물량", "보호예수주식", "의무보유물량") if k in h] or [-1])
        i_free = h.find("유통가능")
        lock_first = i_lock >= 0 and (i_free < 0 or i_lock < i_free)
        two_cols = i_lock >= 0 and i_free >= 0
        local = {}
        for r in rows[2:]:
            line = " ".join(r)
            if not r or re.search(r"합\s*계|소\s*계|총\s*계|공모주식|^\s*계\s", line):
                continue
            mo = period_of(" ".join(r[-3:]))                # 기간은 행 끝쪽 칸에 있음
            if mo is None:
                continue
            pr = share_pairs(r)
            if not pr:
                continue
            if two_cols and len(pr) >= 2:
                q = pr[-2] if lock_first else pr[-1]
            else:
                q = pr[-1]
            if q:
                local[mo] = local.get(mo, 0) + q
        tot = sum(local.values())
        if local and tot <= list_stocks * 1.01:
            k = (int("유통가능" in h), tot)
            if k > best_key:
                best, best_key = local, k
    return best


def main():
    files = sorted(glob.glob(os.path.join(RAW, "*.json")))
    if not files:
        sys.exit(f"{RAW} 에 json 파일이 없습니다.")
    out = []
    for f in files:
        j = json.load(open(f, encoding="utf-8"))
        ls = float(j.get("ListStocks") or 0) or np.inf
        rep = [d for d in j["docs"] if d["kind"] == "증권발행실적보고서"]
        pros = [d for d in j["docs"] if d["kind"] in ("투자설명서", "증권신고서")]
        inst = parse_inst(sum((d.get("tables", []) for d in rep), [])) if rep else None
        major = parse_major(sum((d.get("tables", []) for d in pros), []), ls) if pros else {}
        row = dict(Code=j["Code"], Name=j["Name"], ListStocks=j.get("ListStocks"),
                   inst_found=bool(inst), inst_check=bool(inst and inst["ok"]), major_found=bool(major))
        for mo in (0.5, 1, 3, 6):
            row[f"inst_{mo:g}m"] = (inst or {}).get("got", {}).get(mo, 0) if inst else np.nan
        for mo in (1, 3, 6, 12, 18, 24, 30, 36):
            row[f"major_{mo:g}m"] = major.get(mo, 0) if major else np.nan
        out.append(row)
    ls_df = pd.DataFrame(out)
    ls_df.to_csv(os.path.join(DATA, "lockup_shares.csv"), index=False, encoding="utf-8-sig")
    n = len(ls_df)
    print(f"종목 {n}개 · 기관 확약 표 읽힘 {ls_df.inst_found.sum()}개 (합계 검증 통과 {ls_df.inst_check.sum()}개) · "
          f"최대주주 등 보호예수 표 읽힘 {ls_df.major_found.sum()}개")

    # ---- 이벤트에 붙이기: 1·3·6개월 = 기관 확약 + 같은 기간 주주 보호예수, 12개월 = 1년 보호예수
    ev = pd.read_csv(os.path.join(DATA, "events.csv"), dtype={"Code": str})
    for c in ["inst_shares", "major_shares", "unlock_shares", "unlock_ratio", "unlock_vol_days", "inst_ratio", "major_ratio", "main_holder"]:
        if c in ev:
            ev = ev.drop(columns=c)
    m = ev.merge(ls_df, on="Code", how="left", suffixes=("", "_ls"))
    real = ~m["Placebo"].astype(bool)
    def pick(prefix, months):
        col = f"{prefix}_{months:g}m"
        return m[col] if col in m else np.nan
    inst = pd.Series(np.nan, index=m.index); major = pd.Series(np.nan, index=m.index)
    for mo in (1, 3, 6, 12):
        sel = real & (m["LockupMonths"] == mo)
        if mo in (1, 3, 6):
            inst[sel] = pick("inst", mo)[sel]
        else:
            inst[sel] = np.where(m.loc[sel, "inst_found"] == True, 0, np.nan)
        major[sel] = pick("major", mo)[sel]
    m["inst_shares"] = inst
    m["major_shares"] = major
    m["unlock_shares"] = inst.fillna(0) + major.fillna(0)
    m.loc[inst.isna() & major.isna(), "unlock_shares"] = np.nan
    base = m["stocks"].where(m["stocks"] > 0, m["ListStocks"])
    m["unlock_ratio"] = m["unlock_shares"] / base
    m["inst_ratio"] = m["inst_shares"] / base
    m["major_ratio"] = m["major_shares"] / base
    m["unlock_vol_days"] = m["unlock_shares"] / m["avg_volume_20d"].replace(0, np.nan)
    m["main_holder"] = np.where(m["unlock_shares"].isna(), None,
                                np.where(m["major_shares"].fillna(0) > m["inst_shares"].fillna(0), "기존 주주 보호예수", "기관 의무보유확약"))
    keep = list(ev.columns) + ["inst_shares", "major_shares", "unlock_shares", "unlock_ratio", "unlock_vol_days",
                               "inst_ratio", "major_ratio", "main_holder"]
    m[keep].to_csv(os.path.join(DATA, "events.csv"), index=False, encoding="utf-8-sig")
    r = m[real]
    print("차수별 물량이 붙은 해제 이벤트 비율:",
          r.groupby("LockupMonths")["unlock_shares"].apply(lambda s: f"{s.notna().mean():.0%}").to_dict())
    print("차수별 평균 해제 물량(상장주식 대비):",
          r.groupby("LockupMonths")["unlock_ratio"].mean().mul(100).round(2).astype(str).add("%").to_dict())


if __name__ == "__main__":
    main()
