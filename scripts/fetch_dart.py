"""
OpenDART(금융감독원 전자공시) 주요사항보고서에서 '신규 상장 외' 물량 이슈를 수집합니다.

  - 유상증자 결정 (piicDecsn)      : 제3자배정 신주 → 보통 1년 보호예수 후 해제
  - 전환사채 발행결정 (cvbdIsDecsn) : 전환청구 시작일부터 전환 주식이 시장에 나올 수 있음
  - 신주인수권부사채 발행결정 (bdwtIsDecsn) : 행사 시작일부터 신주가 나올 수 있음

사용법 (인증키는 환경변수 DART_API_KEY):
  python scripts/fetch_dart.py test          # 응답 형식 확인 (호출 약 10회)
  python scripts/fetch_dart.py corp          # 회사 고유번호 목록 내려받기 (1회)
  python scripts/fetch_dart.py events        # 상장사 전체 공시 수집 → data_public/dart_events.csv
                                             # (회사당 3회 호출, 하루 한도 2만 회 → 끊기면 다시 실행하면 이어서)
"""
import io
import json
import os
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "raw_public", "dart")
OUT = os.path.join(ROOT, "data_public")
os.makedirs(RAW, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
BASE = "https://opendart.fss.or.kr/api/"
KEY = os.environ.get("DART_API_KEY", "").strip()
START = "20190101"

APIS = {
    "piicDecsn": "유상증자 결정",
    "cvbdIsDecsn": "전환사채 발행결정",
    "bdwtIsDecsn": "신주인수권부사채 발행결정",
}


class DartError(Exception):
    pass


class DartQuota(Exception):
    pass


def get(api, params, raw=False):
    if not KEY:
        sys.exit("환경변수 DART_API_KEY 에 OpenDART 인증키를 넣어 주세요.")
    for attempt in range(4):
        try:
            r = requests.get(BASE + api, params=dict(params, crtfc_key=KEY), timeout=60)
            break
        except requests.RequestException:
            time.sleep(3 + attempt * 5)
    else:
        raise DartError(f"네트워크 오류: {api}")
    time.sleep(0.12)
    if raw:
        return r.content
    j = r.json()
    st = str(j.get("status", "000"))
    if st == "013":  # 조회된 데이터 없음
        return []
    if st == "020":
        raise DartQuota("OpenDART 하루 호출 한도(2만 회)를 넘었습니다. 내일 다시 실행하면 이어서 받습니다.")
    if st in ("010", "011", "012", "901"):
        raise DartError(f"인증키 오류({st}): {j.get('message')}. 키를 다시 확인해 주세요.")
    if st != "000":
        raise DartError(f"{api} 오류 {st}: {j.get('message')}")
    return j.get("list", [])


def num(x):
    try:
        s = str(x).replace(",", "").strip()
        return float(s) if s not in ("", "-") else None
    except ValueError:
        return None


def dt(x):
    s = "".join(ch for ch in str(x) if ch.isdigit())
    if len(s) >= 8:
        try:
            return pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]}")
        except ValueError:
            return pd.NaT
    return pd.NaT


# ---------------------------------------------------------------- 회사 고유번호
def fetch_corp():
    content = get("corpCode.xml", {}, raw=True)
    if not content.startswith(b"PK"):
        raise DartError("회사 고유번호 파일을 받지 못했습니다: " + content[:200].decode("utf-8", "ignore"))
    xml = zipfile.ZipFile(io.BytesIO(content)).read("CORPCODE.xml")
    rows = [{c.tag: (c.text or "").strip() for c in el} for el in ET.fromstring(xml).iter("list")]
    df = pd.DataFrame(rows)
    df = df[df["stock_code"].str.len() == 6]
    df.to_csv(os.path.join(OUT, "dart_corp.csv"), index=False, encoding="utf-8-sig")
    print(f"[완료] 상장사 고유번호 {len(df):,}개 → data_public/dart_corp.csv")
    return df


# ---------------------------------------------------------------- 공시 → 물량 이슈
def to_events(api, items):
    out = []
    for it in items:
        rc = it.get("rcept_no", "")
        decided = dt(rc[:8])
        base = dict(corp_code=it.get("corp_code"), Name=it.get("corp_name"), rcept_no=rc, DecisionDate=decided, report=APIS[api])
        if api == "piicDecsn":
            method = str(it.get("ic_mthn", ""))
            shares = (num(it.get("nstk_ostk_cnt")) or 0) + (num(it.get("nstk_estk_cnt")) or 0)
            before = (num(it.get("bfic_tisstk_ostk")) or 0) + (num(it.get("bfic_tisstk_estk")) or 0)
            if "제3자" not in method:
                continue  # 주주배정·일반공모는 보호예수 대상이 아님
            out.append(dict(base, EventType="유상증자 제3자배정", Method=method, Shares=shares,
                            RatioToTotal=shares / before if before else None,
                            EventDate=decided + pd.DateOffset(months=13) if pd.notna(decided) else pd.NaT,
                            DateBasis="추정: 결정일 + 납입·상장 약 1개월 + 보호예수 1년"))
        elif api == "cvbdIsDecsn":
            out.append(dict(base, EventType="CB 전환", Method=str(it.get("bdis_mthn", "")), Shares=num(it.get("cvisstk_cnt")),
                            RatioToTotal=(num(it.get("cvisstk_tisstk_vs")) or 0) / 100 or None,
                            EventDate=dt(it.get("cvrqpd_bgd")), DateBasis="공시: 전환청구기간 시작일",
                            ConvPrice=num(it.get("cv_prc"))))
        elif api == "bdwtIsDecsn":
            out.append(dict(base, EventType="BW 행사", Method=str(it.get("bdis_mthn", "")), Shares=num(it.get("nstk_isstk_cnt")),
                            RatioToTotal=(num(it.get("nstk_isstk_tisstk_vs")) or 0) / 100 or None,
                            EventDate=dt(it.get("expd_bgd")), DateBasis="공시: 신주인수권 행사기간 시작일",
                            ConvPrice=num(it.get("ex_prc"))))
    return out


def fetch_company(corp_code):
    rows = []
    end = date.today().strftime("%Y%m%d")
    for api in APIS:
        rows += to_events(api, get(api + ".json", {"corp_code": corp_code, "bgn_de": START, "end_de": end}))
    return rows


def fetch_events():
    p_corp = os.path.join(OUT, "dart_corp.csv")
    corp = pd.read_csv(p_corp, dtype=str) if os.path.exists(p_corp) else fetch_corp()
    done_dir = os.path.join(RAW, "by_corp")
    os.makedirs(done_dir, exist_ok=True)
    todo = [c for c in corp["corp_code"] if not os.path.exists(os.path.join(done_dir, c + ".json"))]
    print(f"상장사 {len(corp):,}개 중 남은 {len(todo):,}개 수집 (회사당 3회 호출)")
    from concurrent.futures import ThreadPoolExecutor, as_completed
    workers = int(os.environ.get("DART_WORKERS", "6"))  # 동시에 6개 회사씩 조회 (속도 약 5배)

    def one(c):
        rows = fetch_company(c)
        tmp = os.path.join(done_dir, c + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, default=str)
        os.replace(tmp, os.path.join(done_dir, c + ".json"))  # 다 쓴 뒤에만 완료 처리

    n = 0
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(one, c): c for c in todo}
        try:
            for fu in as_completed(futs):
                try:
                    fu.result()
                except DartError as e:
                    print("  [건너뜀]", futs[fu], str(e)[:80])
                n += 1
                if n % 100 == 0:
                    print(f"  {n:,}/{len(todo):,}", flush=True)
        except DartQuota as e:
            print("\n[중단]", e)
            for f_ in futs:
                f_.cancel()
    merge_events(corp, done_dir)


def merge_events(corp, done_dir):
    rows = []
    for f in [x for x in os.listdir(done_dir) if x.endswith(".json")]:
        rows += json.load(open(os.path.join(done_dir, f), encoding="utf-8"))
    if not rows:
        print("수집된 이슈가 없습니다."); return
    df = pd.DataFrame(rows).merge(corp[["corp_code", "stock_code"]], on="corp_code", how="left").rename(columns={"stock_code": "Code"})
    df = df.dropna(subset=["EventDate"]).sort_values(["Code", "EventDate", "rcept_no"])
    # 정정 공시는 같은 이슈가 여러 번 나오므로 마지막(최신) 공시만 남김
    df = df.drop_duplicates(["corp_code", "EventType", "DecisionDate", "Shares"], keep="last")
    df = df.drop_duplicates(["corp_code", "EventType", "EventDate"], keep="last")
    df.to_csv(os.path.join(OUT, "dart_events.csv"), index=False, encoding="utf-8-sig")
    print(f"[완료] 물량 이슈 {len(df):,}건 (종목 {df['Code'].nunique():,}개) → data_public/dart_events.csv")
    print(df["EventType"].value_counts().to_string())


# ---------------------------------------------------------------- 테스트
def test():
    print("=== 1) 최근 3개월 주요사항보고서 검색 ===")
    end = date.today()
    items = get("list.json", {"bgn_de": (end - timedelta(days=89)).strftime("%Y%m%d"), "end_de": end.strftime("%Y%m%d"),
                              "pblntf_detail_ty": "B001", "page_count": 100})
    print(f"→ {len(items)}건 (첫 페이지)")
    picks = {}
    for kw, api in [("전환사채", "cvbdIsDecsn"), ("유상증자", "piicDecsn"), ("신주인수권부사채권발행결정", "bdwtIsDecsn")]:
        hit = next((x for x in items if kw in x.get("report_nm", "")), None)
        if hit:
            picks[api] = hit
            print(f"  {APIS[api]}: {hit['corp_name']} ({hit.get('stock_code') or '비상장'}) {hit['report_nm']} {hit['rcept_dt']}")
    for api, hit in picks.items():
        print(f"\n=== 2) {APIS[api]} 상세: {hit['corp_name']} ===")
        d = hit["rcept_dt"]
        res = get(api + ".json", {"corp_code": hit["corp_code"], "bgn_de": d, "end_de": d})
        print(json.dumps(res[:1], ensure_ascii=False, indent=1)[:1500])
        print("→ 변환 결과:", to_events(api, res[:1]))
    print("\n위 출력 전체를 복사해서 보내 주세요. (인증키는 출력되지 않습니다)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    try:
        if cmd == "test":
            test()
        elif cmd == "corp":
            fetch_corp()
        elif cmd == "events":
            fetch_events()
        else:
            print(__doc__)
    except (DartError, DartQuota) as e:
        print("\n[오류]", e)
