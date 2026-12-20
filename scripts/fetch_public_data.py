"""
락업 체크 - 공공데이터포털 API 수집기

사용 API (모두 공공데이터포털 data.go.kr, 인증키 1개로 사용)
  1) 금융위원회_주식시세정보            getStockPriceInfo_V2              일별 전종목 시세
  2) 한국예탁결제원_주식정보서비스       getStkListInfoN1                  주식상장정보 (상장일·상장구분)
                                        getSafeDpDutyDepoRgtStatusN1      의무보호(보유) 사유별 현황
  3) 한국예탁결제원_기업정보서비스       getIssucoStkQtyChgList            발행주식변동내역 (공모/분할 구분)
                                        (발행회사번호 조회 기능)          단축코드 → 발행회사번호

사용법 (Windows 명령 프롬프트 기준)
  set DATA_GO_KR_KEY=마이페이지의_일반_인증키(Decoding)
  python scripts/fetch_public_data.py test 005930   ← 먼저 실행해서 각 API 응답을 확인
  python scripts/fetch_public_data.py prices        ← 일별 시세 (거래일당 1회, 약 1,600회)
  python scripts/fetch_public_data.py ipo           ← 신규 상장 종목 상장정보·발행사유
  python scripts/fetch_public_data.py lockup        ← 보호예수 스냅샷 → 실제 해제일·해제 물량
  python scripts/fetch_public_data.py all

  · 모든 응답은 raw_public/cache 에 저장되므로 중간에 끊기거나 일일 호출 한도에 걸려도
    같은 명령을 다시 실행하면 이어서 진행합니다.
  · 결과: data_public/prices.parquet, ipo_info.csv, lockup_snapshots.csv, lockup_releases.csv
  · 금융위원회 시세 데이터는 제3자 재배포가 금지되어 있습니다. raw_public/, data_public/ 폴더는
    깃허브에 올리지 마세요(.gitignore 처리됨). 앱에는 가공된 분석 결과만 들어갑니다.
"""
import os, sys, json, time, hashlib, glob
from datetime import date, datetime, timedelta
import xml.etree.ElementTree as ET
import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "raw_public", "cache")
OUT = os.path.join(ROOT, "data_public")
CONFIG_PATH = os.path.join(ROOT, "api_config.json")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 설정
# 예탁결제원 서비스의 End Point 주소는 공공데이터포털 > 마이페이지 > 활용신청 상세 화면에 나옵니다.
# 처음 실행하면 api_config.json 이 만들어지니, 그 파일에 주소를 붙여 넣으세요.
DEFAULT_CONFIG = {
    "fsc_price_url": "https://apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V3/getStockPriceInfo_V3",
    "ksd_stock_endpoint": "",       # 예) https://apis.data.go.kr/XXXXXXX/GetStocInfoService  (주식정보서비스 End Point)
    "ksd_corp_endpoint": "",        # 예) https://apis.data.go.kr/XXXXXXX/GetCorpInfoService  (기업정보서비스 End Point)
    "corp_lookup_op": "",           # 기업정보서비스에서 '단축코드(종목코드)로 발행회사번호를 찾는' 기능의 영문명
    "corp_lookup_param": "shortIsin",  # 그 기능의 입력 변수명 (명세서 확인)
    "safedp_tp_style": "",          # 의무보호 조회의 상장구분코드 형식: "2"(11/12) 또는 "3"(110/120). 비우면 자동 판별
    "price_start": "2019-12-01",
    "sleep_sec": 0.05,
}


def load_config():
    if not os.path.exists(CONFIG_PATH):
        json.dump(DEFAULT_CONFIG, open(CONFIG_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[안내] {CONFIG_PATH} 를 만들었습니다. 예탁결제원 End Point 주소를 채워 주세요.")
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(json.load(open(CONFIG_PATH, encoding="utf-8")))
    return cfg


CFG = load_config()
KEY = os.environ.get("DATA_GO_KR_KEY", "").strip()
if "%" in KEY:  # Encoding 키를 넣은 경우 Decoding 형태로 변환 (이중 인코딩 방지)
    from urllib.parse import unquote
    KEY = unquote(KEY)


class QuotaExceeded(Exception):
    pass


class ApiError(Exception):
    pass


# ---------------------------------------------------------------- 공통 호출
def _parse(text):
    """XML/JSON 응답을 (header, items, totalCount) 로 변환"""
    text = text.strip()
    for msg in ["API token quota exceeded", "LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS"]:
        if msg in text:
            raise QuotaExceeded(msg)
    if "SERVICE_KEY_IS_NOT_REGISTERED" in text or "SERVICE_ACCESS_DENIED" in text:
        raise ApiError("인증키가 등록되지 않았거나 이 API 활용신청이 승인되지 않았습니다. "
                       "① 활용신청 승인 후 1~2시간 기다리기 ② 일반 인증키(Decoding) 사용 ③ 해당 API 활용신청 여부를 확인하세요.")
    if text.startswith("{"):
        j = json.loads(text)
        if "OpenAPI_ServiceResponse" in j:
            h = j["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
            raise ApiError(f"{h.get('errMsg', '')} {h.get('returnAuthMsg', '')}")
        r = j.get("response", j)
        header = r.get("header", {})
        body = r.get("body", {}) or {}
        items = body.get("items", []) or []
        if isinstance(items, dict):
            items = items.get("item", [])
        if isinstance(items, dict):
            items = [items]
        return header, items, int(body.get("totalCount", len(items)) or 0)
    root = ET.fromstring(text)
    header = {c.tag: (c.text or "") for c in (root.find("header") if root.find("header") is not None else [])}
    if not header:  # 공공데이터포털 게이트웨이 오류 형식
        err = root.findtext(".//returnAuthMsg") or root.findtext(".//errMsg")
        if err:
            if "LIMITED" in err:
                raise QuotaExceeded(err)
            raise ApiError(err)
    items = [{c.tag: (c.text or "").strip() for c in it} for it in root.iter("item")]
    tc = root.findtext(".//totalCount")
    return header, items, int(tc) if tc and tc.strip().isdigit() else len(items)


KEY_MODE = [None]  # 인증키 전달 방식 (처음 성공한 방식을 기억)


def _get(url, p):
    """인증키를 ① params ② URL에 그대로 ③ URL에 인코딩해서 붙이는 방식 중 되는 것을 사용"""
    from urllib.parse import quote, urlencode
    modes = [KEY_MODE[0]] if KEY_MODE[0] else ["params", "raw", "quoted"]
    text = ""
    for mode in modes:
        if mode == "params":
            text = requests.get(url, params=dict(p, serviceKey=KEY), timeout=40).text
        else:
            k = KEY if mode == "raw" else quote(KEY, safe="")
            text = requests.get(f"{url}?serviceKey={k}&{urlencode(p)}", timeout=40).text
        if "SERVICE_KEY_IS_NOT_REGISTERED" not in text:
            KEY_MODE[0] = mode
            return text
    return text


def call(url, params, use_cache=True, save=True):
    if not KEY:
        sys.exit("환경변수 DATA_GO_KR_KEY 에 인증키를 넣어 주세요.")
    p = dict(params)
    h = hashlib.sha1((url + json.dumps(p, sort_keys=True)).encode()).hexdigest()
    path = os.path.join(CACHE, h + ".txt")
    if use_cache and os.path.exists(path):
        text = open(path, encoding="utf-8").read()
    else:
        for attempt in range(4):
            try:
                text = _get(url, p)
                if "rate limit" in text.lower():
                    time.sleep(2 + attempt * 3); continue
                break
            except requests.RequestException:
                time.sleep(3 + attempt * 5)
        else:
            raise ApiError(f"네트워크 오류: {url}")
        time.sleep(CFG["sleep_sec"])
    header, items, total = _parse(text)
    code = str(header.get("resultCode", "00"))
    if code not in ("00", "0", "000", "") and not items:
        raise ApiError(f"{url} 결과코드 {code} {header.get('resultMsg', '')}")
    if save:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return items, total, text


def call_all_pages(url, params, rows=5000, cache=True):
    out, page = [], 1
    while True:
        items, total, _ = call(url, dict(params, numOfRows=rows, pageNo=page), use_cache=cache, save=cache)
        out += items
        if len(out) >= total or not items:
            return out
        page += 1


def ksd(op, service="stock"):
    base = CFG["ksd_stock_endpoint"] if service == "stock" else CFG["ksd_corp_endpoint"]
    if not base:
        sys.exit(f"api_config.json 의 ksd_{service}_endpoint 를 채워 주세요 (공공데이터포털 활용신청 상세의 End Point).")
    return base.rstrip("/") + "/" + op


def num(x):
    try:
        return float(str(x).replace(",", "")) if str(x).strip() not in ("", "-") else None
    except ValueError:
        return None


# ---------------------------------------------------------------- 1) 시세
def fetch_prices():
    """기준일자별 전종목 시세. 하루 약 2,800종목이라 거래일당 1회 호출이면 충분합니다."""
    resolve_fsc_url()
    start = pd.Timestamp(CFG["price_start"])
    days = pd.bdate_range(start, pd.Timestamp(date.today()) - pd.Timedelta(days=1))
    day_dir = os.path.join(ROOT, "raw_public", "prices")
    os.makedirs(day_dir, exist_ok=True)
    empty = 0
    for i, d in enumerate(days, 1):
        fp = os.path.join(day_dir, d.strftime("%Y%m%d") + ".parquet")
        if os.path.exists(fp):
            continue
        try:
            items = call_all_pages(CFG["fsc_price_url"], {"resultType": "json", "basDt": d.strftime("%Y%m%d")}, cache=False)
        except QuotaExceeded:
            print("\n[중단] 오늘 호출 한도를 다 썼습니다. 내일 같은 명령을 다시 실행하면 이어서 받습니다."); break
        pd.DataFrame(items, dtype=str).to_parquet(fp, index=False)   # 휴장일은 빈 파일로 기록해 다시 호출하지 않음
        if not items:
            empty += 1
        if i % 50 == 0:
            print(f"  시세 {i}/{len(days)}일 ({d.date()})", flush=True)
    frames = [f for f in (pd.read_parquet(x) for x in sorted(glob.glob(os.path.join(day_dir, "*.parquet")))) if len(f)]
    if not frames:
        print("받은 시세가 없습니다."); return
    df = pd.concat(frames, ignore_index=True)
    df = pd.DataFrame({
        "Date": pd.to_datetime(df["basDt"]), "Code": df["srtnCd"].astype(str).str[-6:], "ISIN": df["isinCd"],
        "Name": df["itmsNm"], "Market": df["mrktCtg"], "Close": df["clpr"].map(num), "Volume": df["trqu"].map(num),
        "Amount": df["trPrc"].map(num), "ChangesRatio": df["fltRt"].map(num), "Marcap": df["mrktTotAmt"].map(num),
        "Stocks": df["lstgStCnt"].map(num)})
    df = df.drop_duplicates(["Date", "Code"]).sort_values(["Code", "Date"])
    df.to_parquet(os.path.join(OUT, "prices.parquet"), index=False)
    print(f"[완료] 시세 {len(df):,}행, {df['Date'].min().date()} ~ {df['Date'].max().date()}, 휴장일 {empty}일")


# ---------------------------------------------------------------- 2) 신규 상장 종목 정보
def ipo_candidates():
    px = pd.read_parquet(os.path.join(OUT, "prices.parquet"))
    first = px.sort_values("Date").groupby("Code").first()
    cutoff = px["Date"].min() + pd.Timedelta(days=40)  # 데이터 시작 직후는 신규 상장인지 알 수 없음
    konex = set(px.loc[px["Market"] == "KONEX", "Code"])
    c = first[(first["Date"] >= cutoff) & first["Market"].isin(["KOSPI", "KOSDAQ"]) & (first.index.str[-1] == "0")
              & ~first["Name"].str.contains("스팩|리츠|SPAC|기업인수목적") & ~first.index.isin(konex)]
    return c.reset_index()[["Code", "ISIN", "Name", "Market", "Date"]].rename(columns={"Date": "FirstTradeDate"})


def corp_no(code):
    op = CFG["corp_lookup_op"]
    if not op:
        sys.exit("api_config.json 의 corp_lookup_op (발행회사번호 조회 기능명)을 채워 주세요.")
    items, _, _ = call(ksd(op, "corp"), {CFG["corp_lookup_param"]: code, "numOfRows": 10, "pageNo": 1})
    for it in items:
        v = it.get("issucoCustno") or it.get("ISSUCO_CUSTNO")
        if v:
            return str(v)
    return None


IPO_REASONS = {"920", "921", "914"}       # 일반공모-기업공개, 일반공모-공모주청약, 상장
NON_IPO_REASONS = {"207", "208", "206", "210", "211", "910"}  # 분할, 분할합병, 합병, 주식교환·이전, 합병증자


def fetch_ipo():
    cands = ipo_candidates()
    print(f"신규 상장 후보 {len(cands)}개")
    rows = []
    for i, r in cands.iterrows():
        rec = r.to_dict()
        try:
            items, _, _ = call(ksd("getStkListInfoN1"), {"isin": r["ISIN"], "numOfRows": 10, "pageNo": 1})
            cn = None
            if items:
                main = [x for x in items if str(x.get("listTpcd", "")) in ("110", "120")] or items
                rec["apliDt"] = main[0].get("apliDt"); rec["listTpcd"] = main[0].get("listTpcd")
                cn = main[0].get("issucoCustno")
            if not cn and CFG["corp_lookup_op"]:
                cn = corp_no(r["Code"])
            rec["issucoCustno"] = str(cn) if cn else None
            tpcds = {str(x.get("listTpcd", "")) for x in items}
            # 242(등록적격)·212(등록지정): 예탁원이 신규 공모 상장 준비 과정에서 부여하는 단계 → 공모 상장으로 판단
            if tpcds & {"242", "212"}:
                rec["is_ipo"] = True
            rec["ksd_listing_codes"] = ",".join(sorted(tpcds))
            if False and cn and CFG["ksd_corp_endpoint"]:  # 실제 API가 문서와 달라 비활성화 (발행주식변동내역 입력 오류)
                ch, _, _ = call(ksd("getIssucoStkQtyChgList", "corp"), {"issucoCustno": cn, "numOfRows": 10, "pageNo": 1})
                reasons = [str(x.get("secnIssuRacd", "")).lstrip("-").zfill(3) for x in ch]
                rec["issue_reasons"] = ",".join(reasons)
                rec["is_ipo"] = (True if set(reasons) & IPO_REASONS else
                                 (False if set(reasons) & NON_IPO_REASONS else None))
        except QuotaExceeded:
            print("\n[중단] 호출 한도 초과. 내일 다시 실행하면 이어서 진행합니다."); break
        except ApiError as e:
            rec["error"] = str(e)[:200]
        rows.append(rec)
        if (i + 1) % 25 == 0:
            print(f"  상장정보 {i + 1}/{len(cands)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ipo_info.csv"), index=False, encoding="utf-8-sig")
    print(f"[완료] ipo_info.csv {len(rows)}개")


# ---------------------------------------------------------------- 3) 보호예수 스냅샷과 실제 해제
SNAP_LOG = []


def tp_for(market):
    kospi = str(market).upper() in ("KOSPI", "11", "110")
    return ("110" if kospi else "120") if CFG.get("safedp_tp_style") == "3" else ("11" if kospi else "12")


def probe_safedp(cn, market, verbose=False):
    """의무보호 조회가 받아들이는 입력 형식을 자동으로 찾아 api_config.json 에 저장"""
    kospi = str(market).upper() == "KOSPI"
    last_bd = pd.bdate_range(end=pd.Timestamp(date.today()) - pd.Timedelta(days=1), periods=3)
    tries = []
    for style in ("2", "3"):
        tp = ("11" if kospi else "12") if style == "2" else ("110" if kospi else "120")
        for cn_v in dict.fromkeys([str(cn), str(cn).zfill(5), str(cn).zfill(10)]):
            for d in reversed(last_bd):
                try:
                    items, _, text = call(ksd("getSafeDpDutyDepoRgtStatusN1"),
                                          {"issucoCustno": cn_v, "listTpcd": tp, "stdDt": d.strftime("%Y%m%d"), "numOfRows": 100, "pageNo": 1}, use_cache=False)
                    if verbose:
                        print(f"  [성공] 상장구분 {tp}, 발행회사번호 {cn_v}, 기준일 {d:%Y%m%d} → {len(items)}행")
                    CFG["safedp_tp_style"] = style
                    CFG["safedp_cn_width"] = len(cn_v) if cn_v != str(cn) else 0
                    saved = json.load(open(CONFIG_PATH, encoding="utf-8"))
                    saved.update(safedp_tp_style=style, safedp_cn_width=CFG["safedp_cn_width"])
                    json.dump(saved, open(CONFIG_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                    return items, text
                except ApiError as e:
                    tries.append(f"상장구분 {tp}, 발행회사번호 {cn_v}, 기준일 {d:%Y%m%d} → {str(e).split('결과코드')[-1].strip()[:60]}")
    if verbose:
        print("  [실패] 시도한 조합:\n   " + "\n   ".join(tries))
    return None, None


def cn_fmt(cn):
    w = int(CFG.get("safedp_cn_width") or 0)
    return str(cn).zfill(w) if w else str(cn)


def snapshot(cn, list_tpcd, d, code=None):
    """기준일 d의 사유별 의무보호예수 + 의무보유예탁 주식수 {사유코드: (사유명, 주식수)}"""
    items, _, _ = call(ksd("getSafeDpDutyDepoRgtStatusN1"),
                       {"issucoCustno": cn_fmt(cn), "listTpcd": list_tpcd, "stdDt": d.strftime("%Y%m%d"), "numOfRows": 100, "pageNo": 1})
    out = {}
    for it in items:
        code = str(it.get("safedpRacd", "")).zfill(2)
        qty = (num(it.get("dutyDepoStkDepoQty")) or 0) + (num(it.get("safedpStkDepoQty")) or 0)
        out[code] = (it.get("codevalueNm", code), qty)
    for k, (nm, q) in (out or {"00": ("없음", 0)}).items():
        SNAP_LOG.append(dict(issucoCustno=cn, SnapshotDate=pd.Timestamp(d).date(), ReasonCode=k, ReasonName=nm, LockedQty=q))
    return out


def total(s):
    return sum(q for _, q in s.values())


def find_releases(cn, tp, d0, s0, d1, s1, found):
    """d0~d1 사이에 보호예수 물량이 줄어든 날짜를 이분 탐색으로 찾습니다."""
    if total(s1) >= total(s0) - 1:
        return
    if (d1 - d0).days <= 1:
        for k, (nm, q0) in s0.items():
            q1 = s1.get(k, (nm, 0))[1]
            if q0 - q1 > 0:
                found.append(dict(ReleaseDate=d1.date(), ReasonCode=k, ReasonName=nm, ReleasedQty=q0 - q1))
        return
    mid = d0 + (d1 - d0) / 2
    mid = pd.Timestamp(mid.date())
    sm = snapshot(cn, tp, mid)
    find_releases(cn, tp, d0, s0, mid, sm, found)
    find_releases(cn, tp, mid, sm, d1, s1, found)


def fetch_lockup():
    if not CFG.get("ksd_safedp_by_company"):
        print("[안내] 실제 예탁원 API의 '의무보호전체현황 사유별 조회'는 발행회사번호를 받지 않는 시장 전체 통계 기능이라\n"
              "       종목별 해제 물량을 받을 수 없습니다. 해제일은 상장일 + 표준 의무보유기간으로 추정합니다. (건너뜀)")
        return
    return _fetch_lockup_by_company()


def _fetch_lockup_by_company():
    info = pd.read_csv(os.path.join(OUT, "ipo_info.csv"), dtype={"Code": str, "issucoCustno": str})
    if "is_ipo" in info:
        info = info[info["is_ipo"] != False]  # noqa: E712  (확실히 분할·합병 상장인 것만 제외)
    info = info[info["issucoCustno"].notna()]
    today = pd.Timestamp(date.today())
    rel_rows = []
    done_path = os.path.join(OUT, "lockup_done.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    for i, r in info.reset_index(drop=True).iterrows():
        L = pd.Timestamp(str(r["apliDt"])) if pd.notna(r.get("apliDt")) and str(r.get("apliDt")) not in ("", "nan") else pd.Timestamp(r["FirstTradeDate"])
        if not CFG.get("safedp_tp_style"):
            probe_safedp(r["issucoCustno"], r["Market"])
        tp = tp_for(r["Market"])
        dates = [L + pd.Timedelta(days=3)] + [min(L + pd.DateOffset(months=m) + pd.Timedelta(days=3), today) for m in range(1, 14)]
        dates = sorted({d for d in dates if d <= today})
        try:
            snaps = [(d, snapshot(r["issucoCustno"], tp, d)) for d in dates]
            found = []
            for (d0, s0), (d1, s1) in zip(snaps, snaps[1:]):
                find_releases(r["issucoCustno"], tp, d0, s0, d1, s1, found)
        except QuotaExceeded:
            print("\n[중단] 호출 한도 초과. 내일 다시 실행하면 저장된 응답을 재사용해 이어서 진행합니다."); break
        except ApiError as e:
            print(f"  {r['Name']} 오류: {e}"); continue
        for f in found:
            rel_rows.append(dict(Code=r["Code"], Name=r["Name"], ListDate=L.date(), **f))
        done.add(r["Code"])
        if (i + 1) % 20 == 0:
            print(f"  보호예수 {i + 1}/{len(info)} (해제 {len(rel_rows)}건)", flush=True)
    pd.DataFrame(rel_rows).to_csv(os.path.join(OUT, "lockup_releases.csv"), index=False, encoding="utf-8-sig")
    snaps_df = pd.DataFrame(SNAP_LOG).drop_duplicates(["issucoCustno", "SnapshotDate", "ReasonCode"])
    snaps_df = snaps_df.merge(info[["issucoCustno", "Code", "Name"]], on="issucoCustno", how="left")
    snaps_df.to_csv(os.path.join(OUT, "lockup_snapshots.csv"), index=False, encoding="utf-8-sig")
    open(done_path, "w").write("\n".join(sorted(done)))
    print(f"[완료] 해제 내역 {len(rel_rows)}건, 종목 {len(done)}개")


# ---------------------------------------------------------------- 테스트
def test(code):
    try:
        _test(code)
    except ApiError as e:
        print("\n[오류]", e)


FSC_CANDIDATES = [
    "https://apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V3/getStockPriceInfo_V3",
    "https://apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V3/getStockPriceInfo",
    "https://apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V2/getStockPriceInfo_V2",
    "https://apis.data.go.kr/1160100/service/GetStockSecuritiesInfoService/getStockPriceInfo",
]
_FSC_OK = [False]


def resolve_fsc_url():
    """금융위 시세 API 버전(V2/V3/구버전)을 자동으로 찾아 api_config.json 에 저장"""
    if _FSC_OK[0]:
        return CFG["fsc_price_url"]
    tried = []
    for url in [CFG["fsc_price_url"]] + [u for u in FSC_CANDIDATES if u != CFG["fsc_price_url"]]:
        try:
            items, total, _ = call(url, {"resultType": "json", "numOfRows": 1, "pageNo": 1}, use_cache=False)
            if total or items:
                if url != CFG["fsc_price_url"]:
                    CFG["fsc_price_url"] = url
                    saved = json.load(open(CONFIG_PATH, encoding="utf-8"))
                    saved["fsc_price_url"] = url
                    json.dump(saved, open(CONFIG_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                print("[확인] 금융위 시세 API 주소:", url)
                _FSC_OK[0] = True
                return url
        except Exception as e:
            tried.append(f"{url.split('/1160100/')[1]} → {str(e)[:80]}")
    raise ApiError("금융위 시세 API의 어떤 버전으로도 호출되지 않았습니다.\n  " + "\n  ".join(tried))


def _test(code):
    print("=== 1) 금융위원회 주식시세 ===")
    resolve_fsc_url()
    items, total, text = call(CFG["fsc_price_url"], {"resultType": "json", "likeSrtnCd": code, "numOfRows": 2, "pageNo": 1}, use_cache=False)
    print(text[:800]); isin = items[0]["isinCd"] if items else None
    tp = "11" if items and items[0].get("mrktCtg") == "KOSPI" else "12"
    print(f"→ 전체 {total:,}행. 가장 오래된 날짜를 확인합니다.")
    for y in range(2015, 2027):
        it, _, _ = call(CFG["fsc_price_url"], {"resultType": "json", "likeSrtnCd": code, "beginBasDt": f"{y}0101", "endBasDt": f"{y}0201", "numOfRows": 1, "pageNo": 1}, use_cache=False)
        if it:
            print(f"→ 시세 제공 시작: {y}년부터"); break
    if not CFG["ksd_stock_endpoint"]:
        print("\n[안내] 예탁원 주식정보서비스 End Point가 비어 있어 2) 이후는 건너뜁니다.")
    else:
        lock_code = os.environ.get("TEST_IPO_CODE", "493410")  # 최근 상장 종목(넥스아이): 의무보호 물량이 남아 있어야 형식을 확인할 수 있음
        for c in [lock_code, code]:
            it, _, _ = call(CFG["fsc_price_url"], {"resultType": "json", "likeSrtnCd": c, "numOfRows": 1, "pageNo": 1}, use_cache=False)
            if not it:
                print(f"\n[안내] {c} 시세가 없어 건너뜁니다."); continue
            isin_c, tp_c = it[0]["isinCd"], ("11" if it[0].get("mrktCtg") == "KOSPI" else "12")
            print(f"\n=== 2) 예탁결제원 주식상장정보: {it[0].get('itmsNm')} ===")
            sl, _, text = call(ksd("getStkListInfoN1"), {"isin": isin_c, "numOfRows": 10, "pageNo": 1}, use_cache=False)
            main = [x for x in sl if str(x.get("listTpcd", "")) in ("110", "120")] or sl
            cn = str(main[0].get("issucoCustno")) if main else None
            print("발행회사번호:", cn, "| 상장일:", main[0].get("apliDt") if main else None)
            if not cn:
                continue
            print(f"\n=== 3) 의무보호 사유별 현황: {it[0].get('itmsNm')} ===")
            rows, text = probe_safedp(cn, it[0].get("mrktCtg"), verbose=True)
            if text:
                print(text[:1500])
            if CFG["ksd_corp_endpoint"]:
                _, _, text = call(ksd("getIssucoStkQtyChgList", "corp"), {"issucoCustno": cn, "numOfRows": 5, "pageNo": 1}, use_cache=False)
                print(f"\n=== 4) 발행주식변동내역: {it[0].get('itmsNm')} ===\n", text[:800])
    print("\n위 출력 전체를 복사해서 보내 주시면 형식을 확인하겠습니다. (인증키는 출력되지 않습니다)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "test":
        test(sys.argv[2] if len(sys.argv) > 2 else "005930")
    elif cmd == "prices":
        fetch_prices()
    elif cmd == "ipo":
        fetch_ipo()
    elif cmd == "lockup":
        fetch_lockup()
    elif cmd == "all":
        fetch_prices(); fetch_ipo(); fetch_lockup()
    else:
        print(__doc__)
