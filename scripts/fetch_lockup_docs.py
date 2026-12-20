"""
신규 상장 종목의 실제 보호예수(의무보유) 물량을 공시 원문에서 읽어 온다 (OpenDART)

왜 필요한가
  예탁결제원 공개 API는 종목별 보호예수 물량을 주지 않는다(시장 합계만 제공).
  하지만 같은 정보가 공시 문서 본문의 표로 공개되어 있다.
    - 투자설명서 / 증권신고서(지분증권) : 최대주주·기존 주주의 보호예수(매각제한) 주식 수와 기간
    - 증권발행실적보고서                : 수요예측에 참여한 기관의 의무보유확약(15일·1·3·6개월) 배정 주식 수
  OpenDART '공시서류 원본파일(document.xml)' 기능으로 이 문서들을 받아 표를 읽는다.

사용법 (Colab, 환경변수 DART_API_KEY 필요)
  python scripts/fetch_lockup_docs.py probe 0007C0 0004V0   ← 먼저 2~3개 종목으로 문서 구조 확인 (출력 전체를 보내 주세요)
  python scripts/fetch_lockup_docs.py collect               ← 전체 신규 상장 종목의 보호예수 관련 표만 뽑아 저장 (이어받기 가능)
  python scripts/fetch_lockup_docs.py parse                 ← 저장한 표에서 차수별 해제 물량 계산 (인터넷 필요 없음)

결과
  data_public/lockup_raw/<종목코드>.json : 공시 원문에서 뽑은 보호예수 관련 표 (원문 전체는 저장하지 않음)
  data_public/lockup_docs.csv          : 종목별로 찾은 문서 목록
  data_public/lockup_tables.csv        : 보호예수 관련 표에서 읽은 행 (기간 · 주식 수 · 원문)
"""
import io
import os
import re
import sys
import time
import zipfile

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "raw_public", "dart", "docs")
OUT = os.path.join(ROOT, "data_public")
os.makedirs(RAW, exist_ok=True)
BASE = "https://opendart.fss.or.kr/api/"
KEY = os.environ.get("DART_API_KEY", "").strip()

# 보호예수 표를 찾는 단서 (표 앞 문단이나 머리행에 이 단어가 있으면 후보)
CLUE = re.compile(r"보호예수|의무보유|매각제한|계속보유|확약")
# 기간 표현 → 개월 수 (15일은 0.5개월로 표기)
PERIODS = [(r"15\s*일", 0.5), (r"1\s*개월", 1), (r"3\s*개월", 3), (r"6\s*개월", 6),
           (r"(1\s*년|12\s*개월)", 12), (r"(2\s*년|24\s*개월)", 24), (r"(3\s*년|36\s*개월)", 36)]
NUM = re.compile(r"\d{1,3}(?:,\d{3})+|\d{4,}")


class DartQuota(Exception):
    pass


class NetError(Exception):
    pass


def get(api, params, raw=False):
    if not KEY:
        sys.exit("환경변수 DART_API_KEY 에 OpenDART 인증키를 넣어 주세요.")
    last = None
    for attempt in range(6):
        try:
            r = requests.get(BASE + api, params=dict(params, crtfc_key=KEY), timeout=90,
                             headers={"User-Agent": "Mozilla/5.0"})
            break
        except requests.RequestException as e:
            last = e
            time.sleep(5 + attempt * 10)                # 5·15·25·35·45초 쉬고 다시 시도
    else:
        raise NetError(f"{api}: {type(last).__name__} {str(last)[:150]}")
    time.sleep(0.15)
    if raw:
        if r.content[:2] != b"PK":                      # zip이 아니면 오류 메시지(JSON/XML)
            txt = r.content[:300].decode("utf-8", "ignore")
            if "020" in txt:
                raise DartQuota("하루 호출 한도를 넘었습니다. 내일 다시 실행하면 이어서 받습니다.")
            return None
        return r.content
    j = r.json()
    st = str(j.get("status", "000"))
    if st == "020":
        raise DartQuota("하루 호출 한도를 넘었습니다. 내일 다시 실행하면 이어서 받습니다.")
    return j.get("list", []) if st == "000" else []


def corp_table():
    p = os.path.join(OUT, "dart_corp.csv")
    if not os.path.exists(p):
        sys.exit("data_public/dart_corp.csv 가 없습니다. 먼저 python scripts/fetch_dart.py corp 를 실행해 주세요.")
    c = pd.read_csv(p, dtype=str)
    return dict(zip(c["stock_code"], c["corp_code"]))


def find_docs(corp_code, list_date):
    """상장일 앞 6개월 ~ 뒤 2개월 사이의 발행공시(C) 중 투자설명서·증권신고서·증권발행실적보고서"""
    d = pd.Timestamp(list_date)
    items = get("list.json", {"corp_code": corp_code, "bgn_de": (d - pd.DateOffset(months=6)).strftime("%Y%m%d"),
                              "end_de": (d + pd.DateOffset(months=2)).strftime("%Y%m%d"), "pblntf_ty": "C", "page_count": 100})
    keep = []
    for kind in ["증권발행실적보고서", "투자설명서", "증권신고서"]:
        hits = [x for x in items if kind in x["report_nm"] and "철회" not in x["report_nm"]]
        if hits:                                        # 같은 종류는 가장 마지막(최종 정정본) 하나만
            h = sorted(hits, key=lambda x: x["rcept_no"])[-1]
            keep.append(dict(kind=kind, rcept_no=h["rcept_no"], report_nm=h["report_nm"], rcept_dt=h["rcept_dt"]))
    return keep


def download(rcept_no):
    path = os.path.join(RAW, f"{rcept_no}.zip")
    if not os.path.exists(path):
        content = get("document.xml", {"rcept_no": rcept_no}, raw=True)
        if content is None:
            return None
        open(path, "wb").write(content)
    return path


def doc_text(path):
    """원문 zip 안의 XML들을 이어 붙인 문자열"""
    z = zipfile.ZipFile(path)
    parts = []
    for n in z.namelist():
        b = z.read(n)
        for enc in ("utf-8", "euc-kr", "cp949"):
            try:
                parts.append(b.decode(enc)); break
            except UnicodeDecodeError:
                continue
    return "\n".join(parts)


def clean(s):
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"\s+", " ", s).strip()


def lockup_tables(xml):
    """보호예수 단서가 있는 표만 골라 행 단위로 돌려준다: (표 번호, 앞 문단, 행 셀 목록)"""
    out = []
    for i, m in enumerate(re.finditer(r"<TABLE[\s\S]*?</TABLE>", xml, flags=re.I)):
        before = clean(xml[max(0, m.start() - 1500):m.start()])[-300:]
        rows = [[clean(c) for c in re.findall(r"<T[DHEU][^>]*>([\s\S]*?)</T[DHEU]>", tr, flags=re.I)]
                for tr in re.findall(r"<TR[^>]*>([\s\S]*?)</TR>", m.group(0), flags=re.I)]
        head = " ".join(" ".join(r) for r in rows[:2])
        if CLUE.search(before[-150:]) or CLUE.search(head):
            out.append((i, before, rows))
    return out


def period_of(text):
    for pat, months in PERIODS:
        if re.search(pat, text):
            return months
    return None


def parse_rows(code, doc, tables):
    """표의 각 행에서 기간과 주식 수를 읽는다 (합계·소계 행은 표시만 하고 따로 둔다)"""
    recs = []
    for ti, before, rows in tables:
        for r in rows:
            line = " | ".join(r)
            nums = [int(x.replace(",", "")) for x in NUM.findall(line)]
            nums = [n for n in nums if n >= 1000 and not (1900 <= n <= 2100)]   # 연도 숫자 제외
            if not nums:
                continue
            recs.append(dict(Code=code, kind=doc["kind"], rcept_no=doc["rcept_no"], table=ti,
                             period_m=period_of(line), shares=max(nums),
                             is_total=bool(re.search(r"합\s*계|소\s*계|총\s*계", line)), row=line[:300]))
    return recs


def probe(codes):
    corp = corp_table()
    ipo = pd.read_csv(os.path.join(ROOT, "data", "ipo_list.csv"), dtype={"Code": str}).set_index("Code")
    for code in codes:
        if code not in ipo.index or code not in corp:
            print(f"[건너뜀] {code}: 신규 상장 목록 또는 DART 고유번호에 없음"); continue
        print(f"\n######## {code} {ipo.loc[code, 'Name']} (상장 {ipo.loc[code, 'ListDate']}, 상장주식 {ipo.loc[code, 'ListStocks']:,.0f}주)")
        docs = find_docs(corp[code], ipo.loc[code, "ListDate"])
        print("찾은 문서:", [(d["kind"], d["report_nm"], d["rcept_dt"]) for d in docs])
        for d in docs:
            p = download(d["rcept_no"])
            if not p:
                print(f"  {d['kind']}: 원문을 받지 못함"); continue
            tabs = lockup_tables(doc_text(p))
            print(f"\n=== {d['kind']} ({d['rcept_no']}) · 보호예수 단서가 있는 표 {len(tabs)}개 ===")
            for ti, before, rows in tabs[:6]:
                print(f"\n--- 표 {ti} · 앞 문단: …{before[-120:]}")
                for r in rows[:14]:
                    print("   ", " | ".join(r)[:180])
    print("\n위 출력 전체를 복사해서 보내 주세요. (인증키는 출력되지 않습니다)")


WIDE = re.compile(r"보호예수|의무보유|매각제한|유통가능|유통제한|확약|계속보유")


def candidate_tables(xml):
    """보호예수·유통가능 물량과 관련된 표만 (앞 문단 200자, 행 최대 80개) 뽑는다"""
    out = []
    for i, m in enumerate(re.finditer(r"<TABLE[\s\S]*?</TABLE>", xml, flags=re.I)):
        rows = [[clean(c)[:200] for c in re.findall(r"<T[DHEU][^>]*>([\s\S]*?)</T[DHEU]>", tr, flags=re.I)]
                for tr in re.findall(r"<TR[^>]*>([\s\S]*?)</TR>", m.group(0), flags=re.I)]
        body = " ".join(" ".join(r) for r in rows)
        before = clean(xml[max(0, m.start() - 1200):m.start()])[-200:]
        if (WIDE.search(body) or WIDE.search(before[-120:])) and NUM.search(body):
            out.append(dict(table=i, before=before, rows=rows[:80]))
    return out


def collect_one(code_row, corp_code, raw):
    """한 종목: 문서 찾기 → 원문 받기 → 보호예수 관련 표만 뽑아 json 저장. (걸린 초, 받은 용량 MB) 반환"""
    import json, tempfile
    t = time.time(); mb = 0.0
    r = code_row
    res = dict(Code=r["Code"], Name=r["Name"], ListDate=r["ListDate"], ListStocks=r["ListStocks"], docs=[])
    for d in find_docs(corp_code, r["ListDate"]):
        if d["kind"] == "증권신고서" and any(x["kind"] == "투자설명서" for x in res["docs"]):
            continue                                      # 투자설명서와 내용이 같으므로 생략
        content = get("document.xml", {"rcept_no": d["rcept_no"]}, raw=True)
        if content is None:
            continue
        mb += len(content) / 1e6
        with tempfile.NamedTemporaryFile(suffix=".zip") as f:
            f.write(content); f.flush()
            d["tables"] = candidate_tables(doc_text(f.name))
        res["docs"].append(d)
    json.dump(res, open(os.path.join(raw, r["Code"] + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    return time.time() - t, mb


def collect(workers=4):
    """여러 종목을 동시에(기본 4개) 받는다. 이미 받은 종목은 건너뛴다."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    corp = corp_table()
    ipo = pd.read_csv(os.path.join(ROOT, "data", "ipo_list.csv"), dtype={"Code": str})
    raw = os.path.join(OUT, "lockup_raw")
    os.makedirs(raw, exist_ok=True)
    todo = [r for _, r in ipo.iterrows() if r["Code"] in corp and not os.path.exists(os.path.join(raw, r["Code"] + ".json"))]
    print(f"신규 상장 {len(ipo)}개 중 남은 {len(todo)}개 수집 · 동시 {workers}개", flush=True)
    t0, done, fails = time.time(), 0, 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(collect_one, r, corp[r["Code"]], raw): r for r in todo}
        for fu in as_completed(futs):
            r = futs[fu]
            try:
                sec, mb = fu.result(); done += 1; fails = 0
                if done <= 5 or done % 10 == 0:
                    el = (time.time() - t0) / 60
                    left = el / done * (len(todo) - done)
                    print(f"  {done}/{len(todo)} · {r['Name']} {sec:.0f}초 {mb:.1f}MB · 경과 {el:.0f}분 · 남은 예상 {left:.0f}분", flush=True)
            except DartQuota as e:
                print("\n[중단]", e, flush=True); ex.shutdown(cancel_futures=True); break
            except Exception as e:                        # 한 종목 실패는 건너뜀 (다시 실행하면 그 종목만 재시도)
                fails += 1
                print(f"  [건너뜀] {r['Code']} {r['Name']}: {type(e).__name__} {str(e)[:120]}", flush=True)
                if fails >= 12:
                    print("\n[중단] 연속으로 실패합니다. 10분쯤 뒤 같은 셀을 다시 실행해 주세요.", flush=True)
                    ex.shutdown(cancel_futures=True); break
    print(f"[완료] {len(os.listdir(raw))}개 종목 → data_public/lockup_raw/  (이 폴더를 압축해서 보내 주세요)", flush=True)


def run_all():
    corp = corp_table()
    ipo = pd.read_csv(os.path.join(ROOT, "data", "ipo_list.csv"), dtype={"Code": str})
    doc_path, tab_path = os.path.join(OUT, "lockup_docs.csv"), os.path.join(OUT, "lockup_tables.csv")
    done = set(pd.read_csv(doc_path, dtype=str)["Code"]) if os.path.exists(doc_path) else set()
    docs_all, recs_all = [], []
    todo = [r for _, r in ipo.iterrows() if r["Code"] not in done and r["Code"] in corp]
    print(f"신규 상장 {len(ipo)}개 중 남은 {len(todo)}개 수집 (종목당 약 3회 호출)")
    try:
        for i, r in enumerate(todo, 1):
            docs = find_docs(corp[r["Code"]], r["ListDate"])
            for d in docs:
                p = download(d["rcept_no"])
                if p:
                    recs_all += parse_rows(r["Code"], d, lockup_tables(doc_text(p)))
            docs_all += [dict(Code=r["Code"], **d) for d in docs] or [dict(Code=r["Code"], kind="없음")]
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}")
    except DartQuota as e:
        print("\n[중단]", e)
    for path, rows in [(doc_path, docs_all), (tab_path, recs_all)]:
        if rows:
            df = pd.DataFrame(rows)
            if os.path.exists(path):
                df = pd.concat([pd.read_csv(path, dtype={"Code": str, "rcept_no": str}), df], ignore_index=True)
            df.to_csv(path, index=False, encoding="utf-8-sig")
    n = pd.read_csv(doc_path, dtype=str)["Code"].nunique() if os.path.exists(doc_path) else 0
    print(f"[완료] 문서 확인 {n}개 종목 → data_public/lockup_docs.csv, 표 행 → data_public/lockup_tables.csv")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "probe":
        probe(sys.argv[2:] or ["0007C0", "0004V0"])
    elif cmd == "collect":
        collect(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "all":
        run_all()
    else:
        print(__doc__)
