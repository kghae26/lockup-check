"""
락업 체크 (Lock-up Check)
내 계좌 종목의 '숨은 매도 물량'을 미리 알려주는 개인투자자용 AI 리스크 코치

실행: streamlit run app.py      (접속 비밀번호: kmis)
"""
from datetime import date, timedelta
import hmac
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from lib.visuals import gauge_fig, band_fig, volume_fig, cond_fig, cond_fig_dart, fan_fig, report_card_png
from lib.core import (load_all, grade_of, score_events, upcoming, similar_cases, explain, reason_sentence,
                      digestion, fmt_eok, dday_str, lockup_label, LOCKUP_LABEL, GRADE_COLOR, GRADE_EMOJI, DISCLAIMER, FEATURE_KO)

st.set_page_config(page_title="락업 체크 | Lock-up Check", page_icon="🔒", layout="wide")

# ------------------------------------------------------------------ 스타일
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.lc-strip {display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 12px 0}
.lc-strip div {flex:1 1 140px; background:#F4F6FA; border-radius:10px; padding:8px 12px; color:#1B2A41; font-size:.85rem}
.lc-strip b {display:block; font-size:1.35rem}
.lc-login {border:1px solid #E3E7EE; border-radius:18px; padding:26px 28px 10px 28px; background:#fff; box-shadow:0 4px 18px rgba(27,42,65,.08)}
.lc-login h2 {color:#1B2A41; margin:0 0 4px 0}
.lc-login .tag {color:#4B5563; margin-bottom:14px}
.lc-login li {margin:6px 0; color:#1B2A41}
@media (max-width: 640px) {.lc-strip b {font-size:1.1rem}}
.lc-card {border:1px solid #E3E7EE; border-radius:14px; padding:14px 16px; background:#fff; height:100%; box-shadow:0 1px 3px rgba(0,0,0,.04)}
.lc-card .name {font-weight:700; font-size:1.05rem; color:#1B2A41}
.lc-card .sub {color:#4B5563; font-size:.88rem}
.lc-badge {display:inline-block; padding:3px 10px; border-radius:999px; color:#fff; font-weight:700; font-size:.85rem}
.lc-dday {font-size:1.6rem; font-weight:800; color:#1B2A41; margin:6px 0 0 0}
.lc-me {margin-top:10px; padding:8px 10px; border-radius:10px; background:#F4F6FA; font-size:.88rem; color:#1B2A41}
.lc-me span {color:#4B5563; font-size:.84rem}
.lc-note {background:#F4F6FA; border-radius:10px; padding:10px 14px; color:#374151; font-size:.9rem}
.lc-disc {color:#8A94A6; font-size:.75rem; margin-top:18px}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ 디자인 시안 (A: 사이드 메뉴형 · B: 상단 메뉴형 · C: 리스트형)
NAV_CSS = """
.st-key-nav_group [role=radiogroup], .st-key-nav_group [role=radiogroup] > div, .st-key-nav_group label {width:100%}
.st-key-nav_group [role=radiogroup] > div {display:block}
.st-key-nav_group label[data-testid=stRadioOption] {display:flex; box-sizing:border-box}
.st-key-nav_group label[data-testid=stRadioOption] {padding:11px 14px; border-radius:10px; margin:2px 0; cursor:pointer}
.st-key-nav_group label[data-testid=stRadioOption]:hover {background:#EEF2F8}
.st-key-nav_group label[data-testid=stRadioOption] > div > div:first-child {display:none}
.st-key-nav_group label[data-testid=stRadioOption] p {font-size:1.1rem; font-weight:600; color:#1B2A41}
.st-key-nav_group label[data-selected=true] {background:#1B2A41 !important}
.st-key-nav_group label[data-selected=true] p {color:#fff}
[class*=st-key-nav_sub] [role=radiogroup] {gap:0; border-bottom:1px solid #DDE3EC; width:100%}
[class*=st-key-nav_sub] label[data-testid=stRadioOption] {padding:10px 20px 9px 20px; border-bottom:3px solid transparent; margin:0}
[class*=st-key-nav_sub] label[data-testid=stRadioOption] > div > div:first-child {display:none}
[class*=st-key-nav_sub] label[data-testid=stRadioOption] p {font-size:1.05rem; color:#6B7280; font-weight:600}
[class*=st-key-nav_sub] label[data-selected=true] {border-bottom:3px solid #1B2A41}
[class*=st-key-nav_sub] label[data-selected=true] p {color:#1B2A41}
section[data-testid=stSidebar] p, section[data-testid=stSidebar] label {font-size:1rem}
"""
FLAT_CSS = """
.lc-strip {gap:0; background:#F4F6FA; border-radius:0; padding:10px 6px; margin:8px 0 18px 0}
.lc-strip div {background:transparent; border-right:1px solid #DDE3EC; border-radius:0; padding:2px 16px}
.lc-strip div:last-child {border-right:none}
.lc-note {background:transparent; border-left:3px solid #B8C4D6; border-radius:0; padding:4px 12px}
[data-testid=stExpander] details {border:none !important; background:#F4F6FA; border-radius:8px}
.lc-me {background:transparent; border-top:1px dashed #DDE3EC; border-radius:0; padding:8px 0 0 0}
"""
HEAD_BASE = """
.st-key-nav_group, .st-key-nav_group > div, .st-key-nav_group [data-testid=stRadio] {width:100% !important}
.st-key-nav_group [role=radiogroup] {align-items:stretch !important; width:100% !important}
.st-key-nav_group [role=radiogroup] > div {display:flex !important; width:100%}
.st-key-nav_group label[data-testid=stRadioOption] {flex:1 1 auto; width:100% !important}
.st-key-lc_head {gap:0; margin-bottom:18px}
.lc-ht {display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; padding-bottom:8px}
.lc-crumb {font-size:.8rem; font-weight:700; letter-spacing:.04em; opacity:.75}
.lc-ht h1 {font-size:1.75rem; margin:2px 0 2px 0; padding:0}
.lc-ht p {margin:0; font-size:.95rem}
.lc-chips {display:flex; gap:6px; flex-wrap:wrap}
.lc-chips span {font-size:.8rem; padding:4px 10px; border-radius:999px; white-space:nowrap}
.st-key-lc_head [class*=st-key-nav_sub] [role=radiogroup] {border-bottom:none; margin-top:10px}
"""
HEAD_CSS = """[data-testid=stMain] {background:#F1F4F8}
.block-container {padding-top:2.6rem !important}
header[data-testid=stHeader] {background:#1B2A41}
header[data-testid=stHeader] * {color:#fff}
.st-key-lc_head {background:#1B2A41; padding:0 0 36px 0; margin-bottom:28px !important; box-shadow:0 0 0 100vmax #1B2A41; clip-path:inset(-4rem -100vmax 0 -100vmax)}
.st-key-lc_head [class*=st-key-nav_sub] [role=radiogroup] {margin:0 0 14px 0; border-bottom:1px solid rgba(255,255,255,.15)}
.lc-ht {padding:6px 0 0 0; row-gap:14px}
.lc-ht h1 {font-size:2.4rem; line-height:1.2; color:#fff; margin:6px 0 10px 0}
.lc-crumb {color:#fff} .lc-ht p {color:#C9D3E3; font-size:1.02rem}
.lc-chips span {background:rgba(255,255,255,.12); color:#E6ECF4}
.st-key-lc_head [class*=st-key-nav_sub] label[data-testid=stRadioOption] p {color:#9FB0C8}
.st-key-lc_head [class*=st-key-nav_sub] label[data-selected=true] {border-bottom:3px solid #fff}
.st-key-lc_head [class*=st-key-nav_sub] label[data-selected=true] p {color:#fff}
.lc-card {box-shadow:none}
section[data-testid=stSidebar], section[data-testid=stSidebar] > div {background:#FFFFFF !important}
section[data-testid=stSidebar] {border-right:1px solid #E3E8EF}
@media (max-width: 640px) {.lc-ht h1 {font-size:1.8rem}}
"""
st.markdown(f"<style>{NAV_CSS + FLAT_CSS + HEAD_BASE + HEAD_CSS}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ 비밀번호
def check_password():
    if st.session_state.get("auth_ok"):
        return True
    _, mid, _ = st.columns([1, 1.25, 1])
    with mid:
        st.write("")
        st.markdown("""<div class="lc-login"><h2>🔒 락업 체크</h2>
<div class="tag">내 종목의 숨은 매도 물량을 미리 알려주는 개인투자자용 리스크 코치</div>
<ul><li>🚦 보유 종목의 보호예수 해제·CB 전환 물량을 <b>신호등 등급</b>으로</li>
<li>📈 비슷한 과거 사례가 <b>실제로 어떻게 움직였는지</b> 근거로</li>
<li>📝 해제 전에 <b>대응 플랜과 알림</b>을 미리</li></ul></div>""", unsafe_allow_html=True)
        st.write("")
        with st.form("login"):
            pw = st.text_input("접속 비밀번호", type="password", placeholder="비밀번호를 입력하세요")
            ok = st.form_submit_button("입장하기", width="stretch", type="primary")
        if ok:
            try:
                expected = st.secrets.get("password", "kmis")
            except Exception:
                expected = "kmis"
            if hmac.compare_digest(pw, expected):
                st.session_state["auth_ok"] = True
                st.rerun()
            else:
                st.error("비밀번호가 올바르지 않습니다.")
        st.caption(DISCLAIMER)
    return False


if not check_password():
    st.stop()


# ------------------------------------------------------------------ 데이터
@st.cache_resource(show_spinner="데이터와 모델을 불러오는 중...")
def get_data():
    D = load_all()
    D["ev"] = score_events(D["ev"], D["bundle"])
    if D["dev"] is not None:
        D["dev"] = score_events(D["dev"], D["dbundle"])
    return D


D = get_data()
ev, bundle, metrics = D["ev"], D["bundle"], D["metrics"]
done = ev[~ev["Upcoming"] & ev["CAR_m5_10"].notna()]
DEV, DBUNDLE = D["dev"], D["dbundle"]
HAS_DART = DEV is not None
done_d = DEV[~DEV["Upcoming"] & DEV["CAR_m5_10"].notna()] if HAS_DART else None
DLATEST = (DEV[~DEV["Placebo"] & ~DEV["Upcoming"]].sort_values("FeatureDate").drop_duplicates("Code", keep="last").set_index("Code")
           if HAS_DART else pd.DataFrame())


def is_dart(r):
    return r.get("Source", "") == "공시"


def bundle_of(r):
    return DBUNDLE if is_dart(r) else bundle


def pool_of(r):
    return done_d if is_dart(r) else done


K_SIM = 30  # 모든 화면에서 비슷한 과거 사례 수를 30건으로 통일


def sims_of(r, k=K_SIM):
    return similar_cases(r, pool_of(r), bundle_of(r), k=k)
TODAY = pd.Timestamp(date.today())
if "custom_events" not in st.session_state:
    st.session_state["custom_events"] = []   # 사용자가 직접 넣은 이슈 (시나리오 분석·CSV 업로드)
LATEST = ev[~ev["Placebo"]].dropna(subset=bundle["features"]).sort_values("FeatureDate").drop_duplicates("Code", keep="last").set_index("Code")


def custom_rows():
    """사용자 입력 이슈를 이벤트 행으로 변환: 종목의 가장 최근 시장 상태 + 입력한 날짜·종류·물량"""
    out = []
    for i, c in enumerate(st.session_state["custom_events"]):
        if c["Code"] not in LATEST.index:
            continue
        r = LATEST.loc[c["Code"]].copy()
        r["Code"], r["EventDate"], r["LockupMonths"] = c["Code"], pd.Timestamp(c["EventDate"]), c.get("LockupMonths", 12)
        r["EventType"], r["custom_ratio"], r["Upcoming"], r["EventId"] = c["EventType"], c.get("ratio"), True, f"USER_{i}_{c['Code']}"
        r["Source"] = "사용자"
        out.append(r)
    if not out:
        return pd.DataFrame()
    cr = score_events(pd.DataFrame(out), bundle)
    cr["D"] = (cr["EventDate"] - TODAY).dt.days
    return cr


ev["EventType"], ev["Source"] = "신규 상장", "상장"
up = upcoming(ev, TODAY)
up = up[up["D"] >= -7]  # 최근 1주 내 해제 포함
if HAS_DART:  # 공시(OpenDART)로 확인한 CB 전환·BW 행사·제3자배정 증자 해제 예정
    _du = upcoming(DEV[~DEV["Placebo"]], TODAY)
    up = pd.concat([up, _du[_du["D"] >= -7]], ignore_index=True).sort_values("EventDate")
_cr = custom_rows()
if len(_cr):
    up = pd.concat([up, _cr], ignore_index=True).sort_values("EventDate")
DATA_DATE = D["meta"].get("data_last_date", "")
DATA_START = D["meta"].get("data_first_date", "")
KSD = D["meta"].get("ksd_lockup") == "yes"
PUBLIC = D["meta"].get("source") == "public"
N_IPO = done.loc[~done["Placebo"], "Code"].nunique()
SOURCE_NOTE = (("데이터: 금융위원회_주식시세정보, 한국예탁결제원_주식정보서비스·기업정보서비스(공공데이터포털). " if PUBLIC
                else "데이터: KRX 일별 시세·시가총액 공개 데이터셋. ")
               + ("과거 해제일·해제 물량·해제 주체는 예탁결제원 의무보호예수 현황에서 확인한 실제 값이며, 앞으로의 해제일은 표준 의무보유기간으로 추정했습니다."
                  if KSD else "해제일은 상장일과 표준 의무보유기간(1·3·6·12개월)으로 추정했습니다.")
               + (" CB·BW·제3자배정 증자 일정은 금융감독원 전자공시(OpenDART) 주요사항보고서에서 가져왔습니다." if HAS_DART else ""))
name_map = D["names"].set_index("Code")["Name"].to_dict()
name_map.update(ev.drop_duplicates("Code").set_index("Code")["Name"].to_dict())
if HAS_DART:
    name_map.update({k: v for k, v in DEV.drop_duplicates("Code").set_index("Code")["Name"].to_dict().items() if k not in name_map})

if "portfolio" not in st.session_state:
    # 데모용 기본 포트폴리오: 해제 예정 종목 중 등급이 다양한 5개
    demo = []
    for g in ["경계", "주의", "안전", "경계", "주의"]:
        cand = up[(up["grade"] == g) & (~up["Code"].isin(demo)) & (up["D"] >= 0)]
        if len(cand):
            demo.append(cand.iloc[0]["Code"])
    st.session_state["portfolio"] = demo
    st.session_state["portfolio_demo"] = list(demo)
if "ksd" not in st.session_state:
    st.session_state["ksd"] = None


def locked_now(code):
    """예탁결제원 기준 현재 보호예수로 묶여 있는 물량 (그룹별 주식수)"""
    L = D["locked"]
    if L is None:
        return None
    x = L[(L["Code"] == code) & (L["LockedQty"] > 0)]
    return None if x.empty else x


def unlock_ratio_for(row):
    """해제 물량 비율: ① 사용자가 올린 예탁원 CSV ② 예탁원 API 기준 현재 묶여 있는 물량 순으로 사용"""
    if pd.notna(row.get("custom_ratio", np.nan)) and row.get("custom_ratio"):
        return float(row["custom_ratio"])
    if is_dart(row):
        return float(row["unlock_ratio"]) if pd.notna(row.get("unlock_ratio")) else None
    if pd.notna(row.get("unlock_ratio", np.nan)):        # 공시(증권발행실적보고서·투자설명서)에서 읽은 이번 차수 해제 물량
        return float(row["unlock_ratio"])
    k = st.session_state["ksd"]
    if k is None:
        x = locked_now(row["Code"])
        return None if x is None else float(x["LockedQty"].sum() / row["stocks"])
    if k is None:
        return None
    m = k[(k["종목코드"] == row["Code"]) & ((k["해제일"] - row["EventDate"]).dt.days.abs() <= 7)]
    if m.empty:
        return None
    return float(m["해제주식수"].sum() / row["stocks"])


def ev_label(r):
    t = r.get("EventType", "신규 상장")
    if t == "신규 상장" or pd.isna(t):
        return lockup_label(r["LockupMonths"])
    return f"📄 {t} (공시)" if is_dart(r) else f"★ {t}"


def ev_tag(r):
    """짧은 표시: 상장 N개월 / 📄 CB 전환 / ★ 직접 입력"""
    t = r.get("EventType", "신규 상장")
    if t == "신규 상장" or pd.isna(t):
        return f"상장 {int(r['LockupMonths'])}개월"
    return ("📄 " if is_dart(r) else "★ ") + t


def badge(g):
    return f'<span class="lc-badge" style="background:{GRADE_COLOR.get(g, "#9CA3AF")}">{GRADE_EMOJI.get(g, "⚪")} {g}</span>'


def next_event(code):
    e = up[up["Code"] == code]
    return None if e.empty else e.iloc[0]


# ------------------------------------------------------------------ 이용자 맞춤 (투자 성향·플랜·보유 비중)
HORIZONS = {"단타 (1주 이내)": ("CAR_0_5", "해제 후 5거래일"), "스윙 (2~4주)": ("CAR_m5_10", "해제 전후 15거래일"),
            "중장기 (1개월 이상)": ("CAR_0_20", "해제 후 20거래일")}
for k_, v_ in {"profile": {"horizon": "스윙 (2~4주)", "tol": 10, "style": "균형형"}, "plans": {}, "holdings": {}}.items():
    if k_ not in st.session_state:
        st.session_state[k_] = v_


@st.cache_data(show_spinner=False)
def _sims_for(eid, _row, k=30):
    return sims_of(_row, k)


def personal_risk(e):
    """내 보유 기간·손실 허용폭 기준: 비슷한 과거 사례 30건 중 내 허용폭보다 크게 떨어진 비율"""
    prof = st.session_state["profile"]
    col, span = HORIZONS[prof["horizon"]]
    sims = _sims_for(f"{e['EventId']}|{e['EventDate']:%Y%m%d}|{e['LockupMonths']}", e)
    vals = sims[col].dropna()
    if vals.empty:
        return None
    prob = float((vals <= -prof["tol"] / 100).mean())
    pre = None
    sp = D["paths"][D["paths"]["EventId"].isin(sims["EventId"]) & D["paths"]["t"].isin([-20, -1])].pivot_table(index="EventId", columns="t", values="price_idx")
    if {-20, -1} <= set(sp.columns):
        pre = float((sp[-1] / sp[-20] - 1).mean())
    return dict(prob=prob, grade=e["grade"], span=span, n=len(vals), median=float(vals.median()), pre=pre)


def action_guide(g, prof):
    h = prof["horizon"]
    if prof.get("style") == "안정형" and g == "주의":
        g = "경계"
    elif prof.get("style") == "공격형" and g == "주의":
        return "평균 수준의 위험입니다. 해제일만 캘린더에 표시해 두세요."
    if g == "경계":
        return ("해제 전 비중 축소 또는 손절 기준을 미리 정해 두세요." if h.startswith("단타") else
                "해제일 전후 추가 매수는 미루고, 대응 플랜을 세워 두세요." if h.startswith("스윙") else
                "단기 출렁임이 클 수 있습니다. 장기 보유라면 분할 매수 기회로 볼지 미리 정해 두세요.")
    if g == "주의":
        return "해제일을 캘린더에 표시하고 거래량 급증 여부를 지켜보세요."
    return "내 기준으로는 부담이 크지 않은 편입니다. 일정만 확인해 두세요."


def plan_alerts():
    """대응 플랜 중 알림 시점에 들어온 것"""
    out = []
    for eid, pl in st.session_state["plans"].items():
        e = up[up["EventId"] == eid]
        if e.empty:
            continue
        e = e.iloc[0]
        if 0 <= e["D"] <= pl["remind"]:
            out.append((e, pl))
    return out


# ------------------------------------------------------------------ 메뉴 (4개 묶음)
NAV = {"내 종목": ["🏠 내 종목 진단", "📅 락업 캘린더", "🗺️ 오버행 지도"],
       "분석": ["🔍 종목 심층 분석", "🧪 시나리오 분석", "📊 시장 인사이트"],
       "내 계획": ["📝 대응 플랜", "🔁 매매 복기"],
       "서비스 소개": ["ℹ️ 서비스 소개·데이터"]}
PAGE_META = {
    "🏠 내 종목 진단": ("내 종목 진단", "보유 종목을 넣으면 다가오는 보호예수 해제와 리스크 등급을 신호등으로 알려드립니다."),
    "📅 락업 캘린더": ("락업 캘린더", "앞으로 다가오는 해제·전환 일정을 D-day와 등급으로 한눈에"),
    "🗺️ 오버행 지도": ("포트폴리오 오버행 지도", "내 계좌 전체에 다가오는 물량을 주 단위로 겹쳐 '위험 주간'을 찾습니다."),
    "🔍 종목 심층 분석": ("종목 심층 분석", "과거엔 어땠나 · 왜 이런 등급인가 · 물량은 얼마나 걸려 소화되나 · 1페이지 리포트"),
    "🧪 시나리오 분석": ("시나리오 분석", "\"만약 이런 물량이 풀린다면?\" 이슈를 직접 넣고 보수·중립·공격 시나리오를 비교합니다."),
    "📊 시장 인사이트": ("시장 인사이트", f"{DATA_START[:7]} 이후 신규 상장 {N_IPO}개 종목과 공시 물량 이벤트를 분석한 결과"),
    "📝 대응 플랜": ("대응 플랜 & 알림", "해제일 전에 행동을 정해 두면 당일의 감정적인 매매를 줄일 수 있습니다."),
    "🔁 매매 복기": ("내 매매 복기 리포트", "과거 매매에서 해제를 끼고 있던 거래와 '알았다면 아낄 수 있었던 금액'을 찾아드립니다."),
    "ℹ️ 서비스 소개·데이터": ("서비스 소개 · 데이터", "락업 체크가 해결하는 문제와 데이터, 요금제"),
}
NAV_ICON = {"내 종목": "💼", "분석": "🔍", "내 계획": "📝", "서비스 소개": "ℹ️"}
if st.session_state.get("_goto"):  # 다른 화면에서 '바로 가기' 버튼을 누른 경우
    _p = st.session_state.pop("_goto")
    _g = next(g for g, ps in NAV.items() if _p in ps)
    st.session_state["nav_group"] = _g
    st.session_state[f"nav_sub{list(NAV).index(_g)}"] = _p


def goto(p):
    st.session_state["_goto"] = p
    st.rerun()


with st.sidebar:
    st.markdown("## 🔒 락업 체크")
    st.caption("개인투자자용 보호예수 해제 리스크 코치")
    group = st.radio("메뉴", list(NAV), key="nav_group", format_func=lambda g: f"{NAV_ICON[g]}  {g}", label_visibility="collapsed")
    with st.expander("👤 내 투자 성향", expanded=False):
        prof = st.session_state["profile"]
        prof["horizon"] = st.radio("보통 보유 기간", list(HORIZONS), index=list(HORIZONS).index(prof["horizon"]))
        prof["tol"] = st.select_slider("견딜 수 있는 손실폭", [3, 5, 10, 15, 20], value=prof["tol"], format_func=lambda x: f"−{x}%")
        prof["style"] = st.radio("투자 스타일", ["안정형", "균형형", "공격형"], index=["안정형", "균형형", "공격형"].index(prof["style"]), horizontal=True)
        st.caption("이 기준으로 '내 기준 손실 확률'과 행동 가이드가 바뀝니다. 등급(신호등)은 모든 사용자에게 같습니다.")
    st.divider()
    _age = (TODAY - pd.Timestamp(DATA_DATE)).days if DATA_DATE else 0
    st.markdown(f"**시세 기준일** {DATA_DATE} ({_age}일 전)  \n**앞으로 30일 해제** {int(((up['D'] >= 0) & (up['D'] <= 30)).sum())}건")
    if _age > 10:
        st.warning("시세가 10일 넘게 갱신되지 않았습니다. 데이터 수집 노트북을 다시 실행해 주세요.")
    if st.session_state["ksd"] is not None:
        st.success(f"예탁결제원 데이터 {len(st.session_state['ksd'])}건 반영 중")
    st.divider()
    if st.button("로그아웃", width="stretch"):
        st.session_state["auth_ok"] = False
        st.rerun()

with st.container(key="lc_head"):
    if len(NAV[group]) > 1:
        page = st.radio("화면", NAV[group], key=f"nav_sub{list(NAV).index(group)}", horizontal=True, label_visibility="collapsed",
                        format_func=lambda p_: p_.split(" ", 1)[1])
    else:
        page = NAV[group][0]
    _t, _sub = PAGE_META[page]
    _pf = st.session_state["profile"]
    st.markdown(f'<div class="lc-ht"><div class="lc-tt"><div class="lc-crumb">{NAV_ICON[group]} {group}</div><h1>{_t}</h1><p>{_sub}</p></div>'
                  f'<div class="lc-chips"><span>👤 {_pf["horizon"].split(" (")[0]} · 손실 허용 −{_pf["tol"]}% · {_pf["style"]}</span>'
                  f'<span>📅 시세 기준 {DATA_DATE}</span><span>⏰ 30일 내 해제 {int(((up["D"] >= 0) & (up["D"] <= 30)).sum())}건</span></div></div>',
                  unsafe_allow_html=True)


def footer():
    st.markdown(f'<div class="lc-disc">⚠️ {DISCLAIMER} {SOURCE_NOTE}</div>', unsafe_allow_html=True)


# ================================================================== 1. 내 종목 진단
if page == "🏠 내 종목 진단":
    opts = sorted(set(D["names"]["Code"]) | set(up["Code"]))
    pf = st.multiselect("보유 종목 (이름으로 검색)", opts, default=[c for c in st.session_state["portfolio"] if c in opts],
                        format_func=lambda c: f"{name_map.get(c, c)} ({c})")
    with st.expander("📂 증권사 잔고 CSV로 한 번에 불러오기"):
        up_file = st.file_uploader("CSV 업로드", type="csv", help="'종목코드' 열이 있는 CSV (예: 증권사 잔고 내보내기)")
    if up_file is not None:
        try:
            u = pd.read_csv(up_file, dtype=str)
            col = [c for c in u.columns if "코드" in c or c.lower() == "code"][0]
            add = [c.strip().zfill(6) for c in u[col].dropna()]
            pf = list(dict.fromkeys(pf + [c for c in add if c in opts]))
            st.success(f"{len(add)}개 종목을 불러왔습니다.")
        except Exception:
            st.error("CSV에서 '종목코드' 열을 찾지 못했습니다.")
    st.session_state["portfolio"] = pf
    if pf and pf == st.session_state.get("portfolio_demo"):
        st.info("👋 지금은 **체험용 예시 종목 5개**가 담겨 있습니다. 위 칸에서 지우고 내 종목 이름을 검색해 넣어 보세요.")
    with st.expander("💡 해제 예정 종목 빠르게 담기"):
        quick = up[up["D"] >= 0].head(30)
        pick = st.multiselect("앞으로 30일 안에 해제가 몰린 종목", quick["Code"].unique(), format_func=lambda c: f"{name_map.get(c, c)} ({c})")
        if st.button("포트폴리오에 추가") and pick:
            st.session_state["portfolio"] = list(dict.fromkeys(pf + pick)); st.rerun()

    for e_, pl_ in plan_alerts():
        st.warning(f"🔔 **{e_['Name']} 해제 {dday_str(e_['D'])}** · 내 대응 플랜: **{pl_['summary']}**" + (f" · 메모: {pl_['memo']}" if pl_.get("memo") else ""))
    if not pf:
        st.info("종목을 추가하면 진단 결과가 표시됩니다.")
    else:
        prof = st.session_state["profile"]
        rows = [(c, next_event(c)) for c in pf]
        has = [(c, e) for c, e in rows if e is not None]
        cnt = pd.Series([e["grade"] for _, e in has]).value_counts()
        strip = (f'<div class="lc-strip"><div>보유 종목<b>{len(pf)}개</b></div><div>🔴 경계<b>{cnt.get("경계", 0)}개</b></div>'
                 f'<div>🟡 주의<b>{cnt.get("주의", 0)}개</b></div><div>30일 내 해제<b>{sum(1 for _, e in has if 0 <= e["D"] <= 30)}건</b></div></div>')
        # ---------- 한눈에 보기: 리스크 게이지 하나 (가장 주의할 종목이 먼저)
        cands = [e for _, e in has if e["D"] >= 0]
        if cands:
            prs = {e["EventId"]: personal_risk(e) for e in cands}
            sev = {"경계": 2, "주의": 1, "안전": 0}
            order_ = sorted(cands, key=lambda e: (-sev.get(e["grade"], 0), -(prs[e["EventId"]]["prob"] if prs[e["EventId"]] else 0)))
            gsel = st.selectbox("🎯 가장 주의할 종목부터", [e["EventId"] for e in order_], key="gauge_sel",
                                format_func=lambda x: next(f"{e['Name']} · {dday_str(e['D'])} · {ev_label(e).split(' (')[0]}" for e in order_ if e["EventId"] == x))
            ge = next(e for e in order_ if e["EventId"] == gsel)
            gp = prs[gsel]
            if gp:
                g1, g2 = st.columns([1.3, 1])
                g1.plotly_chart(gauge_fig(gp["prob"] * 100, GRADE_COLOR.get(ge["grade"], "#1B2A41"), f"{ge['Name']} · 내 기준 −{prof['tol']}% 이상 손실 확률"), width="stretch")
                with g2:
                    st.write("")
                    st.markdown(f"### {badge(ge['grade'])}", unsafe_allow_html=True)
                    st.markdown(f"**{dday_str(ge['D'])}** · {ge['EventDate']:%Y-%m-%d} · {ev_label(ge)}")
                    st.markdown(f"비슷한 과거 사례 {gp['n']}건 중 <b>{gp['prob'] * 100:.0f}%</b>가 {gp['span']} 동안 −{prof['tol']}% 넘게 떨어졌습니다.", unsafe_allow_html=True)
                    if gp.get("pre") is not None and gp["pre"] < -0.01 and ge["D"] >= 0:
                        st.markdown(f"📡 <b>조기 경보</b> · 이 사례들은 해제 <b>20거래일 전부터 전날까지</b> 이미 평균 {gp['pre'] * 100:+.1f}% 움직였습니다. 해제일 당일보다 지금부터 대비하는 게 좋습니다.",
                                    unsafe_allow_html=True)
                    st.info(action_guide(ge["grade"], prof))
                with st.expander("📊 자세히 보기 (과거 사례 흐름 · 거래량 · 조건별 비교)"):
                    sims_g = _sims_for(f"{ge['EventId']}|{ge['EventDate']:%Y%m%d}|{ge['LockupMonths']}", ge)
                    sp_g = D["paths"][D["paths"]["EventId"].isin(sims_g["EventId"])]
                    st.markdown(f"**① 비슷한 과거 사례 {K_SIM}건의 해제 전후 주가 흐름** · 주황 점이 지금 이 종목의 위치입니다.")
                    st.plotly_chart(band_fig(sp_g, int(ge["D"])), width="stretch")
                    v1, v2 = st.columns(2)
                    v1.plotly_chart(volume_fig(ge, sims_g, unlock_ratio_for(ge)), width="stretch")
                    v2.plotly_chart(cond_fig_dart(ge, D["dcond"]) if is_dart(ge) else cond_fig(ge, done), width="stretch")
                    png = report_card_png(ge, gp, prof, sp_g, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"))
                    st.download_button("🖼️ 종목 리포트 카드 내려받기 (PNG)", png, f"lockup_card_{ge['Code']}.png", "image/png", width="stretch")
        st.markdown(strip, unsafe_allow_html=True)
        st.write("")
        cols = st.columns(3)
        for i, (c, e) in enumerate(rows):
            with cols[i % 3]:
                if e is None:
                    st.markdown(f'<div class="lc-card"><div class="name">{name_map.get(c, c)}</div><div class="sub">{c}</div>'
                                f'<p style="margin-top:8px">{badge("해당 없음")}</p><div class="sub">앞으로 1년 안에 예정된 상장 의무보유 해제나 '
                                f'공시상 CB 전환·BW 행사·제3자배정 증자 물량이 없습니다.</div></div>',
                                unsafe_allow_html=True)
                    continue
                r = unlock_ratio_for(e)
                extra = (f" · 물량 발행주식의 {r * 100:.1f}%" + (" (공시)" if is_dart(e) or pd.notna(e.get("unlock_ratio", np.nan)) else " (예탁원)")) if r else ""
                st.markdown(f'<div class="lc-card"><div class="name">{e["Name"]}</div><div class="sub">{c} · {e["Market"]} · {fmt_eok(e["mcap_eok"])}</div>'
                            f'<p style="margin:8px 0 0 0">{badge(e["grade"])}</p>'
                            f'<div class="lc-dday">{dday_str(e["D"])}</div>'
                            f'<div class="sub">{e["EventDate"]:%Y-%m-%d} · {ev_label(e)}{extra}</div>'
                            + (f'<div class="lc-me">👤 내 기준 −{prof["tol"]}% 이상 손실 확률 <b>{pr["prob"] * 100:.0f}%</b>'
                               f'<br><span>{pr["span"]} · 유사 사례 {pr["n"]}건 · {action_guide(e["grade"], prof)}</span></div>' if (pr := personal_risk(e)) else "")
                            + '</div>',
                            unsafe_allow_html=True)
                if st.button("심층 분석 보기 →", key=f"go_{c}", width="stretch"):
                    st.session_state["detail_code"] = c
                    goto("🔍 종목 심층 분석")
                st.write("")
        st.markdown('<div class="lc-note">🟢 안전: 과거 비슷한 조건에서 큰 하락이 드물었음 · 🟡 주의: 평균 수준 · 🔴 경계: 과거 비슷한 조건에서 '
                    '해제 전후 시장보다 10% 넘게 떨어진 사례가 많았음. 등급은 미래를 단정하지 않으며 과거 통계에 따른 상대적 위치입니다. '
                    '내 기준 손실 확률은 왼쪽 \'내 투자 성향\'에 따라 사람마다 다릅니다.</div>',
                    unsafe_allow_html=True)
    footer()

# ================================================================== 2. 락업 캘린더
elif page == "📅 락업 캘린더":
    c1, c2, c3, c4 = st.columns([1.1, 1.3, 1.2, 1.4])
    scope = c1.radio("범위", ["내 종목만", "전체 시장"], horizontal=True, index=1 if not st.session_state["portfolio"] else 0)
    horizon = c2.select_slider("기간", options=[7, 14, 30, 60, 90, 180, 365], value=90, format_func=lambda x: f"{x}일")
    grades = c3.multiselect("등급", ["경계", "주의", "안전"], default=["경계", "주의", "안전"])
    types = sorted(up["EventType"].unique(), key=lambda t: (t != "신규 상장", t))
    tsel = c4.multiselect("이슈 종류", types, default=types)
    cal = up[(up["D"] <= horizon) & up["grade"].isin(grades) & up["EventType"].isin(tsel)].copy()
    cal["구분"] = [ev_tag(r) for _, r in cal.iterrows()]
    st.caption("📄 = 전자공시(OpenDART)로 확인한 CB 전환·BW 행사·제3자배정 증자 물량 · ★ = 직접 입력한 이슈 (시나리오 분석 또는 CSV 업로드)")
    if scope == "내 종목만":
        cal = cal[cal["Code"].isin(st.session_state["portfolio"])]
    if cal.empty:
        st.info("조건에 맞는 해제 일정이 없습니다.")
    else:
        yorder = [f"상장 {m}개월" for m in (1, 3, 6, 12)] + sorted(c for c in cal["구분"].unique() if not c.startswith("상장"))
        fig = px.scatter(cal, x="EventDate", y="구분", size=np.sqrt(cal["mcap_eok"]), color="grade",
                         color_discrete_map=GRADE_COLOR, hover_name="Name", category_orders={"구분": yorder, "grade": ["경계", "주의", "안전"]},
                         hover_data={"EventDate": "|%Y-%m-%d", "mcap_eok": ":,.0f", "구분": False, "grade": False},
                         labels={"EventDate": "해제 예정일", "구분": "", "grade": "등급", "mcap_eok": "시총(억)"})
        fig.add_vline(x=TODAY, line_dash="dash", line_color="#9CA3AF")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), legend_title_text="", plot_bgcolor="#FAFBFD")
        st.plotly_chart(fig, width="stretch")
        tbl = cal.assign(
            D_day=cal["D"].apply(dday_str), 등급=cal["grade"].map(lambda g: f"{GRADE_EMOJI[g]} {g}"),
            해제일=cal["EventDate"].dt.strftime("%m/%d"),
            차수=[ev_tag(r) for _, r in cal.iterrows()],
            시가총액=cal["mcap_eok"].map(fmt_eok), 일평균거래대금=cal["avg_amount_eok_20d"].map(lambda x: f"{x:,.1f}억"))
        st.dataframe(tbl[["D_day", "Name", "등급", "해제일", "차수", "시가총액", "일평균거래대금"]]
                     .rename(columns={"D_day": "D-day", "Name": "종목명", "차수": "이슈", "일평균거래대금": "하루 거래대금"}),
                     hide_index=True, width="stretch", height=420,
                     column_config={"D-day": st.column_config.TextColumn(width="small"), "해제일": st.column_config.TextColumn(width="small"),
                                    "등급": st.column_config.TextColumn(width="small")})
        st.download_button("📥 캘린더 CSV 다운로드", tbl.to_csv(index=False).encode("utf-8-sig"), "lockup_calendar.csv", "text/csv")
    footer()

# ================================================================== 3. 종목 심층 분석
elif page == "🔍 종목 심층 분석":
    cand = up.drop_duplicates("Code")
    codes = list(cand["Code"])
    default = st.session_state.get("detail_code")
    pf_codes = [c for c in st.session_state["portfolio"] if c in codes]
    order = list(dict.fromkeys(([default] if default in codes else []) + pf_codes + codes))
    code = st.selectbox("분석할 종목 (해제 예정 종목)", order, format_func=lambda c: f"{name_map.get(c, c)} ({c})")
    evs = up[up["Code"] == code]
    if len(evs) > 1:
        eid = st.radio("해제 이벤트", evs["EventId"], horizontal=True,
                       format_func=lambda x: f"{ev_label(evs.set_index('EventId').loc[x]).split(' (')[0]} ({evs.set_index('EventId').loc[x, 'EventDate']:%m/%d})")
        row = evs.set_index("EventId").loc[eid].copy(); row["EventId"] = eid
    else:
        row = evs.iloc[0]

    a, b, c_, d_ = st.columns(4)
    a.markdown(f"**리스크 등급**<br>{badge(row['grade'])}", unsafe_allow_html=True)
    b.metric("해제 예정", dday_str(row["D"]), f"{row['EventDate']:%Y-%m-%d}", delta_color="off", delta_arrow="off")
    if is_dart(row):
        c_.metric("이슈 종류", f"📄 {row['EventType']}", f"발행주식의 {row['unlock_ratio'] * 100:.1f}%" if pd.notna(row.get("unlock_ratio")) else "공시 기준",
                  delta_color="off", delta_arrow="off")
    elif row.get("EventType", "신규 상장") == "신규 상장":
        c_.metric("해제 차수", f"{int(row['LockupMonths'])}개월", lockup_label(row['LockupMonths']).split("(")[1][:-1], delta_color="off", delta_arrow="off")
    else:
        c_.metric("이슈 종류", "★ 직접 입력", row["EventType"], delta_color="off", delta_arrow="off")
    d_.metric("시가총액", fmt_eok(row["mcap_eok"]), (f"최근 6개월 {row['ret_120d'] * 100:+.0f}%" if is_dart(row) else f"상장 후 {row['runup_since_list'] * 100:+.0f}%"),
              delta_color="off", delta_arrow="off")

    k = K_SIM
    sims = sims_of(row)
    sim_paths = D["paths"][D["paths"]["EventId"].isin(sims["EventId"])]
    shap_df, base = explain(row, bundle_of(row))
    reasons = [reason_sentence(r.feature, r.value, r.shap) for r in shap_df.itertuples()] if shap_df is not None else []

    t1, t2, t3, t4 = st.tabs(["📈 과거엔 어땠나", "💡 왜 이런 등급인가", "⚖️ 물량 소화 시뮬레이션", "📄 리포트"])
    with t1:
        n_big = int((sims["CAR_m5_10"] <= -0.10).sum())
        st.markdown(f"조건(시가총액, 최근 주가 흐름, 주가 출렁임, 거래 활발도 등)이 가장 비슷한 과거 **{k}건**의 해제 사례입니다. "
                    f"이 중 **{n_big}건**이 해제 전후(−5~+10거래일) 시장보다 10% 넘게 떨어졌고, 시장 대비 평균 수익률은 **{sims['CAR_m5_10'].mean() * 100:+.1f}%** 였습니다.")
        st.plotly_chart(band_fig(sim_paths, int(row["D"]), height=400), width="stretch")
        st.caption("진한 선은 30건의 평균, 진한 띠는 가운데 절반(50%), 옅은 띠는 80%가 지나간 범위입니다. 주황 점은 지금 이 종목의 위치입니다.")
        stbl = sims.assign(해제일=sims["EventDate"].dt.strftime("%Y-%m-%d"), 차수=[ev_tag(r_) for _, r_ in sims.iterrows()],
                           시가총액=sims["mcap_eok"].map(fmt_eok), 유사도=sims["similarity"].round(0),
                           초과수익=(sims["CAR_m5_10"] * 100).round(1), 해제후20일=(sims["CAR_0_20"] * 100).round(1))
        scols = ["Name", "해제일", "차수", "시가총액", "유사도", "초과수익", "해제후20일"]
        if KSD and "main_holder" in sims:
            stbl["해제 주체"] = sims["main_holder"].fillna("-")
            stbl["해제 물량(%)"] = (sims["unlock_ratio"] * 100).round(1)
            scols = scols[:3] + ["해제 주체", "해제 물량(%)"] + scols[3:]
        st.dataframe(stbl[scols]
                     .rename(columns={"Name": "종목", "초과수익": "시장 대비 −5~+10일(%)", "해제후20일": "시장 대비 0~+20일(%)"}),
                     hide_index=True, width="stretch")
    with t2:
        if shap_df is None:
            st.warning("설명 모듈을 불러오지 못했습니다.")
        else:
            st.markdown(f"AI 모델이 이 종목을 **{row['grade']}** 으로 분류한 이유입니다. 빨간 막대는 위험을 높인 요인, 초록 막대는 낮춘 요인입니다.")
            sd = shap_df.iloc[::-1]
            fig = go.Figure(go.Bar(x=sd["shap"], y=sd["name"], orientation="h",
                                   marker_color=np.where(sd["shap"] > 0, "#D9483B", "#2E9E5B"),
                                   hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="← 위험을 낮춘 정도 · 위험을 높인 정도 →", plot_bgcolor="#FAFBFD")
            st.plotly_chart(fig, width="stretch")
            st.markdown("**쉬운 말로 풀면**")
            for r in reasons[:5]:
                st.markdown(f"- {r}")
            p = row["risk_score"]
            st.caption("등급은 모델 점수를 과거 해제 사례 전체와 비교해 하위 40%는 안전, 상위 25%는 경계, 나머지는 주의로 나눈 것입니다. 미래 하락 확률이 아니라 상대적인 위치입니다.")
    with t3:
        r_ksd = unlock_ratio_for(row)
        from_doc = (not is_dart(row)) and pd.notna(row.get("unlock_ratio", np.nan))
        if r_ksd and from_doc:
            ir, mr = row.get("inst_ratio"), row.get("major_ratio")
            parts = [f"기관 의무보유확약 {ir * 100:.2f}%" if pd.notna(ir) else None,
                     f"기존 주주 보호예수 {mr * 100:.2f}%" if pd.notna(mr) else None]
            st.success(f"공시 기준 이번 차수에 풀리는 물량: 상장주식수의 {r_ksd * 100:.2f}% ({' · '.join(p for p in parts if p)})")
            st.caption("출처: 증권발행실적보고서 '기관투자자 의무보유확약기간별 배정현황', 투자설명서 '매각제한(보호예수)' 표 · OpenDART 공시 원문")
        elif r_ksd:
            st.success(f"예탁결제원 기준 현재 보호예수로 묶여 있는 물량: 상장주식수의 {r_ksd * 100:.2f}% (해제 시 최대 매도 가능 물량)")
            lk = locked_now(row["Code"])
            if lk is not None:
                lk = lk.assign(비율=lk["LockedQty"] / row["stocks"] * 100)
                fig = px.bar(lk, x="비율", y="Group", orientation="h", text=lk["비율"].round(1).astype(str) + "%",
                             color="Group", color_discrete_sequence=["#1B2A41", "#2C4A6E", "#F2A93B", "#7A8CA5", "#B8C4D6"],
                             labels={"비율": "상장주식수 대비(%)", "Group": ""})
                fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, plot_bgcolor="#FAFBFD")
                st.markdown("**누가 묶여 있나 (보호예수 사유별)**")
                st.plotly_chart(fig, width="stretch")
        ratio = st.slider("해제 물량 (상장주식수 대비 %)", 0.5, 50.0, float(round(r_ksd * 100, 1)) if r_ksd else 10.0, 0.5,
                          help="공시에서 읽은 이번 차수 물량(또는 예탁결제원 보호예수 잔량)이 있으면 자동으로 들어갑니다. 없으면 가정값입니다.") / 100
        sell = st.slider("해제 물량 중 실제로 매도될 비율 (%)", 10, 100, 100, 10, help="100%는 전량 매도라는 최악의 경우입니다.") / 100
        days, vol_days, npool = digestion(row, pool_of(row), ratio * sell)
        x1, x2 = st.columns([1, 1.3])
        with x1:
            st.metric("해제 물량 = 최근 일평균 거래량의", f"{vol_days:,.1f}일치")
            st.markdown(f"해제 물량 **{ratio * row['stocks'] * sell:,.0f}주** ({fmt_eok(ratio * sell * row['mcap_eok'])} 상당)")
            st.caption(f"비교 기준: 시가총액이 비슷한 과거 해제 사례 {npool}건의 '해제 직후 5거래일 일평균 거래량'")
        with x2:
            fig = go.Figure(go.Bar(x=list(days.keys()), y=list(days.values()), marker_color=["#D9483B", "#F2A93B", "#2E9E5B", "#2C4A6E"],
                                   text=[f"{v:,.1f}일" for v in days.values()], textposition="outside"))
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="물량 소화 예상 일수", plot_bgcolor="#FAFBFD")
            st.plotly_chart(fig, width="stretch")
        st.markdown('<div class="lc-note">물량 소화 일수 = 매도 가능 물량 ÷ 과거 비슷한 규모 종목의 해제 직후 실제 일평균 거래량. '
                    '임의의 매도 비율 가정 대신 실제 거래량 분포(하위 25%·중앙값·상위 25%)를 기준으로 범위를 보여줍니다.</div>', unsafe_allow_html=True)
    with t4:
        top = shap_df.iloc[0]["name"] if shap_df is not None else "-"
        n_big = int((sims["CAR_m5_10"] <= -0.10).sum())
        what = (f"공시상 {row['EventType']} 물량(발행주식의 {row['unlock_ratio'] * 100:.1f}%)이 시장에 나올 수 있는 시점입니다. " if is_dart(row) and pd.notna(row.get("unlock_ratio"))
                else f"공시상 {row['EventType']} 물량이 시장에 나올 수 있는 시점입니다. " if is_dart(row)
                else f"{('상장 ' + str(int(row['LockupMonths'])) + '개월 차') if row.get('EventType', '신규 상장') == '신규 상장' else ('직접 입력한 ' + row['EventType'] + ' 이슈로')} 의무보유 해제가 예정되어 있습니다. ")
        summary = (f"{row['Name']}은(는) {row['EventDate']:%Y년 %m월 %d일}({dday_str(row['D'])})에 " + what +
                   f"조건이 비슷한 과거 해제 사례 {k}건 중 {n_big}건에서 해제 전후 시장 대비 10% 이상 하락했고, "
                   f"시장 대비 평균 수익률은 {sims['CAR_m5_10'].mean() * 100:+.1f}%였습니다. 등급에 가장 크게 작용한 요인은 '{top}'입니다. "
                   f"현재 리스크 등급은 '{row['grade']}'입니다.")
        dig_text = (f"해제 물량을 상장주식수의 {ratio * 100:.1f}%{('(공시 기준)' if from_doc else '(예탁결제원 보호예수 잔량 기준)') if r_ksd else '(가정값)'}, 매도 비율 {sell * 100:.0f}%로 놓으면 "
                    f"최근 일평균 거래량의 {vol_days:,.1f}일치이며, 과거 비슷한 규모 종목의 해제 직후 거래량 기준으로 "
                    + ", ".join(f"{k_} {v:,.1f}일" for k_, v in days.items()) + " 정도면 소화됩니다.")
        st.markdown("**쉬운 말 요약**")
        st.info(summary)
        try:
            from lib.report import build_pdf
            pdf = build_pdf(row, int(row["D"]), reasons, sims, sim_paths, dig_text, summary, SOURCE_NOTE)
            st.download_button("📄 1페이지 PDF 리포트 다운로드", pdf, f"lockup_report_{row['Code']}.pdf", "application/pdf",
                               type="primary", width="stretch")
        except Exception as ex:
            st.error(f"PDF 생성 중 오류가 발생했습니다: {ex}")
    footer()

# ================================================================== 4. 시나리오 분석
elif page == "🧪 시나리오 분석":
    ISSUES = {"신규 상장 의무보유 해제": None, "유상증자 제3자배정 주식 해제": 12, "CB·BW 전환 주식 출회": 12,
              "최대주주·특수관계인 지분 매각": 12, "기타 (직접 정의)": 12}
    st.markdown("#### ① 분석 대상")
    mode = st.radio("분석 대상", ["실제 종목", "가상의 회사"], horizontal=True, label_visibility="collapsed")
    if mode == "실제 종목":
        latest = ev[~ev["Placebo"]].dropna(subset=bundle["features"]).sort_values("FeatureDate").drop_duplicates("Code", keep="last")
        codes = list(latest["Code"])
        order = list(dict.fromkeys([c for c in st.session_state["portfolio"] if c in codes] + codes))
        code = st.selectbox("종목", order, format_func=lambda c: f"{name_map.get(c, c)} ({c})", key="sc_code")
        base = latest.set_index("Code").loc[code].copy(); base["Code"] = code
        st.caption(f"{base['FeatureDate']:%Y-%m-%d} 시세 기준: 시가총액 {fmt_eok(base['mcap_eok'])} · 주가 출렁임(연간 기준) {base['vol_20d'] * 100:.0f}% · "
                   f"하루에 상장주식의 {base['turnover_20d'] * 100:.1f}%가 거래 · 상장 후 주가 {base['runup_since_list'] * 100:+.0f}%")
        name = name_map.get(code, code)
    else:
        v1, v2, v3, v4 = st.columns(4)
        mkt = v1.selectbox("시장", ["KOSDAQ", "KOSPI"])
        mcap = v2.number_input("시가총액 (억 원)", 50.0, 500000.0, 3000.0, 100.0)
        price = v3.number_input("현재 주가 (원)", 100.0, 3000000.0, 20000.0, 500.0)
        turn = v4.number_input("하루 거래 비율 (%)", 0.05, 50.0, 2.0, 0.1, help="하루 거래량 ÷ 상장주식수 (회전율)")
        w1, w2, w3, w4 = st.columns(4)
        vol = w1.number_input("주가 출렁임 (연간 변동성 %)", 10.0, 300.0, 60.0, 5.0, help="보통 대형주 20~30%, 신규 상장 중소형주 60~150%")
        runup = w2.number_input("상장(또는 기준일) 후 수익률 (%)", -90.0, 1000.0, 20.0, 5.0)
        dd = w3.number_input("고점 대비 하락폭 (%)", -95.0, 0.0, -20.0, 5.0)
        r20 = w4.number_input("최근 20일 수익률 (%)", -60.0, 200.0, 0.0, 1.0)
        stocks = mcap * 1e8 / price
        base = pd.Series(dict(Code="VIRTUAL", Name="가상의 회사", log_mcap=np.log10(mcap * 1e8), mcap_eok=mcap, kosdaq=float(mkt == "KOSDAQ"),
                              runup_since_list=runup / 100, ret_20d=r20 / 100, vol_20d=vol / 100, turnover_20d=turn / 100,
                              log_turnover=np.log10(turn / 100), drawdown_from_peak=dd / 100, mkt_ret_20d=0.0,
                              stocks=stocks, avg_volume_20d=stocks * turn / 100, last_close=price))
        name = "가상의 회사"

    st.markdown("#### ② 이슈 입력")
    i1, i2, i3 = st.columns([1.4, 1, 1])
    issue = i1.selectbox("이슈 종류", list(ISSUES))
    when = i2.date_input("예상 발생일", date.today() + timedelta(days=30))
    if ISSUES[issue] is None:
        lm = i3.selectbox("해제 차수", [1, 3, 6, 12], index=2, format_func=lambda m: f"상장 {m}개월 차")
    else:
        lm = ISSUES[issue]
        i3.text_input("모델 근사 차수", "1년 보호예수 해제 (12개월)", disabled=True)
    q1, q2 = st.columns(2)
    unit = q1.radio("물량 입력 방식", ["상장주식수 대비 %", "주식 수"], horizontal=True)
    if unit == "주식 수":
        shares = q2.number_input("풀리는 주식 수", 1000.0, float(base["stocks"]) * 2, float(round(base["stocks"] * 0.1, -3)), 10000.0)
        ratio = shares / base["stocks"]
    else:
        ratio = q2.slider("풀리는 물량 (상장주식수 대비 %)", 0.5, 60.0, 10.0, 0.5) / 100
    m1, m2, m3, m4 = st.columns(4)
    mood = m1.slider("시장 분위기 (지수 최근 20일 %)", -15.0, 15.0, float(round(base["mkt_ret_20d"] * 100, 1)), 0.5) / 100
    s_low = m2.number_input("보수 시나리오 매도 비율 (%)", 0, 100, 20, 5)
    s_mid = m3.number_input("중립 시나리오 매도 비율 (%)", 0, 100, 50, 5)
    s_high = m4.number_input("공격 시나리오 매도 비율 (%)", 0, 100, 80, 5)
    DART_ISSUE = {"유상증자 제3자배정 주식 해제": "유상증자 제3자배정", "CB·BW 전환 주식 출회": "CB 전환"}
    use_d = HAS_DART and issue in DART_ISSUE
    conv = 0
    if use_d and DART_ISSUE[issue] == "CB 전환":
        conv = st.number_input("전환가 (원, 선택)", 0, 10_000_000, 0, 100,
                               help="입력하면 '전환가 대비 현재 주가'가 모델에 반영됩니다. 주가가 전환가보다 높을수록 전환 후 매도 유인이 큽니다.")
    if use_d:
        st.caption(f"전자공시(OpenDART)의 CB·BW·제3자배정 증자 이벤트 {D['dmetrics']['n_event']:,}건으로 학습한 '증자·전환 모델'({D['dmetrics']['model_name']})로 계산합니다.")
    elif ISSUES[issue] is not None:
        st.caption("모델은 신규 상장 해제 데이터로 학습되어, 이 이슈는 성격이 가장 비슷한 '1년 보호예수 해제(12개월 차)'로 근사합니다.")

    row = base.copy()
    row["LockupMonths"], row["mkt_ret_20d"], row["EventDate"] = lm, mood, pd.Timestamp(when)
    if use_d:
        px_now = row["mcap_eok"] * 1e8 / row["stocks"]
        dt_ = DART_ISSUE[issue]
        row["Source"], row["EventType"], row["LockupMonths"] = "공시", dt_, np.nan
        row["ret_120d"] = (DLATEST.loc[code, "ret_120d"] if mode == "실제 종목" and code in DLATEST.index else row.get("runup_since_list", 0.0))
        row["unlock_ratio"] = ratio
        row["log_unlock_days"] = np.log10(np.clip(ratio * row["stocks"] / max(float(row["avg_volume_20d"]), 1), 0.01, 1000))
        row["moneyness"] = np.clip(px_now / conv - 1, -0.9, 5) if conv else np.nan
        row["is_cb"], row["is_bw"], row["is_pi"] = int(dt_ == "CB 전환"), 0, int(dt_ == "유상증자 제3자배정")
    bdl = bundle_of(row)
    score = float(bdl["model"].predict_proba(row[bdl["features"]].astype(float).to_frame().T)[:, 1][0])
    grade = grade_of(score, bdl)
    sims = sims_of(row)
    sim_paths = D["paths"][D["paths"]["EventId"].isin(sims["EventId"])]
    big = (sims["CAR_m5_10"] <= -0.10).mean()
    _prof = st.session_state["profile"]
    _hv = sims[HORIZONS[_prof["horizon"]][0]].dropna()
    my_prob = float((_hv <= -_prof["tol"] / 100).mean()) if len(_hv) else np.nan
    sig_d = row["vol_20d"] / np.sqrt(252)
    adv = max(float(row["avg_volume_20d"]), 1.0)
    rows = []
    for lbl, s in [("보수", s_low), ("중립", s_mid), ("공격", s_high)]:
        q = ratio * row["stocks"] * s / 100
        d_ = q / adv
        amt = ratio * s / 100 * row["mcap_eok"]
        rows.append({"시나리오": lbl, "매도": f"{s}%", "물량(주)": f"{q:,.0f}", "금액": fmt_eok(amt) if amt >= 10 else f"{amt:.1f}억 원",
                     "거래량 대비": f"{d_:,.1f}일치", "추가 가격 압력(추정)": -min(sig_d * np.sqrt(d_), 0.6) * 100})
    sc = pd.DataFrame(rows)

    st.markdown("#### ③ 분석 결과")
    r1, r2, r3, r4 = st.columns(4)
    r1.markdown(f"**리스크 등급**<br>{badge(grade)}", unsafe_allow_html=True)
    r2.metric("내 기준 손실 확률", f"{my_prob * 100:.0f}%", f"−{_prof['tol']}% 이상 · {_prof['horizon'].split(' ')[0]}", delta_color="off", delta_arrow="off")
    r3.metric("유사 사례 큰 하락 비율", f"{big * 100:.0f}%", f"{len(sims)}건 중 · 시장보다 −10%", delta_color="off", delta_arrow="off")
    r4.metric("유사 사례 시장 대비 수익률", f"{sims['CAR_m5_10'].mean() * 100:+.1f}%", "−5~+10거래일 평균", delta_color="off", delta_arrow="off")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = go.Figure(go.Bar(x=sc["시나리오"], y=sc["추가 가격 압력(추정)"], marker_color=["#8FB3DE", "#4F7CB0", "#1B2A41"],
                               text=[f"{v:.1f}%" for v in sc["추가 가격 압력(추정)"]], textposition="outside"))
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="#FAFBFD", yaxis_title="추가 가격 압력 (%)",
                          title=dict(text="시나리오별 매도 물량의 가격 압력 (시장충격 제곱근 법칙)", font=dict(size=14)))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.dataframe(sc.assign(**{"추가 가격 압력(추정)": sc["추가 가격 압력(추정)"].round(1).astype(str) + "%"}).rename(columns={"추가 가격 압력(추정)": "가격 압력"}), hide_index=True, width="stretch")
        shap_df, _ = explain(row, bdl)
        if shap_df is not None:
            st.markdown("**등급에 크게 작용한 요인**")
            for r in shap_df.head(3).itertuples():
                st.markdown(f"- {reason_sentence(r.feature, r.value, r.shap)}")
    st.markdown('<div class="lc-note">가격 압력 = 일간 변동성 × √(매도 물량 ÷ 평소 일평균 거래량). 대량 주문의 시장충격을 설명하는 제곱근 법칙(square-root law)에 따른 이론 추정치이며, '
                '매도 비율은 사용자가 정한 가정입니다. 리스크 등급과 유사 사례는 실제 과거 해제 데이터에 근거합니다.</div>', unsafe_allow_html=True)

    scen_fan = [(r_["시나리오"], -r_["추가 가격 압력(추정)"] / 100, float(r_["거래량 대비"].replace("일치", "").replace(",", ""))) for _, r_ in sc.iterrows()]
    st.plotly_chart(fan_fig(sim_paths, scen_fan), width="stretch")
    st.caption("각 시나리오의 가격 압력이 매도 물량을 소화하는 기간 동안 점점 반영되고, 이후 일부 회복된다고 가정한 경로입니다. 점선은 비슷한 과거 사례의 평균 흐름입니다.")
    if "scenarios" not in st.session_state:
        st.session_state["scenarios"] = []
    b1, b2, b3 = st.columns([1, 1, 0.8])
    if b2.button("📅 내 캘린더에 이 이슈 추가", width="stretch", disabled=(mode != "실제 종목"),
                 help="실제 종목만 추가할 수 있습니다. 캘린더·내 종목 진단·심층 분석에 ★ 표시로 함께 나옵니다."):
        st.session_state["custom_events"].append(dict(Code=code, EventDate=pd.Timestamp(when), EventType=issue.split(" (")[0],
                                                      LockupMonths=lm, ratio=ratio))
        if code not in st.session_state["portfolio"]:
            st.session_state["portfolio"].append(code)
        st.success(f"{name}의 '{issue}' 이슈를 캘린더에 추가했습니다.")
    if b1.button("💾 이 시나리오 저장해서 비교하기", type="primary", width="stretch"):
        st.session_state["scenarios"].append({"대상": name, "이슈": issue, "발생일": f"{when:%Y-%m-%d}", "물량(%)": round(ratio * 100, 1),
                                              "시장 분위기(%)": round(mood * 100, 1), "등급": grade, "내 기준 손실 확률(%)": round(my_prob * 100),
                                              "유사 사례 큰 하락(%)": round(big * 100), "중립 가격 압력(%)": round(sc.loc[1, "추가 가격 압력(추정)"], 1)})
    if b3.button("저장 목록 비우기", width="stretch"):
        st.session_state["scenarios"] = []
    if st.session_state["scenarios"]:
        st.markdown("**저장한 시나리오 비교**")
        st.dataframe(pd.DataFrame(st.session_state["scenarios"]), hide_index=True, width="stretch")
    footer()

# ================================================================== 포트폴리오 오버행 지도
elif page == "🗺️ 오버행 지도":
    pf = st.session_state["portfolio"]
    if not pf:
        st.info("'🏠 내 종목 진단'에서 보유 종목을 먼저 추가해 주세요.")
    else:
        hold = st.session_state["holdings"]
        st.markdown("#### ① 보유 금액")
        hdf = pd.DataFrame({"종목코드": pf, "종목명": [name_map.get(c, c) for c in pf],
                            "보유 금액(만 원)": [float(hold.get(c, 100.0)) for c in pf]})
        hdf = st.data_editor(hdf, disabled=["종목코드", "종목명"], hide_index=True, width="stretch", key="hold_ed")
        for c, v in zip(hdf["종목코드"], hdf["보유 금액(만 원)"]):
            hold[c] = float(v or 0)
        total = sum(hold.get(c, 0) for c in pf) or 1.0
        weeks = pd.date_range(pd.Timestamp(date.today() - timedelta(days=date.today().weekday())), periods=12, freq="7D")
        SEV = {"안전": 1, "주의": 2, "경계": 3}
        evp = up[up["Code"].isin(pf) & (up["D"] >= 0) & (up["EventDate"] < weeks[-1] + pd.DateOffset(days=7))].copy()
        evp["week"] = evp["EventDate"].dt.to_period("W-SUN").dt.start_time
        st.markdown("#### ② 비중 조절 시뮬레이션")
        st.caption("해제가 있는 종목을 해제 전에 얼마나 줄일지 정해 보세요. 아래 주간 노출도가 바로 다시 계산됩니다.")
        cut = {}
        cc = st.columns(min(4, max(1, evp["Code"].nunique())))
        for i, c in enumerate(evp["Code"].unique()):
            cut[c] = cc[i % len(cc)].slider(f"{name_map.get(c, c)} 줄이기", 0, 100, 0, 10, format="%d%%", key=f"cut_{c}")

        def exposure(cuts):
            ex = pd.Series(0.0, index=weeks)
            for _, e in evp.iterrows():
                w = hold.get(e["Code"], 0) / total * (1 - cuts.get(e["Code"], 0) / 100)
                ex[e["week"]] += w * SEV.get(e["grade"], 0) / 3 * 100
            return ex

        ex0, ex1 = exposure({}), exposure(cut)
        mat = pd.DataFrame(0.0, index=[name_map.get(c, c) for c in pf], columns=weeks)
        txt = pd.DataFrame("", index=mat.index, columns=weeks)
        for _, e in evp.iterrows():
            nm = name_map.get(e["Code"], e["Code"])
            mat.loc[nm, e["week"]] = max(mat.loc[nm, e["week"]], SEV.get(e["grade"], 0))
            lbl = f"{int(e['LockupMonths'])}개월" if e.get("EventType", "신규 상장") == "신규 상장" else ({"CB 전환": "CB", "BW 행사": "BW"}.get(e["EventType"], "증자") if is_dart(e) else "★")
            txt.loc[nm, e["week"]] = (txt.loc[nm, e["week"]] + " " + lbl).strip()
        xl = [f"{w:%m/%d}" for w in weeks]
        fig = go.Figure(go.Heatmap(z=mat.values, x=xl, y=mat.index, text=txt.values, texttemplate="%{text}", zmin=0, zmax=3,
                                   colorscale=[[0, "#F4F6FA"], [0.33, "#2E9E5B"], [0.66, "#F2A93B"], [1, "#D9483B"]], showscale=False,
                                   hovertemplate="%{y} · %{x} 주<br>%{text}<extra></extra>", xgap=3, ygap=3))
        fig.update_layout(height=80 + 44 * len(pf), margin=dict(l=10, r=10, t=30, b=10), title=dict(text="종목 × 주간 해제 지도", font=dict(size=14)))
        st.plotly_chart(fig, width="stretch")
        st.caption("칸 색 = 그 주 해제의 등급 (🟢 안전 · 🟡 주의 · 🔴 경계) · 칸 글자 = 이슈 종류 (상장 n개월 차 해제 · CB · BW · 증자 · ★ 직접 입력)")
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=xl, y=ex0.values, name="지금 비중", marker_color="#C3CDDB"))
        fig2.add_trace(go.Bar(x=xl, y=ex1.values, name="조절 후", marker_color="#2C4A6E"))
        fig2.update_layout(height=300, barmode="group", margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="#FAFBFD",
                           yaxis_title="노출도", legend=dict(orientation="h", x=1, xanchor="right", y=1.15),
                           title=dict(text="주간 포트폴리오 노출도", font=dict(size=14)))
        st.plotly_chart(fig2, width="stretch")
        if ex0.max() > 0:
            wk = ex0.idxmax()
            names = ", ".join(name_map.get(c, c) for c in evp.loc[evp["week"] == wk, "Code"].unique())
            k1, k2, k3 = st.columns(3)
            k1.metric("가장 위험한 주간", f"{wk:%m/%d} ~ {wk + pd.DateOffset(days=6):%m/%d}", names, delta_color="off", delta_arrow="off")
            k2.metric("그 주 노출도", f"{ex0.max():.0f}", f"조절 후 {ex1[wk]:.0f}", delta_color="off", delta_arrow="off")
            k3.metric("12주 누적 노출도", f"{ex0.sum():.0f}", f"조절 후 {ex1.sum():.0f} ({(ex1.sum() / ex0.sum() - 1) * 100:+.0f}%)", delta_color="off", delta_arrow="off")
        else:
            st.success("앞으로 12주 안에 보유 종목의 해제 일정이 없습니다.")
        st.markdown('<div class="lc-note">노출도 = Σ(해제가 있는 종목의 보유 비중 × 등급 가중치(안전 1·주의 2·경계 3) ÷ 3) × 100. '
                    '100이면 계좌 전체가 그 주에 경계 등급 해제에 노출된 상태입니다.</div>', unsafe_allow_html=True)
    footer()

# ================================================================== 대응 플랜
elif page == "📝 대응 플랜":
    pf = st.session_state["portfolio"]
    evp = up[up["Code"].isin(pf) & (up["D"] >= 0)]
    plans = st.session_state["plans"]
    if evp.empty:
        st.info("보유 종목에 다가오는 해제 일정이 없습니다. '🏠 내 종목 진단'에서 종목을 추가해 보세요.")
    else:
        st.caption(f"보유 종목의 해제 예정 {len(evp)}건 · 플랜 {sum(e in plans for e in evp['EventId'])}건 작성됨 · 위험한 순서로 3건을 먼저 보여드립니다.")
        _sev = {"경계": 2, "주의": 1, "안전": 0}
        evp = evp.assign(_s=evp["grade"].map(_sev).fillna(0)).sort_values(["_s", "D"], ascending=[False, True])
        show_all = len(evp) > 3 and st.toggle(f"나머지 {len(evp) - 3}건도 보기", key="plan_all")
        for n_, (_, e) in enumerate(evp.iterrows()):
            if n_ >= 3 and not show_all:
                break
            eid = e["EventId"]
            pl = plans.get(eid, {})
            pr = personal_risk(e)
            head = f"{GRADE_EMOJI.get(e['grade'], '⚪')} {e['Name']} · {dday_str(e['D'])} ({e['EventDate']:%m/%d}) · {ev_label(e).split(' (')[0]}" + ("  ✅ 플랜 있음" if pl else "")
            with st.expander(head, expanded=(n_ < 3 and not pl)):
                if pr:
                    st.markdown(f"과거 비슷한 사례 {pr['n']}건에서 {pr['span']} 동안 **−{st.session_state['profile']['tol']}% 이상 하락한 비율 {pr['prob'] * 100:.0f}%**, "
                                f"중앙값 {pr['median'] * 100:+.1f}%. 등급 {badge(e['grade'])}", unsafe_allow_html=True)
                a1, a2, a3 = st.columns([1.2, 1, 1])
                acts = ["관망 (그대로 보유)", "일부 매도", "전량 매도", "해제 후 추가 매수"]
                act = a1.selectbox("해제 전후 행동", acts, index=acts.index(pl.get("action", acts[0])), key=f"act_{eid}")
                pct = a2.slider("비율", 10, 100, int(pl.get("pct", 30)), 10, format="%d%%", key=f"pct_{eid}", disabled=act not in ("일부 매도", "해제 후 추가 매수"))
                price = a3.number_input("기준 가격 (원, 선택)", 0, 10_000_000, int(pl.get("price", 0)), 100, key=f"pr_{eid}",
                                        help="예: 이 가격 아래로 내려가면 매도 / 이 가격에 추가 매수")
                b1, b2 = st.columns([1, 2])
                _rm = [30, 14, 7, 3, 1]
                remind = b1.selectbox("알림 시점", _rm, index=_rm.index(pl.get("remind", 30)), key=f"rm_{eid}",
                                      format_func=lambda d: f"해제 D-{d}" + (" (조기 경보 · 추천)" if d == 30 else ""),
                                      help="과거 사례를 보면 해제 4주 전부터 약세가 먼저 나타나는 경우가 많아 D-30을 추천합니다.")
                memo = b2.text_input("메모 (나에게 하는 말)", pl.get("memo", ""), key=f"memo_{eid}", placeholder="예: 공모가 아래로 떨어져도 패닉셀 금지")
                if st.button("💾 플랜 저장", key=f"save_{eid}", type="primary"):
                    summ = act + (f" {pct}%" if act in ("일부 매도", "해제 후 추가 매수") else "") + (f" @ {price:,}원" if price else "")
                    plans[eid] = dict(action=act, pct=pct, price=price, remind=remind, memo=memo, summary=summ,
                                      name=e["Name"], date=f"{e['EventDate']:%Y-%m-%d}")
                    st.success(f"저장했습니다. 해제 D-{remind}부터 '내 종목 진단' 화면 맨 위에 알림이 뜹니다.")
        if plans:
            st.markdown("#### 내 플랜 모아보기")
            st.dataframe(pd.DataFrame([dict(종목=p_["name"], 해제일=p_["date"], 행동=p_["summary"], 알림=f"D-{p_['remind']}", 메모=p_["memo"]) for p_ in plans.values()]),
                         hide_index=True, width="stretch")
            ics = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//LockupCheck//KO", "CALSCALE:GREGORIAN"]
            for i, p_ in enumerate(plans.values()):
                d0 = p_["date"].replace("-", "")
                ics += ["BEGIN:VEVENT", f"UID:lockupcheck-{d0}-{i}@lockup", f"DTSTAMP:{TODAY:%Y%m%d}T000000Z", f"DTSTART;VALUE=DATE:{d0}",
                        f"SUMMARY:[락업 체크] {p_['name']} 보호예수 해제", f"DESCRIPTION:내 대응 플랜: {p_['summary']}. {p_['memo']}",
                        "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{p_['name']} 해제 D-{p_['remind']}: {p_['summary']}",
                        f"TRIGGER:-P{p_['remind']}D", "END:VALARM", "END:VEVENT"]
            ics.append("END:VCALENDAR")
            c1, c2 = st.columns(2)
            c1.download_button("📲 휴대폰 캘린더 알림 파일 (.ics)", "\r\n".join(ics).encode("utf-8"), "lockup_plans.ics", "text/calendar", width="stretch",
                               help="구글·애플·삼성 캘린더에서 열면 해제일과 D-n 알림이 등록됩니다.")
            c2.download_button("💾 플랜 백업 (JSON)", json.dumps(plans, ensure_ascii=False, indent=1).encode("utf-8"), "lockup_plans.json", "application/json", width="stretch")
        f = st.file_uploader("이전에 백업한 플랜 불러오기 (JSON)", type="json", key="plan_up")
        if f is not None:
            try:
                plans.update(json.load(f)); st.success("플랜을 불러왔습니다.")
            except Exception as ex:
                st.error(f"파일을 읽지 못했습니다: {ex}")
    footer()

# ================================================================== 매매 복기
elif page == "🔁 매매 복기":
    tmpl = pd.DataFrame({"종목코드": ["000000"], "매수일": ["2025-03-02"], "매수가": [10000], "매도일": ["2025-04-15"], "매도가": [9000], "수량": [100]})
    c1, c2, c3 = st.columns([1, 1, 1.4])
    c1.download_button("📥 매매내역 양식", tmpl.to_csv(index=False).encode("utf-8-sig"), "trades_template.csv", "text/csv", width="stretch")
    demo = c2.button("🧪 예시 매매내역으로 보기", width="stretch")
    f = c3.file_uploader("매매내역 CSV 업로드", type="csv", key="trade_up", label_visibility="collapsed")
    if demo:
        rng = np.random.default_rng(7)
        pool = done[~done["Placebo"] & done["EventId"].isin(D["paths"]["EventId"].unique())]
        pick = pd.concat([pool.nsmallest(40, "CAR_m5_10").sample(4, random_state=1), pool.sample(3, random_state=3)])
        rows = []
        for _, e in pick.iterrows():
            pth = D["paths"][D["paths"]["EventId"] == e["EventId"]].set_index("t")["price_idx"]
            bp = float(round(e["mcap_eok"] * 1e8 / e["stocks"], -1)) or 10000.0
            sp = bp * pth.get(15, pth.iloc[-1]) / pth.get(-12, pth.iloc[0])
            rows.append(dict(종목코드=e["Code"], 매수일=f"{e['EventDate'] - pd.DateOffset(days=16):%Y-%m-%d}", 매수가=bp,
                             매도일=f"{e['EventDate'] + pd.DateOffset(days=21):%Y-%m-%d}", 매도가=round(sp, -1), 수량=int(rng.integers(5, 40)) * 10))
        nonev = ev[~ev["Placebo"]].sample(3, random_state=5)
        for _, e in nonev.iterrows():
            d0 = e["ListDate"] + pd.DateOffset(days=45)
            rows.append(dict(종목코드=e["Code"], 매수일=f"{d0:%Y-%m-%d}", 매수가=10000, 매도일=f"{d0 + pd.DateOffset(days=20):%Y-%m-%d}",
                             매도가=int(10000 * (1 + rng.normal(0.02, 0.08)) // 10 * 10), 수량=100))
        st.session_state["trades"] = pd.DataFrame(rows)
    if f is not None:
        try:
            t_ = pd.read_csv(f, dtype={"종목코드": str})
            t_["종목코드"] = t_["종목코드"].str.zfill(6)
            st.session_state["trades"] = t_
        except Exception as ex:
            st.error(f"파일 형식을 확인해 주세요: {ex}")
    tr = st.session_state.get("trades")
    if tr is None:
        st.info("매매내역 CSV를 올리거나 '예시 매매내역으로 보기'를 눌러 보세요. 필요한 열: 종목코드, 매수일, 매수가, 매도일, 매도가, 수량")
    else:
        tr = tr.copy()
        tr["매수일"], tr["매도일"] = pd.to_datetime(tr["매수일"]), pd.to_datetime(tr["매도일"])
        tr["손익"] = (tr["매도가"] - tr["매수가"]) * tr["수량"]
        tr["수익률"] = tr["매도가"] / tr["매수가"] - 1
        allev = ev[~ev["Placebo"] & ~ev["Upcoming"]]
        if HAS_DART:
            allev = pd.concat([allev, DEV[~DEV["Placebo"] & ~DEV["Upcoming"]]], ignore_index=True)
        paths = D["paths"]
        recs = []
        for i, t in tr.iterrows():
            hit = allev[(allev["Code"] == t["종목코드"]) & (allev["EventDate"] > t["매수일"]) & (allev["EventDate"] <= t["매도일"])]
            for _, e in hit.iterrows():
                pth = paths[paths["EventId"] == e["EventId"]].set_index("t")["price_idx"]
                if -5 in pth.index and 10 in pth.index:
                    r = pth[10] / pth[-5] - 1
                    val = t["매수가"] * t["수량"]
                    recs.append(dict(idx=i, 종목=name_map.get(t["종목코드"], t["종목코드"]), 해제일=e["EventDate"], 해제=ev_label(e).split(" (")[0],
                                     구간수익률=r, 구간손익=r * val, 아낄금액=max(0.0, -r * val), 등급=e["grade"]))
        R = pd.DataFrame(recs)
        span_idx = set(R["idx"]) if len(R) else set()
        tr["해제 낀 거래"] = ["⚠️ 예" if i in span_idx else "" for i in tr.index]
        loss = tr[tr["손익"] < 0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("전체 거래", f"{len(tr)}건", f"총 손익 {tr['손익'].sum() / 1e4:+,.0f}만 원", delta_color="off", delta_arrow="off")
        k2.metric("해제일을 낀 거래", f"{len(span_idx)}건", f"전체의 {len(span_idx) / len(tr) * 100:.0f}%", delta_color="off", delta_arrow="off")
        k3.metric("손실 거래 중 해제 낀 비율", f"{(loss.index.isin(span_idx)).mean() * 100:.0f}%" if len(loss) else "-", f"손실 거래 {len(loss)}건", delta_color="off", delta_arrow="off")
        k4.metric("알았다면 아낄 수 있었던 금액", f"{R['아낄금액'].sum() / 1e4:,.0f}만 원" if len(R) else "0원", "해제 −5일 매도 → +10일 재매수 가정", delta_color="off", delta_arrow="off")
        if len(R):
            fig = go.Figure(go.Bar(x=R["종목"] + " " + R["해제일"].dt.strftime("%y.%m.%d"), y=R["구간손익"] / 1e4,
                                   marker_color=np.where(R["구간손익"] < 0, "#D9483B", "#2E9E5B"),
                                   text=[f"{v / 1e4:+,.0f}만" for v in R["구간손익"]], textposition="outside"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="#FAFBFD", yaxis_title="해제 구간(−5~+10일) 손익 (만 원)",
                              title=dict(text="해제일 구간에서 내 거래가 얻고 잃은 금액", font=dict(size=14)))
            st.plotly_chart(fig, width="stretch")
            worst = R.loc[R["구간손익"].idxmin()]
            st.info(f"가장 아쉬운 거래는 **{worst['종목']}** ({worst['해제일']:%Y-%m-%d} {worst['해제']} 해제)입니다. "
                    f"해제 5거래일 전부터 10거래일 후까지 주가가 {worst['구간수익률'] * 100:+.1f}% 움직여 약 **{-worst['구간손익'] / 1e4:,.0f}만 원**의 손실 구간을 지났습니다. "
                    f"락업 체크의 당시 등급은 {GRADE_EMOJI.get(worst['등급'], '')} {worst['등급']}이었습니다.")
        st.markdown("**내 매매내역**")
        st.dataframe(tr.assign(종목=tr["종목코드"].map(lambda c: name_map.get(c, c)), 매수일=tr["매수일"].dt.strftime("%Y-%m-%d"), 매도일=tr["매도일"].dt.strftime("%Y-%m-%d"),
                               수익률=(tr["수익률"] * 100).round(1), 손익=(tr["손익"] / 1e4).round(1))
                     [["해제 낀 거래", "종목", "종목코드", "매수일", "매수가", "매도일", "매도가", "수량", "수익률", "손익"]]
                     .rename(columns={"수익률": "수익률(%)", "손익": "손익(만 원)"}), hide_index=True, width="stretch")
        st.markdown('<div class="lc-note">해제 구간 손익 = 매수 금액 × (해제 +10거래일 주가 ÷ 해제 −5거래일 주가 − 1). '
                    '"아낄 수 있었던 금액"은 해제 5거래일 전에 팔고 10거래일 뒤 다시 샀다고 가정한 단순 추정이며, 거래 비용과 세금은 반영하지 않았습니다. '
                    '업로드한 매매내역은 이 화면에서만 쓰이고 저장되지 않습니다.</div>', unsafe_allow_html=True)
    footer()

# ================================================================== 4. 시장 인사이트
elif page == "📊 시장 인사이트":
    evp = metrics["event_vs_placebo"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("분석한 해제 이벤트", f"{evp['n_event']:,}건")
    m2.metric("해제 구간 시장 대비 수익률", f"{evp['event_mean'] * 100:+.2f}%", f"비해제 구간 {evp['placebo_mean'] * 100:+.2f}%", delta_color="off", delta_arrow="off")
    m3.metric("차이의 통계적 유의성", f"p = {evp['welch_p']:.4f}", "Welch t-검정", delta_color="off", delta_arrow="off")
    m4.metric("모델 검증 AUC", f"{metrics['auc_best']:.2f}", f"교차검증 {metrics['auc_best_cv']:.2f}", delta_color="off", delta_arrow="off")

    st.subheader("① 해제일 전후 주가는 어떻게 움직였나 (시장 대비 누적 수익률)")
    pth = D["paths"][D["paths"]["EventId"].str.contains(r"_\d+M_", regex=True)].copy()
    pth["LockupMonths"] = (pth["EventId"].str.split("_").str[1].str[:-1].astype(int)
                           .map(lambda m: min([1, 3, 6, 12], key=lambda x: abs(x - m))))
    avgp = pth.groupby(["LockupMonths", "t"])["car_pct"].mean().reset_index()
    fig = px.line(avgp, x="t", y="car_pct", color=avgp["LockupMonths"].astype(str) + "개월",
                  labels={"t": "해제일 기준 거래일", "car_pct": "시장 대비 누적 수익률(%)", "color": "해제 차수"},
                  color_discrete_sequence=["#1B2A41", "#4F7CB0", "#8FB3DE", "#B8C4D6"])
    fig.add_vline(x=0, line_dash="dash", line_color="#9CA3AF"); fig.add_hline(y=0, line_color="#E5E7EB")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#FAFBFD")
    st.plotly_chart(fig, width="stretch")
    st.caption("1개월 차 해제는 해제일 20거래일 전부터 주가가 이미 미끄러집니다. 그래서 락업 체크는 대응 플랜 알림을 D-30(조기 경보)으로 추천합니다.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("② 해제 시점 vs 해제 없는 시점")
        es = D["es"].copy()
        es["구분"] = np.where(es["Placebo"], "비해제 시점(비교군)", "해제 시점")
        es["label"] = es["LockupMonths"].astype(str) + "개월"
        es["rate"] = (es["big_drop_rate"] * 100).round(1)
        es = es.sort_values("LockupMonths")
        fig = px.bar(es, x="label", y="rate", text="rate", color="구분", barmode="group",
                     color_discrete_map={"해제 시점": "#1B2A41", "비해제 시점(비교군)": "#B8C4D6"},
                     labels={"label": "상장 후 경과", "rate": "시장보다 10% 넘게 하락한 비율(%)"},
                     category_orders={"label": [f"{m}개월" for m in [1, 2, 3, 4, 5, 6, 9, 12]]})
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend_title_text="", plot_bgcolor="#FAFBFD")
        st.plotly_chart(fig, width="stretch")
        st.caption("상장 후 1개월 해제 시점의 큰 하락 비율이 가장 높습니다. 비교군은 해제가 없는 2·4·5·9개월 시점입니다.")
    with c2:
        st.subheader("③ 어떤 조건에서 효과가 컸나")
        cond = D["cond"].copy()
        cond["grp"] = cond["group"].map({"size_grp": "시가총액", "runup_grp": "상장 후 수익률", "Market": "시장",
                                         "main_holder": "해제 주체", "unlock_grp": "해제 물량"})
        fig = px.bar(cond, x=cond["big_drop_rate"] * 100, y=cond["grp"] + " · " + cond["level"], orientation="h",
                     color="grp", color_discrete_sequence=["#1B2A41", "#4F7CB0", "#8FB3DE", "#7A8CA5", "#B8C4D6"],
                     labels={"x": "시장보다 10% 넘게 하락한 비율(%)", "y": ""})
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, plot_bgcolor="#FAFBFD")
        st.plotly_chart(fig, width="stretch")
        st.caption("조건별로 해제 전후(−5~+10거래일) 시장 대비 10% 이상 하락한 비율입니다.")

    st.subheader("④ 리스크 등급 모델 성능 (솔직한 공개)")
    lift = pd.DataFrame(metrics["grade_lift"]).T.reset_index().rename(columns={"index": "등급"})
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig = px.bar(lift, x="등급", y=lift["big_drop_rate"] * 100, color="등급", color_discrete_map=GRADE_COLOR, text=(lift["big_drop_rate"] * 100).round(0),
                     labels={"y": "실제로 시장보다 10% 넘게 하락한 비율(%)"})
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, plot_bgcolor="#FAFBFD")
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown(f"""
- **검증 방식:** {metrics['split_date']} 이전 {metrics['n_train']:,}건으로 학습, 이후 {metrics['n_test']:,}건으로 평가 (시간 순 분할)
- **선택 모델:** {metrics['model_name']} (8개 후보 중 연도별 롤링 교차검증 AUC 1위)
- **AUC:** 교차검증 {metrics['auc_best_cv']:.3f}, 최근 기간 검증 {metrics['auc_best']:.3f} (무작위 0.5)
- **등급별 실제 큰 하락 비율:** 안전 {metrics['grade_lift']['안전']['big_drop_rate'] * 100:.0f}% → 주의 {metrics['grade_lift']['주의']['big_drop_rate'] * 100:.0f}% → 경계 {metrics['grade_lift']['경계']['big_drop_rate'] * 100:.0f}%
- **한계:** 예측력은 '약하지만 의미 있는' 수준입니다. 해제 일정은 공개 정보라 일부가 주가에 미리 반영되고, 표본이 연 수백 건으로 적습니다. 그래서 하락 확률 대신 **상대적 등급과 과거 사례**를 보여주는 방식을 택했습니다.
""")
    if metrics.get("model_compare"):
        st.markdown("##### 후보 모델 비교 (같은 데이터·같은 기준)")
        mc = pd.DataFrame(metrics["model_compare"]).rename(columns={"model": "모델", "cv_auc": "교차검증 AUC", "test_auc": "최근 기간 AUC", "train_auc": "학습 AUC"})
        mc["선택"] = np.where(mc["모델"] == metrics["model_name"], "✅", "")
        st.dataframe(mc[["선택", "모델", "교차검증 AUC", "최근 기간 AUC", "학습 AUC"]].round(3), hide_index=True, width="stretch")
        st.caption("교차검증: 학습 기간 안에서 과거 연도로 학습해 다음 연도를 맞히는 롤링 방식. 학습 AUC가 교차검증보다 크게 높으면 과적합입니다 (트리 계열).")

    if HAS_DART:
        dm = D["dmetrics"]
        st.subheader("⑤ 신규 상장 외 물량: CB 전환·BW 행사·제3자배정 증자 (전자공시 OpenDART)")
        st.caption(f"{dm['period']} · 이벤트 {dm['n_event']:,}건 vs 비교군(이벤트 91일 전) {dm['n_placebo']:,}건 · 해제 전후 [−5, +10]거래일 시장 대비 수익률")
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("공시 이벤트 시장 대비 수익률", f"{dm['all_event_mean'] * 100:+.2f}%", f"비교군 {dm['all_placebo_mean'] * 100:+.2f}%", delta_color="off", delta_arrow="off")
        n2.metric("차이의 유의성", f"p = {dm['all_welch_p']:.3f}", "Welch t-검정", delta_color="off", delta_arrow="off")
        n3.metric("선택 모델", dm["model_name"].split(" (")[0], f"교차검증 AUC {dm['auc_best_cv']:.2f}", delta_color="off", delta_arrow="off")
        n4.metric("최근 기간 검증 AUC", f"{dm['auc_best']:.2f}", f"경계 {dm['grade_lift']['경계']['big_drop_rate'] * 100:.0f}% vs 안전 {dm['grade_lift']['안전']['big_drop_rate'] * 100:.0f}%",
                  delta_color="off", delta_arrow="off")
        d1, d2 = st.columns(2)
        with d1:
            bt = pd.DataFrame(dm["by_type"]).T.reset_index().rename(columns={"index": "종류"})
            figd = go.Figure()
            figd.add_trace(go.Bar(x=bt["종류"], y=bt["big_drop_event"] * 100, name="이벤트", marker_color="#1B2A41", text=(bt["big_drop_event"] * 100).round(1), textposition="outside"))
            figd.add_trace(go.Bar(x=bt["종류"], y=bt["big_drop_placebo"] * 100, name="비교군", marker_color="#B8C4D6", text=(bt["big_drop_placebo"] * 100).round(1), textposition="outside"))
            figd.update_layout(height=320, barmode="group", margin=dict(l=10, r=10, t=70, b=10), plot_bgcolor="#FAFBFD", yaxis_title="시장보다 10% 넘게 하락한 비율(%)",
                               legend=dict(orientation="h", y=1.0, x=1, xanchor="right", yanchor="bottom"), title=dict(text="종류별: 이벤트 vs 비교군", font=dict(size=14), y=0.97))
            st.plotly_chart(figd, width="stretch")
        with d2:
            st.plotly_chart(cond_fig_dart({"EventType": "", "moneyness": np.nan}, D["dcond"]).update_layout(title=dict(text="조건별 시장 대비 평균 수익률")), width="stretch")
        st.markdown(f"""
- **종류별 차이:** CB 전환 p={dm['by_type']['CB 전환']['welch_p']:.2f}, BW 행사 p={dm['by_type']['BW 행사']['welch_p']:.2f}, 제3자배정 증자 p={dm['by_type']['유상증자 제3자배정']['welch_p']:.2f}. 신규 상장 해제보다 효과가 작고, 종류별로는 통계적으로 뚜렷하지 않습니다.
- **눈에 띄는 조건:** CB·BW는 **주가가 전환가보다 높을 때**(전환해서 팔면 이익) 하락이 커졌습니다. 그래서 '전환가 대비 주가'를 모델 변수로 넣었습니다.
- **모델:** 8개 후보 중 {dm['model_name']}이 교차검증 1위입니다. 등급별 실제 큰 하락 비율은 안전 {dm['grade_lift']['안전']['big_drop_rate'] * 100:.0f}% → 주의 {dm['grade_lift']['주의']['big_drop_rate'] * 100:.0f}% → 경계 {dm['grade_lift']['경계']['big_drop_rate'] * 100:.0f}%로 구분력이 신규 상장 모델보다 좋습니다. 다만 이 구분력의 상당 부분은 이벤트 자체보다 종목의 변동성·거래량에서 나옵니다.
""")
    footer()

# ================================================================== 5. 서비스 소개·데이터
else:
    t1, t2, t3 = st.tabs(["서비스 소개", "예탁결제원 데이터 연동", "데이터 출처·방법론"])
    with t1:
        st.markdown("""
#### 해결하는 문제
공모주와 중소형주 투자자는 보호예수 해제 정보를 SEIBro나 공시에서 직접 찾아야 하고, 찾더라도 **"그래서 내 종목이 얼마나 위험한가"** 는 알 수 없습니다.

#### 락업 체크의 차별점
| 구분 | SEIBro·KIND | 증권사 HTS/MTS | **락업 체크** |
|---|---|---|---|
| 해제 일정 조회 | ✅ 원자료 | ✅ 일정 | ✅ D-day 캘린더 |
| 내 포트폴리오 기준 | ❌ | 일부 | ✅ 보유 종목 자동 진단 |
| 위험 수준 판단 | ❌ | ❌ | ✅ 신호등 등급 |
| 과거 유사 사례 | ❌ | ❌ | ✅ k-NN 유사 사례 차트 |
| 이유 설명 | ❌ | ❌ | ✅ 설명 가능한 모델(변수별 기여도) |
| 리포트 | ❌ | ❌ | ✅ 1페이지 PDF |
""")
        st.markdown("#### 요금제")
        p1, p2, p3 = st.columns(3)
        st.caption("현재 프로토타입의 알림은 휴대폰 캘린더 파일(.ics) 방식이며, 정식 버전에서 계정·앱 푸시 알림과 시세 자동 갱신을 제공합니다.")
        p1.markdown('<div class="lc-card"><div class="name">무료</div><div class="lc-dday">0원</div><div class="sub">종목 3개 진단<br>락업 캘린더<br>시장 인사이트</div></div>', unsafe_allow_html=True)
        p2.markdown('<div class="lc-card" style="border:2px solid #2C4A6E"><div class="name">프리미엄</div><div class="lc-dday">월 4,900원</div><div class="sub">종목 무제한 · D-30 조기 경보·D-7 알림<br>유사 사례 분석 · PDF 리포트<br>물량 소화 시뮬레이션</div></div>', unsafe_allow_html=True)
        p3.markdown('<div class="lc-card"><div class="name">B2B API (2단계)</div><div class="lc-dday">건당·월정액</div><div class="sub">증권사 MTS·핀테크 앱에<br>리스크 등급 API 제공</div></div>', unsafe_allow_html=True)
    with t2:
        st.markdown("""
한국예탁결제원의 **의무보호예수 반환(해제) 내역**(공공데이터포털 '한국예탁결제원_주식정보서비스' 또는 SEIBro 다운로드)을 CSV로 올리면,
추정 해제일 대신 **실제 해제 주식수**가 물량 소화 시뮬레이션과 캘린더에 반영됩니다.

필요한 열: `종목코드`, `해제일`(YYYY-MM-DD), `해제주식수` (선택: `사유`, `사건종류`)

`사건종류`에 유상증자 제3자배정, CB·BW 전환 등을 적으면 신규 상장이 아닌 이슈도 캘린더와 진단에 ★ 표시로 함께 나옵니다.
""")
        tmpl = pd.DataFrame({"종목코드": ["000000", "000000"], "해제일": ["2026-12-31", "2027-03-15"], "해제주식수": [1000000, 500000],
                             "사유": ["최대주주 의무보유", "제3자배정 1년 보호예수"], "사건종류": ["신규 상장", "유상증자 제3자배정"]})
        st.download_button("📥 업로드 양식 받기", tmpl.to_csv(index=False).encode("utf-8-sig"), "ksd_upload_template.csv", "text/csv")
        f = st.file_uploader("예탁결제원 보호예수 CSV 업로드", type="csv", key="ksd_up")
        if f is not None:
            try:
                k = pd.read_csv(f, dtype={"종목코드": str})
                k["종목코드"] = k["종목코드"].str.zfill(6)
                k["해제일"] = pd.to_datetime(k["해제일"])
                k["해제주식수"] = pd.to_numeric(k["해제주식수"].astype(str).str.replace(",", ""))
                if "사건종류" in k:
                    other = k[k["사건종류"].fillna("신규 상장").astype(str).str.strip().ne("신규 상장")]
                    for _, r_ in other.iterrows():
                        rr = r_["해제주식수"] / LATEST.loc[r_["종목코드"], "stocks"] if r_["종목코드"] in LATEST.index else None
                        st.session_state["custom_events"].append(dict(Code=r_["종목코드"], EventDate=r_["해제일"], EventType=str(r_["사건종류"]).strip(),
                                                                      LockupMonths=12, ratio=rr))
                    if len(other):
                        st.info(f"신규 상장 외 이슈 {len(other)}건을 캘린더에 ★ 표시로 추가했습니다.")
                st.session_state["ksd"] = k
                matched = sum(unlock_ratio_for(r) is not None for _, r in up.iterrows())
                st.success(f"{len(k)}건을 불러왔고, 해제 예정 이벤트 {matched}건과 연결했습니다.")
                st.dataframe(k.head(20), hide_index=True, width="stretch")
            except Exception as ex:
                st.error(f"파일 형식을 확인해 주세요: {ex}")
    with t3:
        st.markdown(f"""
- **시세·시가총액:** {"금융위원회_주식시세정보 API (공공데이터포털, 한국거래소 원천)" if PUBLIC else "KRX 일별 전종목 시세 공개 데이터셋 (FinanceData/marcap)"}, {DATA_START} ~ {DATA_DATE}
- **신규 상장 종목:** 코스피·코스닥 신규 상장 {N_IPO}개 (스팩·리츠·우선주·코넥스 이전상장 제외{", 예탁결제원 주식상장정보로 상장일과 공모 상장 여부 확인" if PUBLIC else ""})
- **해제 이벤트:** {"한국예탁결제원_주식정보서비스 '의무보호전체현황 사유별 조회'로 기준일별 보호예수 잔량을 조회하고, 잔량이 줄어든 날을 이분 탐색으로 찾아 실제 해제일·해제 물량·해제 주체(최대주주·기관·벤처금융 등)를 확정" if KSD else "상장일 + 1·3·6·12개월 (표준 의무보유·의무확약 기간)을 해제 예정일로 추정"}. 비교군으로 해제가 없는 2·4·5·9개월 시점 사용
- **이벤트 스터디:** 시가총액 가중 시장수익률 대비 초과수익률(AR)을 누적(CAR)
- **리스크 등급:** 목표 = 해제 전후 [−5, +10]거래일 CAR ≤ −10%, 로지스틱 회귀·의사결정나무·랜덤포레스트·XGBoost 8개 후보를 연도별 롤링 교차검증으로 비교해 1위인 로지스틱 회귀(C=0.01)를 채택, 변수별 기여도(계수 × 표준화 값)로 이유 설명, 학습 데이터 점수 분위수로 3단계 등급
- **유사 사례:** 표준화한 특성(시총, 상장후 수익률, 20일 수익률·변동성·회전율, 고점 대비 하락{", 보호예수 잔량" if KSD else ""})의 유클리드 거리로 가장 가까운 과거 해제 사례 검색 (k-NN)
{("- **증자·전환 물량:** 금융감독원 전자공시(OpenDART) 주요사항보고서의 전환사채·신주인수권부사채 발행결정, 제3자배정 유상증자 결정 " + f"{D['dmetrics']['n_event']:,}건. CB는 전환청구 시작일, BW는 행사 시작일(공시 실제 값), 제3자배정 증자는 결정일 + 13개월(추정)을 물량 출회일로 사용. 별도 모델({D['dmetrics']['model_name']})로 학습") if HAS_DART else ""}
- **알려진 한계:** {"앞으로의 해제일은 표준 의무보유기간으로 추정합니다(보호예수 잔량은 예탁원 실제 값). 금융위원회 시세 데이터는 재배포가 금지되어 앱에는 가공된 분석 결과만 담았습니다." if KSD else "해제일이 추정값이고 실제 해제 물량이 학습에 포함되지 않았습니다. 인적분할 재상장 등 일부 비(非)공모 상장이 섞여 있을 수 있습니다."}
""")
    footer()
