"""락업 체크 시각 자료: 리스크 게이지, 유사 사례 밴드, 거래량 비교, 조건별 비교, 시나리오 부채꼴, 리포트 카드 PNG"""
import io
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go

NAVY, SLATE, GREEN, AMBER, RED, BG = "#1B2A41", "#2C4A6E", "#2E9E5B", "#F2A93B", "#D9483B", "#FAFBFD"
SCEN_COLORS = ["#8FB3DE", "#4F7CB0", "#1B2A41"]  # 보수·중립·공격: 등급색(빨강·노랑·초록)과 겹치지 않게 남색 계열
STYLE_CUT = {"안정형": (10, 25), "균형형": (15, 35), "공격형": (25, 50)}


def gauge_fig(prob_pct, color, title):
    """내 기준 손실 확률 게이지. 색은 종목의 리스크 등급 색 하나만 쓴다 (등급과 게이지가 서로 다른 말을 하지 않도록)."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob_pct, number=dict(suffix="%", valueformat=".0f", font=dict(size=54, color=color)),
        title=dict(text=title, font=dict(size=15, color=NAVY)),
        gauge=dict(axis=dict(range=[0, 100], ticksuffix="%", tickcolor="#9CA3AF"), bar=dict(color=color, thickness=0.28),
                   bgcolor="#F1F4F8", borderwidth=0,
                   threshold=dict(line=dict(color=NAVY, width=3), thickness=0.8, value=prob_pct))))
    fig.update_layout(height=280, margin=dict(l=30, r=30, t=60, b=10))
    return fig


def band_fig(sim_paths, d_today=None, height=340):
    """비슷한 과거 사례의 해제 전후 주가 밴드 + 지금 내 종목의 위치(해제 D-n)"""
    g = sim_paths[(sim_paths["t"] >= -20) & (sim_paths["t"] <= 20)].groupby("t")["price_idx"]
    avg, q25, q75, q10, q90 = g.mean(), g.quantile(.25), g.quantile(.75), g.quantile(.1), g.quantile(.9)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(q90.index) + list(q10.index[::-1]), y=list(q90) + list(q10[::-1]), fill="toself",
                             fillcolor="rgba(44,74,110,.08)", line=dict(width=0), name="80% 범위", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=list(q75.index) + list(q25.index[::-1]), y=list(q75) + list(q25[::-1]), fill="toself",
                             fillcolor="rgba(44,74,110,.20)", line=dict(width=0), name="중간 50% 범위", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=avg.index, y=avg, mode="lines", line=dict(width=3.5, color=NAVY), name="유사 사례 평균",
                             hovertemplate="D%{x:+d}: %{y:.1f}<extra></extra>"))
    fig.add_vline(x=0, line_dash="dash", line_color=RED, annotation_text="해제일", annotation_position="top")
    if d_today is not None and -20 <= -d_today <= 0:
        x0 = -int(d_today)
        y0 = float(avg.get(x0, 100))
        fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers+text", marker=dict(size=16, color=AMBER, line=dict(color="white", width=2)),
                                 text=["지금 여기"], textposition="top center", textfont=dict(color=NAVY, size=13), name="내 종목 위치",
                                 hovertemplate=f"지금: 해제 D-{d_today}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor=BG, legend=dict(orientation="h", y=-0.22),
                      xaxis_title="해제일 기준 거래일", yaxis_title="주가 (해제 전날 = 100)")
    return fig


def volume_fig(e, sims, unlock_ratio=None):
    """평소 거래량 vs 비슷한 사례의 해제 직후 거래량 vs 해제 물량 (모두 하루 주식 수, 상장주식수 대비 %)"""
    usual = float(e["turnover_20d"]) * 100
    post = float(sims["post_turnover"].dropna().median()) * 100 if sims["post_turnover"].notna().any() else np.nan
    x, y, c, t = ["평소 하루 거래량", "비슷한 사례의\n해제 직후 하루 거래량"], [usual, post], ["#B8C4D6", SLATE], [f"{usual:.2f}%", f"{post:.2f}%"]
    if unlock_ratio:
        x.append("풀리는 물량"); y.append(unlock_ratio * 100); c.append(RED); t.append(f"{unlock_ratio * 100:.1f}%")
    fig = go.Figure(go.Bar(x=[s.replace("\n", "<br>") for s in x], y=y, marker_color=c, text=t, textposition="outside"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor=BG, yaxis_title="상장주식수 대비 (%)",
                      title=dict(text="물량 대 거래량" if unlock_ratio else "해제 전후 거래량 비교", font=dict(size=14)))
    return fig


def cond_fig(e, done, col="CAR_0_5"):
    """이 종목과 같은 조건의 과거 해제 사례들의 해제 직후 평균 초과수익률"""
    pool = done[~done["Placebo"] & done[col].notna()]
    q_m = pool["log_mcap"].quantile([1 / 3, 2 / 3]).values
    q_r = pool["runup_since_list"].quantile([1 / 3, 2 / 3]).values
    size = "소형" if e["log_mcap"] < q_m[0] else ("중형" if e["log_mcap"] < q_m[1] else "대형")
    run = "상장 후 하락" if e["runup_since_list"] < q_r[0] else ("보합" if e["runup_since_list"] < q_r[1] else "상장 후 급등")

    def grp(df, s, r):
        ms = (df["log_mcap"] < q_m[0]) if s == "소형" else ((df["log_mcap"] >= q_m[1]) if s == "대형" else df["log_mcap"].between(q_m[0], q_m[1], inclusive="left"))
        mr = (df["runup_since_list"] < q_r[0]) if r == "상장 후 하락" else ((df["runup_since_list"] >= q_r[1]) if r == "상장 후 급등" else df["runup_since_list"].between(q_r[0], q_r[1], inclusive="left"))
        return ms, mr

    ms, mr = grp(pool, size, run)
    mm, ml = pool["Market"] == e["Market"], pool["LockupMonths"] == e["LockupMonths"]
    items = [("전체 해제 사례", pool), (f"{int(e['LockupMonths'])}개월 차 해제", pool[ml]), (f"{size}주", pool[ms]),
             (run, pool[mr]), (str(e["Market"]), pool[mm]), ("이 종목과 4가지 조건 모두 같은 사례", pool[ml & ms & mr & mm])]
    items = [(k, v) for k, v in items if len(v) >= 5]
    lab = [f"{k} ({len(v)}건)" for k, v in items]
    val = [v[col].mean() * 100 for _, v in items]
    colors = ["#B8C4D6"] + [SLATE] * (len(items) - 2) + [RED if val[-1] < val[0] else GREEN] if len(items) > 1 else ["#B8C4D6"]
    fig = go.Figure(go.Bar(y=lab[::-1], x=val[::-1], orientation="h", marker_color=colors[::-1],
                           text=[f"{v:+.1f}%" for v in val[::-1]], textposition="inside", insidetextanchor="end", textfont=dict(color="white")))
    fig.add_vline(x=0, line_color="#9CA3AF")
    fig.update_layout(height=60 + 46 * len(items), margin=dict(l=10, r=40, t=40, b=10), plot_bgcolor=BG,
                      xaxis_title="해제 후 5거래일 시장 대비 평균 수익률 (%)",
                      title=dict(text="조건별 해제 직후 수익률 비교", font=dict(size=14)))
    return fig


def fan_fig(sim_paths, scen):
    """시나리오별 가격 경로: 유사 사례 평균 경로 + 매도 물량의 가격 압력을 소화 기간 동안 반영"""
    g = sim_paths[(sim_paths["t"] >= -10) & (sim_paths["t"] <= 30)].groupby("t")["price_idx"]
    base = g.mean() / g.mean().get(-1, 100) * 100
    q25, q75 = g.quantile(.25) / g.mean().get(-1, 100) * 100, g.quantile(.75) / g.mean().get(-1, 100) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(q75.index) + list(q25.index[::-1]), y=list(q75) + list(q25[::-1]), fill="toself",
                             fillcolor="rgba(44,74,110,.12)", line=dict(width=0), name="유사 사례 중간 50%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=base.index, y=base, line=dict(color="#7A8CA5", width=2, dash="dot"), name="유사 사례 평균 (매도 압력 제외)"))
    for (lbl, impact, days), col in zip(scen, SCEN_COLORS):
        t = base.index.values
        ramp = np.clip(t / max(min(days, 30), 1), 0, 1) * (t >= 0)
        recover = np.where(t > max(days, 1) + 5, np.clip((t - max(days, 1) - 5) / 20, 0, 0.5), 0)
        path = base.values * (1 - impact * ramp * (1 - recover))
        fig.add_trace(go.Scatter(x=t, y=path, line=dict(color=col, width=3), name=f"{lbl} (−{impact * 100:.1f}%)",
                                 hovertemplate=f"{lbl} D%{{x:+d}}: %{{y:.1f}}<extra></extra>"))
    fig.add_vline(x=0, line_dash="dash", line_color=RED, annotation_text="이슈 발생일")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor=BG, legend=dict(orientation="h", y=-0.2),
                      xaxis_title="발생일 기준 거래일", yaxis_title="주가 (발생 전날 = 100)",
                      title=dict(text="시나리오별 예상 가격 경로 (부채꼴)", font=dict(size=14)))
    return fig


def report_card_png(e, pr, prof, sim_paths, font_dir):
    """SNS·메신저 공유용 1장짜리 종목 리포트 카드 (PNG)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"):
        p = os.path.join(font_dir, f)
        if os.path.exists(p):
            fm.fontManager.addfont(p)
    plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False
    gcol = {"경계": RED, "주의": AMBER, "안전": GREEN}
    fig = plt.figure(figsize=(6, 7.5), dpi=160, facecolor="white")
    ax0 = fig.add_axes([0, 0.80, 1, 0.20]); ax0.axis("off")
    ax0.add_patch(plt.Rectangle((0, 0), 1, 1, color=NAVY, transform=ax0.transAxes))
    ax0.text(0.06, 0.66, f"{e['Name']}", color="white", fontsize=20, fontweight="bold", transform=ax0.transAxes)
    ax0.text(0.06, 0.30, f"{e['Code']} · {e['Market']} · 해제 {e['EventDate']:%Y.%m.%d} (D-{int(e['D'])})", color="#C9D3E3", fontsize=11, transform=ax0.transAxes)
    ax0.text(0.94, 0.12, "락업 체크", color=AMBER, fontsize=11, fontweight="bold", ha="right", transform=ax0.transAxes)
    ax1 = fig.add_axes([0, 0.56, 1, 0.24]); ax1.axis("off")
    ax1.text(0.06, 0.78, "모델 등급", fontsize=10, color="#6B7280", transform=ax1.transAxes)
    ax1.text(0.06, 0.40, f"● {e['grade']}", fontsize=22, fontweight="bold", color=gcol.get(e["grade"], NAVY), transform=ax1.transAxes)
    if pr:
        ax1.text(0.52, 0.78, f"내 기준 손실 {prof['tol']}% 이상 확률", fontsize=10, color="#6B7280", transform=ax1.transAxes)
        ax1.text(0.52, 0.36, f"{pr['prob'] * 100:.0f}%", fontsize=30, fontweight="bold", color=gcol.get(e["grade"], NAVY), transform=ax1.transAxes)
        ax1.text(0.06, 0.06, f"{prof['horizon']} · {pr['span']} · 비슷한 과거 사례 {pr['n']}건 기준", fontsize=9, color="#6B7280", transform=ax1.transAxes)
    ax2 = fig.add_axes([0.11, 0.13, 0.84, 0.38])
    g = sim_paths[(sim_paths["t"] >= -20) & (sim_paths["t"] <= 20)].groupby("t")["price_idx"]
    ax2.fill_between(g.mean().index, g.quantile(.25), g.quantile(.75), color=SLATE, alpha=.18, lw=0, label="중간 50% 범위")
    ax2.plot(g.mean().index, g.mean(), color=NAVY, lw=2.5, label="비슷한 과거 사례 평균")
    ax2.axvline(0, color=RED, ls="--", lw=1.2)
    if -20 <= -e["D"] <= 0:
        x0 = -int(e["D"]); ax2.scatter([x0], [g.mean().get(x0, 100)], s=90, color=AMBER, zorder=5, edgecolor="white", lw=2, label="지금")
    ax2.set_xlabel("해제일 기준 거래일", fontsize=9); ax2.set_ylabel("주가 (해제 전날=100)", fontsize=9)
    ax2.tick_params(labelsize=8); ax2.spines[["top", "right"]].set_visible(False); ax2.legend(fontsize=8, frameon=False, loc="lower left")
    ax2.set_title("해제 전후 주가 흐름 (비슷한 과거 사례)", fontsize=11, color=NAVY, loc="left")
    fig.text(0.06, 0.03, "투자 권유가 아닌 정보 제공 목적입니다. 과거 통계 기반 참고 자료입니다.", fontsize=7.5, color="#9CA3AF")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
    return buf.getvalue()


def cond_fig_dart(e, dcond):
    """공시 이슈(CB·BW·증자)의 조건별 해제 전후 초과수익률 (이 종목이 속한 조건 강조)"""
    m = e.get("moneyness", np.nan)
    mlev = (None if pd.isna(m) else "주가 < 전환가 (전환 유인 낮음)" if m < 0 else "주가 0~30% 위" if m <= 0.3 else "주가 30% 이상 위 (전환 차익 큼)")
    c = dcond[dcond["group"].isin(["이슈 종류", "전환가 대비 주가"])].copy()
    c["label"] = c["level"] + " (" + c["n"].astype(int).astype(str) + "건)"
    hi = c["level"].isin([e["EventType"], mlev])
    fig = go.Figure(go.Bar(y=c["label"][::-1], x=(c["CAR_mean"] * 100)[::-1], orientation="h",
                           marker_color=np.where(hi[::-1], RED, "#B8C4D6"), text=[f"{v:+.1f}%" for v in (c["CAR_mean"] * 100)[::-1]],
                           textposition="inside", insidetextanchor="end", textfont=dict(color="white")))
    fig.add_vline(x=0, line_color="#9CA3AF")
    fig.update_layout(height=60 + 46 * len(c), margin=dict(l=10, r=40, t=40, b=10), plot_bgcolor=BG,
                      xaxis_title="해제 전후 15거래일 시장 대비 평균 수익률 (%)",
                      title=dict(text="조건별 비교 (빨간 막대 = 이 종목의 조건)", font=dict(size=14)))
    return fig
