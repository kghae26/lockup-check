"""락업 체크 - 종목별 1페이지 PDF 리포트 생성 (reportlab + matplotlib)"""
import io, os
from datetime import date
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import ParagraphStyle

from .core import GRADE_COLOR, lockup_label, DISCLAIMER, fmt_eok, dday_str

FONT_DIR = os.path.join(os.path.dirname(__file__), "..", "fonts")
REG, BOLD = os.path.join(FONT_DIR, "NanumGothic-Regular.ttf"), os.path.join(FONT_DIR, "NanumGothic-Bold.ttf")
pdfmetrics.registerFont(TTFont("Nanum", REG))
pdfmetrics.registerFont(TTFont("NanumB", BOLD))
font_manager.fontManager.addfont(REG)
font_manager.fontManager.addfont(BOLD)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=REG).get_name()
plt.rcParams["axes.unicode_minus"] = False

S = dict(
    title=ParagraphStyle("t", fontName="NanumB", fontSize=18, leading=24, textColor=colors.HexColor("#1B2A41")),
    h=ParagraphStyle("h", fontName="NanumB", fontSize=11.5, leading=16, spaceBefore=6, textColor=colors.HexColor("#1B2A41")),
    p=ParagraphStyle("p", fontName="Nanum", fontSize=9.5, leading=14),
    small=ParagraphStyle("s", fontName="Nanum", fontSize=7.5, leading=10, textColor=colors.HexColor("#666666")),
)


def _chart(sim_paths, avg_path):
    fig, ax = plt.subplots(figsize=(7, 2.6), dpi=150)
    for _, g in sim_paths.groupby("EventId"):
        ax.plot(g["t"], g["price_idx"], color="#B8C4D6", lw=0.8)
    ax.plot(avg_path.index, avg_path.values, color="#1B2A41", lw=2.2, label="유사 사례 평균")
    lo, hi = sim_paths["price_idx"].quantile([0.02, 0.98])
    ax.set_ylim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.08)
    ax.axvline(0, color="#D9483B", ls="--", lw=1)
    ax.axhline(100, color="#999", lw=0.6)
    ax.set_xlabel("해제일 기준 거래일")
    ax.set_ylabel("주가 지수 (해제 전날=100)")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return buf


def build_pdf(row, d_day, reasons, sims, sim_paths, digestion_text, summary, source_note=""):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=12 * mm)
    g = row["grade"]
    els = [Paragraph(f"락업 체크 리포트 · {row['Name']} ({row['Code']})", S["title"]),
           Paragraph(f"작성일 {date.today():%Y-%m-%d} · 시세 기준일 {row['FeatureDate']:%Y-%m-%d}", S["small"]), Spacer(1, 6)]
    t = Table([["리스크 등급", "다음 해제 예정", "해제 차수", "시가총액"],
               [g, f"{row['EventDate']:%Y-%m-%d} ({dday_str(d_day)})",
                lockup_label(row['LockupMonths']).split(" (")[0], fmt_eok(row['mcap_eok'])]],
              colWidths=[42 * mm] * 4)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Nanum", 8.5), ("FONT", (0, 1), (-1, 1), "NanumB", 12),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#666666")),
        ("TEXTCOLOR", (0, 1), (0, 1), colors.HexColor(GRADE_COLOR.get(g, "#333333"))),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")), ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E5E5")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F4F6FA")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    els += [t, Spacer(1, 6), Paragraph("쉬운 말 요약", S["h"]), Paragraph(summary, S["p"]),
            Paragraph("왜 이런 등급인가 (주요 요인)", S["h"])]
    for r in reasons[:4]:
        els.append(Paragraph("• " + r, S["p"]))
    els += [Paragraph("과거엔 어땠나 (조건이 비슷한 과거 해제 사례)", S["h"]),
            Image(_chart(sim_paths, sim_paths.groupby("t")["price_idx"].mean()), width=178 * mm, height=66 * mm)]
    tb = [["종목", "해제일", "차수", "초과수익 [-5,+10]일"]] + [
        [s["Name"], f"{s['EventDate']:%Y-%m-%d}", f"{int(s['LockupMonths'])}개월", f"{s['CAR_m5_10'] * 100:+.1f}%"] for _, s in sims.head(6).iterrows()]
    t2 = Table(tb, colWidths=[55 * mm, 40 * mm, 30 * mm, 43 * mm])
    t2.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Nanum", 8.5), ("FONT", (0, 0), (-1, 0), "NanumB", 8.5),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F4F6FA")),
                            ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E5E5"))]))
    els += [t2, Paragraph("물량 소화 추정", S["h"]), Paragraph(digestion_text, S["p"]), Spacer(1, 8),
            Paragraph(source_note + " " + DISCLAIMER, S["small"])]
    doc.build(els)
    return buf.getvalue()
