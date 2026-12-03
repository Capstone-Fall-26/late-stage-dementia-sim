"""Build the 36x48 in PORTRAIT Showcase poster.  Run:  python poster/build_poster.py

Follows "Research Poster Basics" (FIU CEC): official CEC logo, Helvetica only,
body >= 24 pt, title >= 120 pt, FIU blue/gold, high contrast, lots of white space.
"""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qrcode
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Flowable, Paragraph

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
_F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
# Embedded fonts (Arimo = Arial/Helvetica metric clone, Apache-2.0) so the PDF prints identically anywhere
pdfmetrics.registerFont(TTFont("Helv", os.path.join(_F, "Arimo-Regular.ttf")))
pdfmetrics.registerFont(TTFont("Helv-Bold", os.path.join(_F, "Arimo-Bold.ttf")))
pdfmetrics.registerFont(TTFont("Mono-Bold", os.path.join(_F, "DejaVuSansMono-Bold.ttf")))
pdfmetrics.registerFontFamily("Helv", normal="Helv", bold="Helv-Bold", italic="Helv", boldItalic="Helv-Bold")

HERE = os.path.dirname(os.path.abspath(__file__))
TITLE = "Designing a Simulated Training Agent for Dementia Care Students to Conduct Reminiscence Therapy · Team B"
OUT = os.path.join(HERE, TITLE + ".pdf")
LOGO = os.path.join(HERE, "Color", "eng-comp-horizontal-fiu-white-gold.png")
URL = "https://capstone-fall-26.github.io/late-stage-dementia-sim/"

W, H = 36 * 72, 48 * 72          # 2592 x 3456 pt, portrait
NAVY, GOLD = HexColor("#081E3F"), HexColor("#B6862C")   # FIU blue / gold
INK, MUTED, PALE, LINE = HexColor("#111827"), HexColor("#4B5563"), HexColor("#EEF2F8"), HexColor("#C5CEDD")
M = 110                            # side margin
CW = W - 2 * M
GAP = 80
COL = (CW - GAP) / 2

# ---- type: Helvetica only (FIU official sans) ----
body = ParagraphStyle("b", fontName="Helv", fontSize=32, leading=42, textColor=INK)
bul = ParagraphStyle("u", parent=body, leftIndent=44, bulletIndent=0, bulletFontName="Helv-Bold", bulletFontSize=32, bulletColor=GOLD, spaceAfter=10)
lead = ParagraphStyle("l", parent=body, fontSize=36, leading=46, textColor=NAVY, spaceAfter=16)

def P(t, s=body): return Paragraph(t, s)
def B(t): return Paragraph(t, bul, bulletText="•")

# ---- charts: Nimbus Sans = Helvetica metric clone ----
plt.rcParams.update({"font.family": ["Nimbus Sans", "DejaVu Sans"], "font.size": 34})

def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig); b.seek(0); return ImageReader(b)

def chart_bench():
    fig, ax = plt.subplots(figsize=(12, 5.6))
    f, n = [0.79, 0.55, 0.37], [0.21, 0.46, 0.63]
    x, w = np.arange(3), .38
    for off, v, col in ((-w/2, f, "#081E3F"), (w/2, n, "#B6862C")):
        for r in ax.bar(x + off, v, w, color=col):
            ax.text(r.get_x() + w/2, r.get_height() + .02, f"{r.get_height():.2f}", ha="center", fontsize=42, weight="bold")
    ax.set_xticks(x, ["Stage 5", "Stage 6", "Stage 7"], fontsize=42)
    ax.set_ylim(0, 0.9); ax.set_yticks([0, .5]); ax.tick_params(axis="y", labelsize=38)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(["Faithful recall", "Noise rate"], frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(.55, 1.27), fontsize=38)
    return png(fig)

def chart_prov():
    fig, ax = plt.subplots(figsize=(12, 2.0))
    left = 0
    for v, c, tc, lab in ((1, "#081E3F", "white", "Cited"), (8, "#B6862C", "white", "Assumption"), (6, "#C5CEDD", "#111827", "Placeholder")):
        ax.barh(0, v, left=left, color=c)
        ax.text(left + v/2, 0, f"{lab}: {v}" if v > 1 else str(v), ha="center", va="center", color=tc, fontsize=32, weight="bold")
        left += v
    ax.axis("off"); return png(fig)

def qr_img(url):
    q = qrcode.QRCode(border=1, box_size=10); q.add_data(url); q.make(fit=True)
    b = io.BytesIO(); q.make_image(fill_color="#081E3F", back_color="white").save(b, format="PNG"); b.seek(0)
    return ImageReader(b)

class Img(Flowable):
    def __init__(s, reader, w):
        iw, ih = reader.getSize(); s.r, s.w, s.h = reader, w, w * ih / iw
    def wrap(s, *a): return s.w, s.h
    def draw(s): s.canv.drawImage(s.r, 0, 0, s.w, s.h)

class Draw(Flowable):
    """Vector drawing authored in its own coordinate space, scaled to width w."""
    def __init__(s, fn, iw, ih, w): s.fn, s.k = fn, w / iw; s.w, s.h = w, ih * s.k
    def wrap(s, *a): return s.w, s.h
    def draw(s): s.canv.saveState(); s.canv.scale(s.k, s.k); s.fn(s.canv); s.canv.restoreState()

# ---- architecture diagram (native 2370 x 760, all labels >= 30 pt at ~1:1) ----
def box(c, x, y, w, h, lines, fill=white, stroke=NAVY, tc=INK, fs=32, shape="rect"):
    c.setFillColor(fill); c.setStrokeColor(stroke); c.setLineWidth(5); c.setDash()
    if shape == "hex":
        k = 55; p = c.beginPath(); p.moveTo(x+k, y); p.lineTo(x+w-k, y); p.lineTo(x+w, y+h/2)
        p.lineTo(x+w-k, y+h); p.lineTo(x+k, y+h); p.lineTo(x, y+h/2); p.close(); c.drawPath(p, fill=1, stroke=1)
    elif shape == "db":
        c.roundRect(x, y, w, h, 36, fill=1, stroke=1); c.ellipse(x, y+h-42, x+w, y+h, fill=0, stroke=1)
    else:
        c.roundRect(x, y, w, h, 14, fill=1, stroke=1)
    lh = fs * 1.22; ty = y + h/2 + (len(lines) - 1) * lh / 2 - fs * .32 - (14 if shape == "db" else 0)
    for i, t in enumerate(lines):
        c.setFillColor(tc); c.setFont("Helv-Bold" if i == 0 else "Helv", fs)
        c.drawCentredString(x + w/2, ty - i * lh, t)

def arrow(c, pts, color=NAVY, dash=False, lw=6):
    c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(lw)
    c.setDash(14, 10) if dash else c.setDash()
    p = c.beginPath(); p.moveTo(*pts[0]); [p.lineTo(*q) for q in pts[1:]]; c.drawPath(p, fill=0, stroke=1); c.setDash()
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    d = np.array([x2-x1, y2-y1], float); d /= np.hypot(*d); n = np.array([-d[1], d[0]]); a = 30
    t = np.array([x2, y2]); l = t - d*a*1.5 + n*a*.7; r = t - d*a*1.5 - n*a*.7
    p = c.beginPath(); p.moveTo(*t); p.lineTo(*l); p.lineTo(*r); p.close(); c.drawPath(p, fill=1, stroke=0)

def arch(c):
    c.setLineWidth(4)
    c.setFillColor(PALE); c.setStrokeColor(NAVY); c.roundRect(900, 420, 1470, 340, 20, fill=1, stroke=1)
    c.setFillColor(HexColor("#FBF4E4")); c.setStrokeColor(GOLD); c.roundRect(900, 0, 1470, 390, 20, fill=1, stroke=1)
    c.setFillColor(NAVY); c.setFont("Helv-Bold", 34); c.drawString(930, 710, "BEHAVIOR MODEL")
    c.setFillColor(HexColor("#7A5A16")); c.drawString(930, 335, "MEMORY MODEL")
    # left: user + engine + LLM
    box(c, 0, 600, 270, 110, ["Trainee"], PALE)
    box(c, 0, 400, 270, 140, ["CLI / MCP", "tools"])
    box(c, 330, 400, 330, 220, ["Patient", "Engine"], NAVY, NAVY, white, fs=38)
    box(c, 330, 60, 330, 200, ["LLM", "Ollama / Gemini", "Azure / mock"], PALE, shape="hex", fs=30)
    # behavior
    box(c, 960, 490, 300, 170, ["Trigger", "assessment"])
    box(c, 1320, 490, 300, 170, ["Distress", "Markov state"])
    box(c, 1680, 490, 300, 170, ["Symptom", "sampler"])
    box(c, 2040, 470, 300, 210, ["Priors", "YAML"], PALE, shape="db")
    # memory
    box(c, 960, 190, 300, 120, ["Degraded recall"], fs=30)
    box(c, 960, 40, 300, 120, ["Encoding + decay"], fs=30)
    box(c, 1400, 70, 330, 220, ["Milvus Lite", "episodes + facts"], white, shape="db")
    box(c, 1960, 70, 380, 220, ["Memory atlas", "(read-only)"], PALE, stroke=GOLD)
    arrow(c, [(135, 600), (135, 540)]); arrow(c, [(270, 470), (330, 490)])
    arrow(c, [(660, 540), (780, 540), (780, 575), (960, 575)])
    arrow(c, [(1260, 575), (1320, 575)]); arrow(c, [(1620, 575), (1680, 575)])
    arrow(c, [(2040, 575), (1980, 575)], color=GOLD)
    arrow(c, [(1830, 490), (1830, 430), (495, 430), (495, 400)])
    arrow(c, [(660, 450), (820, 450), (820, 250), (960, 250)])
    arrow(c, [(660, 420), (760, 420), (760, 100), (960, 100)])
    arrow(c, [(1260, 250), (1330, 250), (1330, 200), (1400, 200)]); arrow(c, [(1260, 100), (1330, 100), (1330, 150), (1400, 150)])
    arrow(c, [(1730, 180), (1960, 180)], dash=True, color=GOLD)
    arrow(c, [(495, 260), (495, 400)], color=NAVY)

# ---- terminal panel (real output of the CLI, redrawn as vector for print sharpness) ----
def term(c):
    w_, h_ = 1100, 640
    c.setFillColor(HexColor("#0F1623")); c.roundRect(0, 0, w_, h_, 18, fill=1, stroke=0)
    c.setFillColor(NAVY); c.roundRect(0, h_-80, w_, 80, 18, fill=1, stroke=0); c.rect(0, h_-80, w_, 40, fill=1, stroke=0)
    c.setFillColor(white); c.setFont("Helv-Bold", 38); c.drawString(34, h_-56, "Chat with Maggie (Stage 7) + debug panel")
    rows = [("#8FD3FF", "Trainee: How are you doing?"), ("#F5A9EE", "Maggie:  *eyes flutter half-closed*"), ("#8A94A8", "-" * 34),
            ("#FFD36B", "State ............ Agitated"), ("#E5E9F2", "Noisy hits ....... 1/4"), ("#E5E9F2", "Non-verbal ...... True"),
            ("#E5E9F2", "Max words ........ 0"), ("#E5E9F2", "Latency (ms) .... 1535.5")]
    y = h_ - 150
    for col, t in rows:
        c.setFillColor(HexColor(col)); c.setFont("Mono-Bold", 38); c.drawString(34, y, t); y -= 58


STEPS = [("Trigger", "sensitive topic?"), ("Distress", "Markov state"), ("Symptoms", "words, cue, fog"), ("Recall", "noisy memory"),
         ("Prompt", "degraded only"), ("Generate", "LLM speaks"), ("Post-process", "word cap, cue"), ("Encode", "may garble")]
def seq(c):  # native 2370 x 210
    g = 30; cw = (2370 - 7 * g) / 8
    for i, (t, sub) in enumerate(STEPS):
        x = i * (cw + g); mem = i in (3, 7)
        c.setFillColor(GOLD if mem else NAVY); c.roundRect(x, 0, cw, 210, 18, fill=1, stroke=0)
        c.setFillColor(white); c.setFont("Helv-Bold", 60); c.drawString(x + 22, 138, str(i + 1))
        c.setFont("Helv-Bold", 34); c.drawString(x + 22, 88, t)
        c.setFont("Helv", 27); c.drawString(x + 22, 38, sub)
        if i < 7: arrow(c, [(x + cw + 2, 105), (x + cw + g - 2, 105)], color=GOLD if not mem else NAVY, lw=6)

# ---- layout helpers ----
def heading(c, x, y, w, text):
    c.setFillColor(NAVY); c.setFont("Helv-Bold", 64); c.drawString(x, y - 56, text)
    c.setFillColor(GOLD); c.rect(x, y - 84, 150, 10, fill=1, stroke=0)
    return y - 80 - 22

def flow(c, x, y, w, items):
    for f in items:
        _, fh = f.wrap(w, 9999); y -= fh; f.drawOn(c, x, y); y -= 14
    return y

def block(c, x, ytop, w, title, items):
    y = heading(c, x, ytop, w, title)
    return flow(c, x, y, w, items)

SLATE, PANEL = HexColor("#5B667E"), HexColor("#F2F4F8")   # template secondary text / panel fill
LOGO_T = os.path.join(HERE, "kfscis_blue_print_trim.png")  # template header logo (FIU + KFSCIS, navy)
PAD = 36

def heading(c, x, y, w, text):          # template style: navy bold, no underline
    c.setFillColor(NAVY); c.setFont("Helv-Bold", 64); c.drawString(x, y - 56, text)
    return y - 80 - 22

def draw_page(c, panels, bg):
    """Two passes: bg=True records panel rects, bg=False paints them first then content."""
    rec = panels.append
    def paint(x, top, w, bot):
        rec((x, top, w, bot))
    # ===== header (template: white, navy logo top-left, badge top-right, navy title, thin rule) =====
    lw = 835; lh = lw * 541 / 2625
    c.drawImage(ImageReader(LOGO_T), M, H - 58 - lh, lw, lh)
    qh = 395; qw = qh * 1000 / 1135; pad = 24
    px, py, pw, ph = W - M - qw - 2 * pad, H - 40 - qh - 2 * pad, qw + 2 * pad, qh + 2 * pad
    # badge, as in the template
    bw, bh = 560, 130; bx = px - 70 - bw; by = H - 58 - lh / 2 - bh / 2
    c.setFillColor(white); c.setStrokeColor(NAVY); c.setLineWidth(4); c.roundRect(bx, by, bw, bh, 12, fill=1, stroke=1)
    c.setFillColor(NAVY); c.setFont("Helv-Bold", 40); c.drawCentredString(bx + bw / 2, by + 74, "COMPUTER SCIENCE")
    c.setFillColor(SLATE); c.setFont("Helv", 30); c.drawCentredString(bx + bw / 2, by + 30, "Capstone 2 · Fall 2026")
    # Showcase QR card
    c.setFillColor(white); c.setStrokeColor(NAVY); c.setLineWidth(6); c.roundRect(px, py, pw, ph, 20, fill=1, stroke=1)
    c.drawImage(ImageReader(os.path.join(HERE, "showcase-live-qr-cropped.png")), px + pad, py + pad, qw, qh)
    # title
    from reportlab.pdfbase.pdfmetrics import stringWidth
    tfs, maxw = 80, px - 70 - M
    lines, cur = [], ""
    for wd in TITLE.split(" "):
        t = (cur + " " + wd).strip()
        if stringWidth(t, "Helv-Bold", tfs) > maxw: lines.append(cur); cur = wd
        else: cur = t
    lines.append(cur)
    c.setFillColor(NAVY); c.setFont("Helv-Bold", tfs)
    ty = H - 328
    for ln in lines: c.drawString(M, ty, ln); ty -= 88
    c.setFillColor(SLATE); c.setFont("Helv", 34)
    ty += 88 - 62
    c.drawString(M, ty, "Rayhan Jared Marrero Ramirez · Luna Irizarry · Nicolas Espinosa · Nicole Sophia Sanchez · Sebastian Diaz")
    c.drawString(M, ty - 46, "Instructor: Prof. Seyedmasoud Sadjadi · Product Owner: Chen Chen")
    rule = ty - 46 - 50
    c.setFillColor(NAVY); c.rect(M, rule, CW, 4, fill=1, stroke=0)
    y = rule - 24

    ix = lambda x: x + PAD
    iw = COL - 2 * PAD
    CWi = CW - 2 * PAD

    def pair(y, left, right):
        """Two side-by-side panels; left/right(x, ytop, w) -> bottom y of their content."""
        yl = left(M + PAD, y - PAD, iw); yr = right(M + COL + GAP + PAD, y - PAD, iw)
        bot = min(yl, yr) - PAD + 24
        paint(M, y, COL, bot); paint(M + COL + GAP, y, COL, bot)
        return bot - 22

    def full(y, fn):
        yb = fn(M + PAD, y - PAD, CWi) - PAD + 10
        paint(M, y, CW, yb)
        return yb - 22

    # ===== problem | solution =====
    y = pair(y,
        lambda x, t, w: block(c, x, t, w, "Problem", [
            P("Practicing reminiscence therapy normally needs <b>real, vulnerable patients</b>.", lead),
            B("Untrained caretakers can <b>harm</b> patients."),
            B("Protocols may not be followed, so therapy is <b>ineffective</b>.")]),
        lambda x, t, w: block(c, x, t, w, "Our Solution", [
            P("An <b>LLM patient</b> simulating dementia stages 5–7.", lead),
            B("Speech, emotion and <b>memory</b> come from separate, inspectable models."),
            B("<b>Mid-conversation status checks</b>: calm, confused, agitated, withdrawn."),
            B("Every session saved to <b>.json</b> for review.")]))

    # ===== architecture =====
    def f_arch(x, t, w):
        yy = heading(c, x, t, w, "Architecture")
        d = Draw(arch, 2370, 760, w * .58); _, dh = d.wrap(0, 0)
        d.drawOn(c, x + (w - d.w) / 2, yy - dh); return yy - dh
    y = full(y, f_arch)

    # ===== communication sequence =====
    def f_seq(x, t, w):
        yy = heading(c, x, t, w, "Communication Sequence: One Utterance, One Reply")
        d = Draw(seq, 2370, 210, w); _, dh = d.wrap(0, 0); d.drawOn(c, x, yy - dh); return yy - dh
    y = full(y, f_seq)

    # ===== demo | technologies =====
    def f_demo(x, t, w):
        yy = heading(c, x, t, w, "Demo: Conversation + Output")
        dd = Draw(term, 1100, 640, w * .56); _, dh = dd.wrap(0, 0); dd.drawOn(c, x, yy - dh); return yy - dh
    def f_tech(x, t, w):
        yy = heading(c, x, t, w, "Technologies")
        cell = w / 2; isz = 150
        for i, (fn, lab) in enumerate([("python", "Python"), ("azure", "Microsoft Azure"), ("openai", "OpenAI"), ("milvus", "Milvus")]):
            r, k = divmod(i, 2); cx = x + k * cell; cy = yy - r * (isz + 100)
            c.drawImage(ImageReader(os.path.join(HERE, "tech", fn + ".png")), cx + (cell - isz) / 2, cy - isz, isz, isz, mask="auto")
            c.setFillColor(INK); c.setFont("Helv-Bold", 34); c.drawCentredString(cx + cell / 2, cy - isz - 45, lab)
        return yy - 2 * (isz + 100) + 40
    y = pair(y, f_demo, f_tech)

    # ===== research background | results =====
    y = pair(y,
        lambda x, t, w: flow(c, x, heading(c, x, t, w, "Research Background"), w, [
            B("<b>GDS/FAST stages 5–7</b>: sentences and naming errors, then misidentified people, then almost no speech."),
            B("<b>Ribot’s law</b>: recent memories fail first; remote ones last."),
            B("<b>Anchored to the literature</b>: our parameters follow published dementia research. Silagi et al. (2015) found naming errors in about 30.5% of moderate-stage patients, Mitchell (2015) defines very late-stage speech as fewer than six intelligible words per day, and Steinberg et al. (2008) report agitation in 13–24% of patients each month.")]),
        lambda x, t, w: flow(c, x, heading(c, x, t, w, "Results"), w, [
            P("<b>Faithful memory recall falls with stage</b> while noise rises, as designed (400 queries per stage).", body),
            Img(chart_bench(), w * .5)]))

    # ===== footer (template: light, text only, thin rule) =====
    FT = 150
    c.setFillColor(NAVY); c.rect(M, FT, CW, 4, fill=1, stroke=0)
    c.setFillColor(NAVY); c.setFont("Helv-Bold", 32)
    c.drawString(M, 88, "Acknowledgments: KFSCIS Capstone Program · Prof. Seyedmasoud Sadjadi")
    c.setFillColor(SLATE); c.setFont("Helv", 30)
    c.drawString(M, 38, "FIU Knight Foundation School of Computing & Information Sciences  ·  Capstone Program  ·  capstone.cs.fiu.edu")
    print("content bottom y =", round(y), " footer rule =", FT, " slack =", round(y - FT))

def build():
    panels = []
    scratch = canvas.Canvas(io.BytesIO(), pagesize=(W, H), initialFontName="Helv", initialFontSize=32)
    draw_page(scratch, panels, True)            # pass 1: measure panel rects
    c = canvas.Canvas(OUT, pagesize=(W, H), initialFontName="Helv", initialFontSize=32)
    c.setTitle(TITLE); c.setAuthor("FIU Capstone Team")
    c.setFillColor(PANEL)
    for x, top, w, bot in panels:
        c.roundRect(x, bot, w, top - bot, 40, fill=1, stroke=0)
    draw_page(c, [], False)                     # pass 2: content over panels
    c.save(); print(OUT)

if __name__ == "__main__":
    build()
