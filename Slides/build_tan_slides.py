"""Build Slides/G6_Final_with_Tan.pptx: the team deck (G6_Final_animated.pptx) plus Tân's 13 slides.

Usage:  python Slides/build_tan_slides.py          (needs python-pptx and lxml)

The 13 new slides follow the design of the original deck (fonts, colours, cards, navigation bar,
fade-up click builds, speaker notes "SPEAKER · time (start–end). clicks." + script). They go in three
blocks:
    original 1–4  | T1–T6  data, baselines, metrics      | original 5–9
    T7–T10 a closer look at the results                    | original 10–12
    T11–T13 application, code, tests                       | original 13–14
Every page number becomes "NN / 27". The original slides are all presented by Khánh: their notes
get his name, fixed hand-over sentences and a suggested time so that the whole talk stays at 10:00.
The source file G6_Final_animated.pptx is not modified.
"""
from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Slides" / "G6_Final_animated.pptx"
OUT = ROOT / "Slides" / "G6_Final_with_Tan.pptx"
FIG = ROOT / "figures"
REPO = "https://github.com/anewworl/ML-Asignment-G6"
BLOB = REPO + "/blob/main/"

# colours of the original deck
NAVY, INK, BODY, MUTED, LINK = "052C93", "0E1838", "38425F", "5D6783", "0B6CBD"
BORDER, CHIP, SEP, BG, PANEL = "DCE2EE", "EEF3FB", "A5ADC2", "FBFCFE", "F3F6FC"
AMBER, TEAL, RED, BLUE, GREY, WHITE = "E8A317", "0F8C74", "D2481F", "1689DB", "AEBAD6", "FFFFFF"
SECTIONS = ["Problem", "Methods", "Results", "Extension", "Conclusion"]
NAV_W = {"Problem": 1.06, "Methods": 1.12, "Results": 0.94, "Extension": 1.24, "Conclusion": 1.45}
TOTAL = 27
TALK_SECONDS = 600
WPM = 150          # speaking rate used to time the new slides


def E(v):
    return Emu(int(round(v * 914400)))


def rgb(h):
    return RGBColor.from_string(h)


# --------------------------------------------------------------------------- primitives
def text(sl, x, y, w, h, paras, size=19.5, color=BODY, font="Arial", bold=False, italic=False,
         align="l", ls=1.12, anchor="t", spc=None, after=0, wrap=True):
    """paras: str, or list of paragraphs; a paragraph is a str, a (str, opts) run, a list of runs,
    or a dict {"runs": [...], "bullet": True, "after": pt}. Run opts override the defaults."""
    tb = sl.shapes.add_textbox(E(x), E(y), E(w), E(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    bp = tf._txBody.bodyPr
    for k in ("lIns", "tIns", "rIns", "bIns"):
        bp.set(k, "25400")
    bp.set("anchor", {"t": "t", "m": "ctr", "b": "b"}[anchor])
    if isinstance(paras, (str, tuple, dict)):
        paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        para.line_spacing = ls
        popts = p if isinstance(p, dict) else {}
        runs = popts.get("runs", p) if isinstance(p, dict) else p
        if isinstance(runs, (str, tuple)):
            runs = [runs]
        if popts.get("after", after):
            para.space_after = Pt(popts.get("after", after))
        if popts.get("bullet"):
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(int(0.30 * 914400)))
            pPr.set("indent", str(int(-0.30 * 914400)))
            bu_clr = etree.SubElement(pPr, qn("a:buClr"))
            etree.SubElement(bu_clr, qn("a:srgbClr")).set("val", popts.get("bullet_color", AMBER))
            etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
        for r in runs:
            t, o = (r, {}) if isinstance(r, str) else r
            run = para.add_run()
            run.text = t
            f = run.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.name = o.get("font", font)
            f.color.rgb = rgb(o.get("color", color))
            if o.get("link"):
                run.hyperlink.address = o["link"]
            s = o.get("spc", spc)
            if s is not None:
                run._r.get_or_add_rPr().set("spc", str(s))
    return tb


def box(sl, x, y, w, h, fill=WHITE, line=BORDER, radius=0.15, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = sl.shapes.add_shape(shape, E(x), E(y), E(w), E(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = min(0.5, radius / min(w, h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Emu(7620)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def rect(sl, x, y, w, h, fill):
    return box(sl, x, y, w, h, fill=fill, line=None, shape=MSO_SHAPE.RECTANGLE)


def chip(sl, x, y, label, size=17, fill=CHIP, color=NAVY, bold=True, h=0.45):
    """Pill with a label; width estimated from the text. Returns (shape, width)."""
    w = len(label) * size / 72 * (0.56 if bold else 0.52) + 0.40
    s = box(sl, x, y, w, h, fill=fill, line=None, radius=h / 2)
    tf = s.text_frame
    tf.word_wrap = False
    bp = tf._txBody.bodyPr
    for k, v in (("lIns", 0.16), ("rIns", 0.16), ("tIns", 0.0), ("bIns", 0.0)):
        bp.set(k, str(int(v * 914400)))
    bp.set("anchor", "ctr")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(size), bold, "Arial"
    r.font.color.rgb = rgb(color)
    return s, w


def label(sl, x, y, w, t, color=LINK, size=18, upper=True):
    return text(sl, x, y, w, 0.38, "".join(c.upper() if c.isascii() else c for c in t) if upper else t, size=size, bold=True, color=color,
                spc=100 if upper else None)


def picture(sl, path, x, y, w, h):
    """Picture fitted inside (x, y, w, h), centred, aspect kept."""
    from PIL import Image
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    pic = sl.shapes.add_picture(str(path), E(x + (w - pw) / 2), E(y + (h - ph) / 2), E(pw), E(ph))
    return pic


def arrow(sl, x, y, w=0.6, h=1.0):
    return text(sl, x, y, w, h, "→", size=33, color=BLUE, align="c", anchor="m")


def stat(sl, x, y, big, head, sub, color=NAVY, big_w=2.6, size=50, text_w=4.0):
    a = text(sl, x, y, big_w, 0.95, big, size=size, bold=True, color=color, font="Georgia", anchor="m")
    b = text(sl, x + big_w + 0.1, y + 0.08, text_w, 0.42, head, size=19.5, bold=True, color=INK)
    c = text(sl, x + big_w + 0.1, y + 0.48, text_w, 0.42, sub, size=18, color=MUTED)
    return [a, b, c]


# --------------------------------------------------------------------------- slide frame
class Frame:
    def __init__(self, prs, logo_blob):
        self.prs, self.logo = prs, logo_blob

    def new(self, title, section, sources):
        sl = self.prs.slides.add_slide(self.prs.slide_layouts[0])
        for ph in list(sl.placeholders):
            ph._element.getparent().remove(ph._element)
        sl.background.fill.solid()
        sl.background.fill.fore_color.rgb = rgb(BG)
        sl.shapes.add_picture(BytesIO(self.logo), E(18.13), E(0.52), E(0.87), E(0.88))
        text(sl, 1.0, 0.62, 16.9, 0.74, title, size=45, bold=True, color=NAVY, font="Georgia",
             spc=-54, ls=0.99)
        runs = [("Source", {"bold": True, "size": 16.5, "color": BODY}), ("  ", {})]
        for i, s in enumerate(sources):
            t, link = (s, None) if isinstance(s, str) else s
            if i:
                runs.append(("  ·  ", {"color": MUTED}))
            runs.append((t, {"color": LINK, "link": link} if link else {"color": MUTED}))
        text(sl, 1.0, 9.99, 17.0, 0.37, [runs], size=17, color=MUTED, wrap=False)
        rect(sl, 1.0, 10.44, 18.0, 0.0104, BORDER)
        self.nav(sl, section)
        text(sl, 18.13, 10.60, 0.96, 0.37, "00 / 27", size=18, color=MUTED)
        return sl

    @staticmethod
    def nav(sl, section):
        x, active = 1.0, SECTIONS.index(section)
        for i, name in enumerate(SECTIONS):
            w = NAV_W[name]
            if i == active:
                text(sl, x, 10.57, w, 0.37, name, size=16.5, bold=True, color=NAVY, wrap=False)
                rect(sl, x, 10.92, w - 0.1, 0.042, AMBER)
            else:
                text(sl, x, 10.57, w, 0.37, name, size=18, color=NAVY if i < active else MUTED,
                     wrap=False)
            if i < len(SECTIONS) - 1:
                text(sl, x + w + 0.06, 10.60, 0.18, 0.37, "›", size=18, color=SEP)
                x += w + 0.31


# --------------------------------------------------------------------------- click builds
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def builds(sl, groups):
    """Fade-up entrance (as in the original deck), one click per group of shapes."""
    if not groups:
        return
    ids = iter(range(3, 100000))
    clicks, bld = [], []
    for g in groups:
        outer, inner = next(ids), next(ids)
        effs = []
        for k, shp in enumerate(g):
            sid = shp.shape_id
            a, b, c, d, e = (next(ids) for _ in range(5))
            node = "clickEffect" if k == 0 else "withEffect"
            tgt = f'<p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl>'
            effs.append(
                f'<p:par><p:cTn id="{a}" presetID="42" presetClass="entr" presetSubtype="0" fill="hold" '
                f'grpId="0" nodeType="{node}"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{b}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/>'
                f'</p:stCondLst></p:cTn>{tgt}<p:attrNameLst><p:attrName>style.visibility</p:attrName>'
                f'</p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>'
                f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{c}" dur="450"/>{tgt}'
                f'</p:cBhvr></p:animEffect>'
                f'<p:anim calcmode="lin" valueType="num"><p:cBhvr><p:cTn id="{d}" dur="450" fill="hold"/>{tgt}'
                f'<p:attrNameLst><p:attrName>ppt_x</p:attrName></p:attrNameLst></p:cBhvr><p:tavLst>'
                f'<p:tav tm="0"><p:val><p:strVal val="#ppt_x"/></p:val></p:tav><p:tav tm="100000"><p:val>'
                f'<p:strVal val="#ppt_x"/></p:val></p:tav></p:tavLst></p:anim>'
                f'<p:anim calcmode="lin" valueType="num"><p:cBhvr><p:cTn id="{e}" dur="450" fill="hold"/>{tgt}'
                f'<p:attrNameLst><p:attrName>ppt_y</p:attrName></p:attrNameLst></p:cBhvr><p:tavLst>'
                f'<p:tav tm="0"><p:val><p:strVal val="#ppt_y+.02"/></p:val></p:tav><p:tav tm="100000"><p:val>'
                f'<p:strVal val="#ppt_y"/></p:val></p:tav></p:tavLst></p:anim></p:childTnLst></p:cTn></p:par>')
            tag = etree.QName(shp._element).localname
            if tag == "sp":
                bld.append(f'<p:bldP spid="{sid}" grpId="0" animBg="1"/>')
            elif tag == "graphicFrame":
                bld.append(f'<p:bldGraphic spid="{sid}" grpId="0"><p:bldAsOne/></p:bldGraphic>')
        clicks.append(
            f'<p:par><p:cTn id="{outer}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>'
            f'<p:childTnLst><p:par><p:cTn id="{inner}" fill="hold"><p:stCondLst><p:cond delay="0"/>'
            f'</p:stCondLst><p:childTnLst>{"".join(effs)}</p:childTnLst></p:cTn></p:par></p:childTnLst>'
            f'</p:cTn></p:par>')
    xml = (
        f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" '
        f'nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" '
        f'dur="indefinite" nodeType="mainSeq"><p:childTnLst>{"".join(clicks)}</p:childTnLst></p:cTn>'
        f'<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond>'
        f'</p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl>'
        f'</p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst>'
        f'<p:bldLst>{"".join(bld)}</p:bldLst></p:timing>')
    timing = etree.fromstring(xml)
    sld = sl._element
    anchor = sld.find(qn("p:clrMapOvr"))
    if anchor is None:
        anchor = sld.find(qn("p:cSld"))
    anchor.addnext(timing)


def flat(*items):
    out = []
    for it in items:
        out.extend(flat(*it) if isinstance(it, (list, tuple)) else [it])
    return out


# --------------------------------------------------------------------------- the 13 slides
def t1(f):
    sl = f.new("What the data look like", "Methods",
               [("scripts/explore_data.py", BLOB + "scripts/explore_data.py"), "figures/eda_series_*.png"])
    sub = text(sl, 1.0, 1.72, 18.0, 0.45, "Last two weeks of the training split: a small, a median and a "
               "large series (dotted lines one week apart)", color=BODY)
    groups = []
    for i, (name, n, img) in enumerate([("Electricity", "370 customers", "eda_series_electricity.png"),
                                         ("Traffic", "963 freeway sensors", "eda_series_traffic.png")]):
        x = 1.0 + i * 9.15
        c = box(sl, x, 2.35, 8.85, 6.95)
        lab = text(sl, x + 0.3, 2.5, 8.2, 0.4, [[(name.upper(), {"bold": True, "color": LINK, "spc": 100}),
                                                 ("   " + n, {"color": MUTED})]], size=18)
        pic = picture(sl, FIG / img, x + 0.2, 2.95, 8.45, 6.2)
        groups.append([c, lab, pic])
    builds(sl, [groups[1]])
    return sl, [sub, *groups[0]]


def t2(f):
    sl = f.new("Two cycles: one day and one week", "Methods",
               [("scripts/explore_data.py", BLOB + "scripts/explore_data.py"), "results/tables/eda.md"])
    c = box(sl, 1.0, 1.85, 11.9, 5.75)
    lab = label(sl, 1.3, 2.0, 11.0, "Mean autocorrelation over all series · training split")
    pic = picture(sl, FIG / "eda_acf.png", 1.2, 2.45, 11.5, 5.0)
    s1 = stat(sl, 13.4, 2.1, "0.86", "at 24 h, one day", "Electricity · Traffic 0.72", color=NAVY, big_w=2.3,
              text_w=3.2)
    s2 = stat(sl, 13.4, 3.55, "0.84", "at 168 h, one week", "Electricity · Traffic 0.71", color=TEAL,
              big_w=2.3, text_w=3.2)
    note = text(sl, 13.4, 5.05, 5.6, 2.4, ["Weekdays and weekends differ, so yesterday alone is not "
                                          "enough: the value one week back matters as much."], size=18,
                color=BODY)
    panel = box(sl, 1.0, 7.85, 18.0, 1.6, fill=PANEL, line=None)
    plab = label(sl, 1.3, 8.0, 12.0, "So every model gets these lags as inputs")
    x, chips = 1.3, []
    for t in ["baselines: same hour 1, 2, 7, 14 days back", "DeepAR: z(t−24), z(t−168)",
              "seasonal naive: m = 24 h"]:
        s, w = chip(sl, x, 8.55, t, size=17, fill=WHITE)
        chips.append(s)
        x += w + 0.25
    builds(sl, [s1 + s2 + [note], [panel, plab, *chips]])
    return sl


def t3(f):
    sl = f.new("Series sizes differ by orders of magnitude", "Methods",
               [("scripts/explore_data.py", BLOB + "scripts/explore_data.py"),
                "figures/eda_scales.png, eda_observed.png"])
    c1 = box(sl, 1.0, 1.85, 11.2, 4.45)
    l1 = label(sl, 1.3, 2.0, 10.6, "Series scale sᵢ = mean |z| on the training split", upper=False)
    p1 = picture(sl, FIG / "eda_scales.png", 1.2, 2.45, 10.8, 3.75)
    c2 = box(sl, 1.0, 6.5, 11.2, 2.95)
    l2 = label(sl, 1.3, 6.62, 10.6, "Share of series observed over time")
    p2 = picture(sl, FIG / "eda_observed.png", 1.2, 7.0, 10.8, 2.4)
    s1 = stat(sl, 12.7, 1.95, "32×", "Electricity: q90 / q10", "Traffic: only 2×", color=NAVY, big_w=2.0, text_w=4.1)
    s2 = stat(sl, 12.7, 3.35, "5%", "of customers start late", "and 1 is all zeros", color=AMBER, big_w=2.0,
              text_w=4.1)
    card = box(sl, 12.7, 4.85, 6.3, 4.6, fill=WHITE)
    cl = label(sl, 13.0, 5.05, 5.8, "What the models do about it")
    body = text(sl, 13.0, 5.6, 5.8, 3.7, [
        {"runs": "divide every window by its own scale: ν (DeepAR) or sᵢ (baselines)", "bullet": True,
         "after": 9},
        {"runs": "give the log of the scale as an input", "bullet": True, "after": 9},
        {"runs": "DeepAR samples training windows in proportion to the scale", "bullet": True}],
        size=18.5, color=BODY)
    builds(sl, [s1 + s2 + [c2, l2, p2], [card, cl, body]])
    return sl


def t4(f):
    sl = f.new("Pinball loss: how a model learns a quantile", "Methods",
               [("scripts/plot_pinball.py", BLOB + "scripts/plot_pinball.py"),
                ("Koenker & Bassett 1978", "https://doi.org/10.2307/1913643"),
                ("tests/test_metrics.py", BLOB + "tests/test_metrics.py")])
    panel = box(sl, 1.0, 1.85, 18.0, 1.45, fill=PANEL, line=None)
    formula = text(sl, 1.4, 1.95, 8.6, 1.25, [[("ρ", {}), ("τ", {"size": 24}), ("(u) = max( τu , (τ − 1)u )",
                                                                                  {})]],
                   size=36, color=NAVY, font="Georgia", anchor="m")
    expl = text(sl, 10.2, 2.0, 8.6, 1.2, ["u = y − q: truth minus forecast. Too low costs τ per unit, "
                                         "too high costs 1 − τ. Averaged over many outcomes, the loss is "
                                         "smallest at the τ-quantile."], size=18.5, color=BODY, anchor="m")
    c = box(sl, 1.0, 3.55, 18.0, 5.85)
    pic = picture(sl, FIG / "pinball_loss.png", 1.6, 3.7, 16.8, 5.55)
    builds(sl, [[c, pic]])
    return sl


def t5(f):
    sl = f.new("Three quantile baselines, one global model", "Methods",
               [("report §2.2", None), ("src/t6/baselines.py", BLOB + "src/t6/baselines.py"),
                ("LightGBM", "https://papers.nips.cc/paper/6907")])
    c1 = box(sl, 1.0, 1.85, 5.6, 7.55)
    l1 = label(sl, 1.3, 2.05, 5.1, "34 features")
    t1_ = text(sl, 1.3, 2.45, 5.1, 0.75, "known at the forecast origin, one row per series and hour ahead",
               size=17, color=MUTED)
    feats, y = [], 3.35
    for t in ["last 24 hours", "same hour 1, 2, 7, 14 days back", "weekly mean and std",
              "hour, weekday, hours ahead", "log of the series scale"]:
        s, _ = chip(sl, 1.3, y, t, size=16.5)
        feats.append(s)
        y += 0.6
    foot = text(sl, 1.3, 6.5, 5.1, 2.7, "All values are divided by the series scale sᵢ, so one model "
                "serves every series.", size=18, color=BODY)
    a1 = arrow(sl, 6.65, 4.9)
    models = []
    for i, (name, what, cost) in enumerate([
            ("Seasonal naive", "copy the value 24 h earlier, add the series' residual quantiles", "< 1 s"),
            ("Linear QR", "19 linear heads, one per quantile, pinball loss, Adam", "3–8 s · 1.7k parameters"),
            ("LightGBM QR", "19 boosted tree models, quantile objective, early stopping", "1.5–3.5 min on CPU")]):
        y = 1.85 + i * 2.6
        c = box(sl, 7.3, y, 6.3, 2.35)
        n = text(sl, 7.6, y + 0.18, 5.8, 0.55, name, size=26, bold=True, color=NAVY, font="Georgia")
        w = text(sl, 7.6, y + 0.8, 5.8, 0.9, what, size=17.5, color=BODY)
        k, _ = chip(sl, 7.6, y + 1.72, cost, size=15.5)
        models += [c, n, w, k]
    a2 = arrow(sl, 13.65, 4.9)
    c3 = box(sl, 14.3, 1.85, 4.7, 7.55, fill=WHITE)
    l3 = label(sl, 14.6, 2.05, 4.2, "Output")
    o1 = text(sl, 14.6, 2.5, 4.2, 1.6, "19 quantiles, τ = 0.05 … 0.95, for each of the next 24 hours; "
              "crossed quantiles are sorted", size=17.5, color=BODY)
    best = text(sl, 14.6, 4.6, 4.2, 0.5, "Best baseline: LightGBM", size=20, bold=True, color=INK)
    v1 = stat(sl, 14.6, 5.25, "0.058", "ρ0.5", "Electricity", color=TEAL, big_w=2.2, size=40, text_w=1.9)
    v2 = stat(sl, 14.6, 6.3, "0.138", "ρ0.5", "Traffic", color=TEAL, big_w=2.2, size=40, text_w=1.9)
    bar = text(sl, 14.6, 7.6, 4.2, 1.6, "the bar DeepAR has to beat", size=18, italic=True, color=MUTED)
    builds(sl, [[a1, *models], [a2, c3, l3, o1, best, *v1, *v2, bar]])
    return sl


def t6(f):
    sl = f.new("Scoring a probabilistic forecast", "Methods",
               [("report §2.5", None), ("src/t6/metrics.py", BLOB + "src/t6/metrics.py"),
                ("Gneiting & Raftery 2007", "https://doi.org/10.1198/016214506000001437")])
    cards = [
        ("ρ-risk · the paper's metric", "Rτ = 2 Σ ρτ(z − q̂τ) / Σ|z|", None, "pinball loss at one level τ, "
         "normalised by the series' size; ρ0.5 equals the normalised absolute error (ND)"),
        ("CRPS · the whole distribution", "CRPS = ∫₀¹ 2 ρτ(y − q̂τ) dτ", None, "pinball loss averaged over "
         "all levels; we use the 19-level grid, and the exact sample form E|X − y| − ½E|X − X′| for DeepAR"),
        ("Coverage (PICP) · calibration", "share of y inside [ q̂lo , q̂hi ]", None, "should match the "
         "nominal level: 0.80 and 0.90"),
        ("Width · sharpness", "Σ( q̂hi − q̂lo ) / Σ|z|", None, "narrower is better, but only at the right "
         "coverage"),
    ]
    groups = []
    for i, (head, formula, _, desc) in enumerate(cards):
        x, y = 1.0 + (i % 2) * 9.15, 1.85 + (i // 2) * 3.4
        c = box(sl, x, y, 8.85, 3.15)
        h = label(sl, x + 0.3, y + 0.22, 8.2, head)
        fm = text(sl, x + 0.3, y + 0.72, 8.2, 0.8, formula, size=28, color=NAVY, font="Georgia")
        d = text(sl, x + 0.3, y + 1.62, 8.2, 1.4, desc, size=18, color=BODY)
        groups.append([c, h, fm, d])
    check = box(sl, 1.0, 8.72, 18.0, 0.7, fill=PANEL, line=None)
    ct = text(sl, 1.3, 8.72, 17.4, 0.7, [[("Checked against known answers ", {"bold": True, "color": NAVY}),
                                          ("(tests/test_metrics.py): ρ0.5 = ND, and the CRPS matches the "
                                           "closed form of a Gaussian forecast", {})]], size=18, anchor="m")
    builds(sl, [groups[2] + groups[3], [check, ct]])
    return sl


def t7(f):
    sl = f.new("Error follows the clock, not the horizon", "Results",
               [("report §3.4, Figure 4", None), ("scripts/summarize.py", BLOB + "scripts/summarize.py")])
    c = box(sl, 1.0, 1.85, 18.0, 5.75)
    pic = picture(sl, FIG / "crps_by_horizon.png", 1.3, 1.95, 17.4, 5.55)
    items = [("Hours ahead = hour of day", "every forecast starts at 01:00 (Electricity) or 17:00 (Traffic)"),
             ("Night and rush hour are hardest", "Traffic peaks at h ≈ 10 (night, small values) and "
              "h ≈ 16 (morning rush)"),
             ("Student-t DeepAR wins at the peaks", "lowest Traffic CRPS at almost every hour; its heavy "
              "tail absorbs the rush-hour spikes")]
    cards = []
    for i, (h, d) in enumerate(items):
        x = 1.0 + i * 6.1
        b = box(sl, x, 7.8, 5.8, 1.62, fill=WHITE)
        n = text(sl, x + 0.25, 7.9, 0.6, 0.5, f"0{i + 1}", size=20, bold=True, color=AMBER, font="Georgia")
        hh = text(sl, x + 0.85, 7.92, 4.8, 0.45, h, size=18.5, bold=True, color=INK)
        dd = text(sl, x + 0.85, 8.38, 4.8, 1.0, d, size=16, color=MUTED)
        cards.append([b, n, hh, dd])
    builds(sl, [cards[0] + cards[1], cards[2]])
    return sl


def t8(f):
    sl = f.new("Deep vs non-deep: who wins, and why", "Results",
               [("report §3.4–3.5", None), ("results/metrics/*.json", REPO + "/tree/main/results/metrics")])
    groups = []
    blocks = [
        ("Why LightGBM is so strong", AMBER,
         ["explicit lags at 24, 48, 168 and 336 h carry most of the signal",
          "trained on the pinball loss, which is the evaluation metric itself"],
         ("0.058", "best Electricity ρ0.5")),
        ("Where DeepAR wins", TEAL,
         ["Traffic with a Student-t likelihood: ρ0.9 0.088 vs 0.100",
          "one network of 45–57k parameters instead of 19 models",
          "joint sample paths, e.g. for a daily total"],
         ("0.088", "best Traffic ρ0.9")),
    ]
    for i, (head, col, bullets, (big, cap)) in enumerate(blocks):
        x = 1.0 + i * 9.15
        c = box(sl, x, 1.85, 8.85, 3.6)
        h = text(sl, x + 0.3, 2.0, 5.6, 0.55, head, size=26, bold=True, color=NAVY, font="Georgia")
        b = text(sl, x + 0.3, 2.7, 5.4, 2.6, [{"runs": t, "bullet": True, "after": 6,
                                               "bullet_color": col} for t in bullets], size=17.5)
        s = text(sl, x + 5.9, 2.35, 2.75, 0.9, big, size=44, bold=True, color=col, font="Georgia", align="c")
        sc = text(sl, x + 5.9, 3.25, 2.75, 0.8, cap, size=16, color=MUTED, align="c")
        groups.append([c, h, b, s, sc])
    c3 = box(sl, 1.0, 5.7, 8.85, 3.72)
    l3 = label(sl, 1.3, 5.82, 8.2, "DeepAR tune-week NLL · 3 seeds")
    p3 = picture(sl, FIG / "deepar_training.png", 1.15, 6.22, 8.55, 3.12)
    c4 = box(sl, 10.15, 5.7, 8.85, 3.72)
    l4 = label(sl, 10.45, 5.82, 8.2, "Cost per run")
    rows = []
    for j, (v, d) in enumerate([("2–5 min", "DeepAR, 4 GB laptop GPU; stops after 40–100 epochs"),
                                ("2–3 min", "LightGBM, 19 models on CPU"),
                                ("3–8 s", "linear quantile regression")]):
        y = 6.35 + j * 0.98
        rows.append(text(sl, 10.45, y, 2.4, 0.7, v, size=30, bold=True, color=NAVY, font="Georgia",
                         anchor="m"))
        rows.append(text(sl, 12.9, y, 5.9, 0.7, d, size=17.5, color=BODY, anchor="m"))
    builds(sl, [groups[1], [c3, l3, p3, c4, l4, *rows]])
    return sl


def t9(f):
    sl = f.new("Calibration beyond 90% coverage", "Results",
               [("report §4, Figure 7", None), ("scripts/run_extra_analysis.py",
                                                BLOB + "scripts/run_extra_analysis.py")])
    c = box(sl, 1.0, 1.85, 11.6, 6.0)
    lab = label(sl, 1.3, 2.0, 11.0, "Observed P(y ≤ q̂τ) − τ for all 19 levels  ·  0 is perfect", upper=False)
    pic = picture(sl, FIG / "extra_calibration.png", 1.2, 2.45, 11.2, 5.3)
    s1 = stat(sl, 13.0, 1.95, "0.031", "DeepAR Gaussian", "quantiles too spread: S-shape", color=RED,
              big_w=2.4, size=44, text_w=3.5)
    s2 = stat(sl, 13.0, 3.35, "0.013", "LightGBM QR", "and 0.014 on Traffic", color=TEAL,
              big_w=2.4, size=44, text_w=3.5)
    cap = text(sl, 13.0, 4.85, 6.0, 1.3, "QCE: mean |observed − τ| over the 19 levels, on Electricity "
               "unless stated; PatchTST 0.010, seasonal naive 0.014",
               size=16, color=MUTED, italic=True)
    why = box(sl, 1.0, 8.1, 18.0, 1.32, fill=PANEL, line=None)
    wt = text(sl, 1.3, 8.1, 17.4, 1.32, [[("Why it matters: ", {"bold": True, "color": NAVY}),
                                          ("a model can reach 90% coverage overall and still be wrong at "
                                           "every other level. The models that fit each quantile "
                                           "directly are the best calibrated on Electricity.", {})]],
              size=18, anchor="m")
    builds(sl, [s1, s2 + [cap, why, wt]])
    return sl


def bar_chart(sl, x, y, w, h, cats, vals, fmt, colors, vmax):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("value", vals)
    gf = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, E(x), E(y), E(w), E(h), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = False
    ch.font.name, ch.font.size = "Arial", Pt(16)
    ch.font.color.rgb = rgb(BODY)
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.vary_by_categories = False
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold = Pt(17), True
    dl.font.color.rgb = rgb(INK)
    ser = plot.series[0]
    for i, col in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(col)
    ca = ch.category_axis
    ca.reverse_order = True
    ca.has_major_gridlines = False
    ca.format.line.color.rgb = rgb(BORDER)
    ca.tick_labels.font.size = Pt(16)
    ca.tick_labels.font.color.rgb = rgb(BODY)
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale, va.maximum_scale = 0, vmax
    return gf


def t10(f):
    sl = f.new("Averaging the quantiles of several models", "Results",
               [("results/tables/extra.md", BLOB + "results/tables/extra.md"),
                ("Lichtendahl et al. 2013", "https://doi.org/10.1287/mnsc.1120.1667")])
    cats = ["LightGBM QR", "PatchTST", "DeepAR Student-t", "DeepAR-t + LightGBM", "4-model average*"]
    cols = [GREY, GREY, NAVY, AMBER, AMBER]
    groups = []
    for i, (head, vals, fmt, vmax) in enumerate([
            ("CRPS · Electricity · lower is better", [0.046, 0.046, 0.047, 0.044, 0.042], "0.000", 0.058),
            ("Customers below 80% coverage · Electricity", [0.095, 0.133, 0.133, 0.062, 0.038], "0.0%",
             0.17)]):
        x = 1.0 + i * 9.15
        c = box(sl, x, 1.85, 8.85, 5.6)
        h = label(sl, x + 0.3, 2.02, 8.2, head)
        ch = bar_chart(sl, x + 0.2, 2.5, 8.45, 4.85, cats, vals, fmt, cols, vmax)
        groups.append([c, h, ch])
    notes = []
    for j, (h, d) in enumerate([
            ("How", "average the 19 quantiles of each model, level by level"),
            ("Traffic: too wide", "the 4-model average covers 96.8% instead of 90%"),
            ("*Caveat", "includes Chronos-2 (alone 0.040), which saw these benchmarks in pretraining")]):
        x = 1.0 + j * 6.1
        b = box(sl, x, 7.7, 5.8, 1.72, fill=PANEL, line=None)
        hh = text(sl, x + 0.3, 7.82, 5.3, 0.45, h, size=18.5, bold=True, color=NAVY)
        dd = text(sl, x + 0.3, 8.3, 5.3, 1.05, d, size=16.5, color=BODY)
        notes += [b, hh, dd]
    builds(sl, [groups[1], notes])
    return sl


def t11(f):
    sl = f.new("What this means for energy planning", "Extension",
               [("report §5, Implications for energy planning", None),
                ("report Table 11", None)])
    steps = [("STEP 1", "Forecast quantiles", "q0.05 … q0.95 for every customer and each of the next 24 "
              "hours"),
             ("STEP 2", "Set the reserve", "buy or reserve up to q0.9: a shortfall in only 1 hour in 10, "
              "if the forecast is calibrated"),
             ("STEP 3", "Keep it calibrated", "check coverage per customer, and recalibrate online with a "
              "7-day window + ACI: no retraining")]
    groups = []
    for i, (k, h, d) in enumerate(steps):
        x = 1.0 + i * 6.15
        c = box(sl, x, 1.85, 5.5, 3.3)
        kk = text(sl, x + 0.3, 2.05, 4.9, 0.4, k, size=18, bold=True, color=LINK, font="Georgia", spc=126)
        hh = text(sl, x + 0.3, 2.5, 4.9, 0.6, h, size=28.5, bold=True, color=NAVY, font="Georgia")
        dd = text(sl, x + 0.3, 3.25, 4.9, 1.8, d, size=18.5, color=BODY)
        g = [c, kk, hh, dd]
        if i < 2:
            g.append(arrow(sl, x + 5.5, 2.95, 0.65, 1.1))
        groups.append(g)
    panel = box(sl, 1.0, 5.45, 18.0, 2.75, fill=WHITE)
    pl = label(sl, 1.3, 5.62, 17.0, "Average coverage hides customers · Electricity, +30% load shift from day 8")
    v1 = stat(sl, 1.3, 6.2, "0.67", "static CQR", "coverage on the shifted customers", color=RED, big_w=2.3,
              text_w=3.7)
    v2 = stat(sl, 7.6, 6.2, "0.89", "7-day window + ACI", "target 0.90, no retraining", color=TEAL,
              big_w=2.3, text_w=3.2)
    v3 = stat(sl, 13.4, 6.2, "1 in 10", "customers < 80%", "no shift, single models", color=AMBER,
              big_w=2.6, size=40, text_w=2.9)
    quote = text(sl, 1.0, 8.45, 18.0, 0.95, "“A utility that calibrates its intervals once will under-reserve "
                 "exactly for the customers whose consumption changed.”  — our report, §5", size=19,
                 italic=True, color=MUTED, anchor="m")
    builds(sl, [groups[1] + groups[2], [panel, pl, *v1, *v2, *v3, quote]])
    return sl, groups[0]


def t12(f):
    sl = f.new("The code: one pipeline, one command per step", "Conclusion",
               [("code", REPO), ("README.md", BLOB + "README.md")])
    lab = label(sl, 1.0, 1.8, 18.0, "src/t6  ·  7 modules, installed with  pip install -e .", upper=False)
    mods = [("data.py", "download, dense matrix, chronological splits"),
            ("baselines.py · deepar.py · patchtst.py", "the models, all output 19 quantiles"),
            ("conformal.py", "split, CQR, ACI, sliding window"),
            ("metrics.py", "ρ-risk, CRPS, coverage, width")]
    widths = [3.75, 5.05, 3.75, 3.75]
    x, flow = 1.0, []
    for i, ((n, d), w) in enumerate(zip(mods, widths)):
        c = box(sl, x, 2.3, w, 2.15)
        nn = text(sl, x + 0.25, 2.45, w - 0.4, 0.95, n, size=19.5, bold=True, color=NAVY, font="Georgia")
        dd = text(sl, x + 0.25, 3.35, w - 0.4, 1.0, d, size=16.5, color=BODY)
        flow += [c, nn, dd]
        x += w
        if i < 3:
            flow.append(arrow(sl, x, 2.85, 0.5, 1.0))
            x += 0.5
    term = box(sl, 1.0, 4.8, 11.3, 3.6, fill=INK, line=None)
    tl = text(sl, 1.35, 4.95, 10.7, 0.4, "REPRODUCE", size=16, bold=True, color=AMBER, spc=100)
    cmds = text(sl, 1.35, 5.4, 10.8, 2.9, [
        "pip install -r requirements.txt && pip install -e .",
        "python scripts/run_baselines.py --config configs/baselines.yaml",
        "python scripts/run_deepar.py --config configs/deepar_main.yaml",
        "python scripts/run_conformal.py",
        "python scripts/summarize.py"], size=16.5, color="E9EEFB", font="Courier New", ls=1.3)
    side = box(sl, 12.6, 4.8, 6.4, 3.6, fill=WHITE)
    sl_ = label(sl, 12.9, 4.95, 5.9, "Every run is recorded")
    st = text(sl, 12.9, 5.45, 5.9, 2.9, [
        {"runs": "one YAML config per experiment (6)", "bullet": True, "after": 7},
        {"runs": "metrics, training time, parameters and hardware saved as JSON", "bullet": True,
         "after": 7},
        {"runs": "one script rebuilds every table and figure", "bullet": True}], size=17.5)
    foot = text(sl, 1.0, 8.65, 18.0, 0.7, [[("12 scripts · 6 configs · 7 modules", {"bold": True,
                                                                                    "color": NAVY}),
                                            ("   — all results in the report come from these commands",
                                             {"color": MUTED})]], size=18, anchor="m")
    builds(sl, [[term, tl, cmds, side, sl_, st, foot]])
    return sl, [lab, *flow]


def t13(f):
    sl = f.new("How we checked the code", "Conclusion",
               [("tests/", REPO + "/tree/main/tests"), (".github/workflows/tests.yml",
                                                        BLOB + ".github/workflows/tests.yml")])
    term = box(sl, 1.0, 1.85, 7.6, 4.3, fill=INK, line=None)
    tt = text(sl, 1.35, 2.05, 7.0, 3.9, [
        [("$ ", {"color": AMBER}), ("pytest -q", {})],
        "........................................",
        [("40 passed", {"color": "7FD8B8", "bold": True}), (" in 2.5 s", {})],
        "",
        [("# synthetic data: no download, no GPU", {"color": GREY})]], size=19, color="E9EEFB",
        font="Courier New", ls=1.35)
    big = text(sl, 1.0, 6.45, 7.6, 1.3, "40 tests", size=60, bold=True, color=NAVY, font="Georgia")
    ci, _ = chip(sl, 1.0, 7.85, "GitHub Actions: run on every push ✓", size=18, fill=CHIP)
    checks = [("No look-ahead", "Scramble every value after the forecast origin: the features and the "
               "seasonal naive forecast must not change. An injected one-hour leak is caught."),
              ("Honest splits", "Chronological, contiguous, 7 / 14 / 7 days; the scale factor uses "
               "training data only; rolling folds move back one week."),
              ("Metrics = known answers", "The pinball minimiser is the quantile; ρ0.5 = ND; the CRPS "
               "matches the closed form of a Gaussian forecast.")]
    cards = []
    for i, (h, d) in enumerate(checks):
        y = 1.85 + i * 2.55
        c = box(sl, 9.0, y, 10.0, 2.3)
        n = text(sl, 9.3, y + 0.2, 0.8, 0.6, f"0{i + 1}", size=26, bold=True, color=AMBER, font="Georgia")
        hh = text(sl, 10.1, y + 0.2, 8.6, 0.55, h, size=24, bold=True, color=NAVY, font="Georgia")
        dd = text(sl, 10.1, y + 0.85, 8.6, 1.35, d, size=17.5, color=BODY)
        cards += [c, n, hh, dd]
    builds(sl, [cards, [ci]])
    return sl, [term, tt, big]


# --------------------------------------------------------------------------- notes
NEW_NOTES = {
    "T1": "Thanks, Khánh. Before modelling, we looked at the data: the last two weeks of training for a "
          "small, a median and a large Electricity customer.\n(CLICK) Traffic sensors look similar. Every "
          "series repeats each day, weekends are quieter, but levels and shapes differ a lot between series.",
    "T2": "Averaged over all series, the autocorrelation peaks at 24 hours and again at 168 hours, one week.\n"
          "(CLICK) On Electricity it is 0.86 and 0.84, on Traffic 0.72 and 0.71.\n(CLICK) So every model gets "
          "these lags: the baselines see the same hour one, two, seven and fourteen days back, and DeepAR "
          "the values 24 and 168 hours back.",
    "T3": "Sizes are the second challenge.\n(CLICK) On Electricity, the 90th-percentile customer uses 32 times "
          "more than the 10th; on Traffic, only twice as much. Five percent of customers also start late.\n"
          "(CLICK) So every model divides each series by its own scale, and DeepAR samples training windows "
          "in proportion to it.",
    "T4": "How does a model learn a quantile? With the pinball loss: a forecast that is too low costs tau "
          "per unit, one that is too high costs one minus tau.\n(CLICK) Averaged over many outcomes, the "
          "loss is smallest exactly at the tau-quantile, the dots on the right. So training with it gives "
          "quantiles directly, with no assumed distribution.",
    "T5": "Our three baselines use this loss. Each is one global model for all series, with 34 features "
          "known at the forecast origin, divided by the series scale.\n(CLICK) Seasonal naive copies "
          "yesterday; linear and LightGBM quantile regression learn all 19 quantiles.\n(CLICK) LightGBM is "
          "the strongest baseline: the bar DeepAR has to beat.",
    "T6": "We score forecasts four ways. The rho-risk, the paper's metric, is a normalised pinball loss at "
          "one level; the CRPS averages it over all levels, so it scores the whole distribution.\n(CLICK) "
          "Coverage measures calibration, and width measures sharpness.\n(CLICK) Our tests check these "
          "against known answers, such as the exact CRPS of a Gaussian. Khánh will now explain DeepAR.",
    "T7": "Thanks, Khánh. Let's look closer. Every forecast starts at the same hour, so the hour ahead is "
          "also the hour of the day.\n(CLICK) The error follows the daily cycle: on Traffic, the night and "
          "the morning rush are hardest.\n(CLICK) The Student-t DeepAR is best at almost every Traffic hour, "
          "most clearly at rush hour, where its heavy tail absorbs the peaks.",
    "T8": "Why is LightGBM so strong? It sees the key lags explicitly, and it is trained on the pinball "
          "loss, the metric itself.\n(CLICK) DeepAR wins on Traffic with Student-t, uses one small network "
          "instead of 19 models, and gives joint sample paths.\n(CLICK) Its training is stable across seeds "
          "and takes two to five minutes on a laptop GPU.",
    "T9": "Ninety percent coverage is just one level. This plot checks all 19: the observed share below "
          "each quantile, minus the level; zero is perfect.\n(CLICK) The Gaussian DeepAR curves up and "
          "down: its quantiles are too spread, with an error of 0.031.\n(CLICK) LightGBM, which fits each "
          "quantile directly, stays close to zero on both datasets: 0.013 and 0.014.",
    "T10": "Can averaging do better? We averaged the quantiles of several models, level by level. DeepAR "
           "plus LightGBM lowers the Electricity CRPS to 0.044, and four models to 0.042.\n(CLICK) It also "
           "halves the share of customers below 80 percent coverage.\n(CLICK) On Traffic, though, the "
           "average is too wide. Khánh continues with newer models.",
    "T11": "Thanks, Khánh. What does this mean for an energy company?\n(CLICK) It can reserve up to the 90 "
           "percent quantile and expect a shortfall in only one hour in ten, if the forecast stays "
           "calibrated.\n(CLICK) Calibrating once is not enough: customers whose load rose kept 67 percent "
           "coverage, against 89 with online recalibration, which needs no retraining.",
    "T12": "All of this runs from one small codebase: seven modules, from data loading and splits, through "
           "the models and conformal methods, to the metrics.\n(CLICK) Each experiment has one config file "
           "and one command. Every run saves its metrics, training time, parameter count and hardware, and "
           "one script rebuilds all the tables and figures in the report.",
    "T13": "How do we know the code is right? Forty automatic tests. (DEMO) Forty passed, in three "
           "seconds.\n(CLICK) They check that no feature looks into the future, even by one hour; that the "
           "splits are chronological; and that the metrics match known answers.\n(CLICK) GitHub Actions "
           "runs them on every push. Khánh will conclude.",
}

# Live test run during a slide: extra seconds on top of the spoken script, the short cue shown in the
# speaker notes, and the full instructions written into TRANSCRIPT.md at the (DEMO) marker.
DEMO_SECONDS = {"T13": 5}
DEMO_CUE = ("[DEMO] At (DEMO): switch to the prepared terminal, press Enter, let “40 passed” show for a "
            "second, switch back and continue. Setup: see “Before recording” in Slides/TRANSCRIPT.md.")
DEMO_RUN = 'docker run --rm -v "${PWD}:/repo" -w /repo t6-test python -m pytest -q -p no:cacheprovider'
DEMO_SETUP = f"""## Before recording: the test demo on slide 25

On slide 25 Tân runs the test suite live. The tests are on the branch `tan/foundation-tests`, so run them
from a checkout of that branch. They need no data download and no GPU. On Windows with Smart App Control,
the local Python cannot load pandas, so the tests run in Docker.

1. Start Docker Desktop and wait until it says "Engine running".
2. Open PowerShell in the repository folder (the checkout of `tan/foundation-tests`, the one that has a
   `tests` folder with `test_*.py` files).
3. Build the test image (one time only, about a minute):

   ```powershell
   "FROM python:3.12-slim`nRUN pip install --no-cache-dir numpy pandas PyYAML matplotlib pytest" | docker build -t t6-test -
   ```

4. Do a dry run, so the recording is fast. It must end with `40 passed`:

   ```powershell
   {DEMO_RUN}
   ```

5. Make it readable on video: run `cls`, enlarge the font (Ctrl + mouse wheel), then type the command
   from step 4 again (or press the Up arrow) and **do not press Enter yet**. Keep this window next to
   the slide show, ready to switch to with Alt + Tab.

Without Docker, on a machine where pandas works: `pip install -e ".[test]"`, then `pytest -q`.
To show the look-ahead tests by name instead, add `-v -k future` to the command.
If a live switch is awkward, record the terminal as a separate 5-second clip and cut it in at (DEMO).

"""
# Background notes printed under a slide's script in TRANSCRIPT.md (not read aloud, not in the deck).
BACKGROUND = {"T13": """> **What the 40 tests check** (background, not read aloud). They run on a small synthetic
> panel (60 days, 3 series with daily and weekly cycles, sizes 1, 50 and 1000, one late start), so the right
> answers are known. They check that the code is correct, not how accurate the models are.
>
> - **No look-ahead** (10, `tests/test_features.py`): replace every value after the forecast origin with
>   noise; the features and the seasonal naive forecast must not change. A deliberately injected
>   one-hour leak makes 3 of them fail.
> - **Honest splits** (11, `tests/test_data.py`): train → tune 7 d → calib 14 d → test 7 d, in time order
>   with no gaps or overlap; origins stay inside their split; the scale uses training data only and skips
>   missing values; rolling folds move back exactly one week.
> - **Metrics = known answers** (16, `tests/test_metrics.py`): pinball loss by hand and minimised at the
>   true quantile; ρ0.5 = ND; both CRPS versions match the Gaussian closed form; a calibrated forecast
>   covers ~90%; sorting crossed quantiles never increases the loss.
> - **EDA script** (3, `tests/test_explore.py`): `scripts/explore_data.py` runs end to end, writes every
>   figure and the table, and its statistics are right on the synthetic data.
"""}

DEMO_BLOCK = f"""> **(DEMO) — live test run, about 5 s.** Alt + Tab to the prepared terminal and press Enter on
>
> ```powershell
> {DEMO_RUN}
> ```
>
> Wait for `40 passed in …s`, say “Forty passed, in three seconds”, then Alt + Tab back to the slides and
> continue with the next (CLICK). Setup: "Before recording" at the top of this file."""

# hand-over sentences in the original notes that change now that Khánh presents all original slides
HANDOVER = {
    1: [("Tân will start with the problem.", "Let me start with the problem.")],
    2: [("Thanks, Khánh. ", "")],
    4: [("Khánh will now explain DeepAR.", "Tân will now show what the data look like, and how we score "
                                            "the forecasts.")],
    8: [(" Tân continues with conformal calibration.", " Next, conformal calibration.")],
    9: [("Thank you. ", ""), ("fourteen changes little.", "fourteen changes little. Tân will now take a "
                                                         "closer look at these results.")],
    10: [("We also added newer models", "Thanks, Tân. We also added newer models"),
         (" Khánh will present our extension.", " Now our extension.")],
    11: [("Thanks, Tân. ", "")],
    12: [("Tân will conclude.", "Tân will now discuss what this means in practice, and how we built and "
                                "checked the code.")],
    13: [("To conclude:", "Thanks, Tân. To conclude:")],
}
HEADER = re.compile(r"^(KHÁNH|TÂN) · (\d+):(\d\d) \((\d+:\d\d)–(\d+:\d\d)\)\. ?(.*)$")


def mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def words(script):
    return len(script.replace("(CLICK)", "").replace("(DEMO)", "").split())


def slide_title(s):
    tops = [sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()
            and sh.top < E(1.6) and sh.width > E(5)]
    return min(tops, key=lambda sh: sh.top).text_frame.text.strip().replace("\n", " ").replace("\v", " ")


def write_transcript(order, rev, tan_total):
    out = ["# Group 6 · Topic 6 — presentation transcript", "",
           f"Recorded video, 10:00 in total: Khánh {mmss(TALK_SECONDS - tan_total)} on 14 slides, "
           f"Tân {mmss(tan_total)} on 13 slides. Generated from the speaker notes of "
           "`Slides/G6_Final_with_Tan.pptx` by `Slides/build_tan_slides.py`; edit the notes or the "
           "script, not this file. (CLICK) marks the next animation step. Khánh's times are suggested "
           "cuts of his draft scripts so that the whole talk fits in 10 minutes.", "",
           "| # | Slide | Speaker | Time |", "|---|---|---|---|"]
    body = []
    for n, s in enumerate(order, start=1):
        notes = s.notes_slide.notes_text_frame.text.replace("\v", "\n").strip()
        head, _, script = notes.partition("\n")
        m = HEADER.match(head.strip())
        who, span = m.group(1), f"{m.group(4)}–{m.group(5)}"
        title = "Title slide" if n == 1 else slide_title(s)
        out.append(f"| {n} | {title} | {who.title()} | {span} |")
        script = re.sub(r"\s*\[Suggested time.*?\]", "", script.strip())
        script = script.replace(DEMO_CUE, "").strip().replace("\n", "\n\n")
        if "(DEMO)" in script:
            before, after = script.split("(DEMO)", 1)
            script = f"{before.rstrip()}\n\n{DEMO_BLOCK}\n\n{after.strip()}"
        body += [f"## {n:02d} · {title}", "", f"**{who.title()}** · {span} · {m.group(2)}:{m.group(3)}", "",
                 script, ""]
        if rev.get(id(s)) in BACKGROUND:
            body += [BACKGROUND[rev[id(s)]]]
    (ROOT / "Slides" / "TRANSCRIPT.md").write_text("\n".join(out + ["", DEMO_SETUP] + body),
                                                    encoding="utf-8")


def main():
    prs = Presentation(str(SRC))
    orig = list(prs.slides)
    assert len(orig) == 14, len(orig)
    logo = next(sh for sh in orig[3].shapes if sh.shape_type == 13).image.blob
    f = Frame(prs, logo)

    made = {}
    for key, fn in [("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5), ("T6", t6), ("T7", t7),
                    ("T8", t8), ("T9", t9), ("T10", t10), ("T11", t11), ("T12", t12), ("T13", t13)]:
        out = fn(f)
        sl = out[0] if isinstance(out, tuple) else out
        made[key] = sl

    # click counts must match the (CLICK) markers of the script
    for key, sl in made.items():
        t = sl._element.find(qn("p:timing"))
        n_click = 0 if t is None else len(t.findall(".//" + qn("p:cond") + "[@delay='indefinite']"))
        assert n_click == NEW_NOTES[key].count("(CLICK)"), (key, n_click)

    # ---- order: 1–4, T1–T6, 5–9, T7–T10, 10–12, T11–T13, 13–14
    order = (orig[0:4] + [made[f"T{i}"] for i in range(1, 7)] + orig[4:9] +
             [made[f"T{i}"] for i in range(7, 11)] + orig[9:12] + [made[f"T{i}"] for i in range(11, 14)] +
             orig[12:14])
    sld_ids = prs.slides._sldIdLst
    by_rid = {prs.part.related_part(el.rId).partname: el for el in sld_ids}
    els = [by_rid[s.part.partname] for s in order]
    for el in list(sld_ids):
        sld_ids.remove(el)
    for el in els:
        sld_ids.append(el)

    # ---- timing: new slides from their word count, original slides scaled to the rest of 10:00
    new_secs = {k: round(words(v) / WPM * 60) + DEMO_SECONDS.get(k, 0) for k, v in NEW_NOTES.items()}
    tan_total = sum(new_secs.values())
    orig_secs = []
    for s in orig:
        m = HEADER.match(s.notes_slide.notes_text_frame.text.split("\n")[0].strip())
        orig_secs.append(int(m.group(2)) * 60 + int(m.group(3)))
    scale = (TALK_SECONDS - tan_total) / sum(orig_secs)
    sugg = [max(5, round(x * scale)) for x in orig_secs]
    sugg[1] += TALK_SECONDS - tan_total - sum(sugg)       # absorb rounding so the total is exactly 10:00

    t = 0
    rev = {id(v): k for k, v in made.items()}
    for n, s in enumerate(order, start=1):
        # page number
        for sh in s.shapes:
            if sh.has_text_frame and re.fullmatch(r"\d\d / (14|27)", sh.text_frame.text.strip()):
                sh.text_frame.paragraphs[0].runs[0].text = f"{n:02d} / {TOTAL}"
        ns = s.notes_slide
        if ns.notes_placeholder is None:          # the notes master has no body: copy one from slide 1
            import copy
            body = copy.deepcopy(orig[0].notes_slide.notes_placeholder._element)
            ns.shapes._spTree.append(body)
        tf = ns.notes_text_frame
        if id(s) in rev:
            key = rev[id(s)]
            d = new_secs[key]
            clicks = NEW_NOTES[key].count("(CLICK)")
            cl = f"{clicks} click{'s' if clicks > 1 else ''}." if clicks else "No builds."
            if key in DEMO_SECONDS:
                cl += f" Live test demo, {DEMO_SECONDS[key]} s included."
            demo = f"\n\n{DEMO_CUE}" if key in DEMO_SECONDS else ""
            tf.text = f"TÂN · {mmss(d)} ({mmss(t)}–{mmss(t + d)}). {cl}\n\n{NEW_NOTES[key]}{demo}"
        else:
            i = orig.index(s)
            d = sugg[i]
            lines = tf.text.split("\n")
            m = HEADER.match(lines[0].strip())
            rest = m.group(6)
            lines[0] = (f"KHÁNH · {mmss(d)} ({mmss(t)}–{mmss(t + d)}). {rest} "
                        f"[Suggested time to fit 10:00 with Tân's slides; draft script ≈ {m.group(2)}:{m.group(3)}.]")
            body = "\n".join(lines)
            for old, new in HANDOVER.get(i + 1, []):
                assert old in body, (i + 1, old)
                body = body.replace(old, new, 1)
            tf.text = body
        t += d
    assert t == TALK_SECONDS, t
    prs.save(str(OUT))
    write_transcript(order, rev, tan_total)
    print(f"wrote {OUT.name}: {len(order)} slides, Tân {mmss(tan_total)}, "
          f"Khánh {mmss(TALK_SECONDS - tan_total)}")
    for k, v in new_secs.items():
        print(f"  {k:>3}: {words(NEW_NOTES[k])} words, {v} s")


if __name__ == "__main__":
    main()
