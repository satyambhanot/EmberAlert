"""Build the Ember Alert video deck as an editable .pptx on the University of Calgary "Dynamic" template.

Only the Python standard library is used. Run from the repository root::

    python3 docs/slides/build_deck.py

* The template is ``docs/slides/Dynamic.potx`` (not stored in git; copy it there, or pass ``--template``).
* Numbers on the slides are read from ``results/*.csv`` and checked against the headline figures, so the
  deck cannot drift from the saved results.
* Speaker notes come from ``docs/video/script.md`` (one ``## Slide N`` block per slide).
* Animations (click-triggered fades and wipes) and slide transitions (fade, one morph) are real PowerPoint
  timing XML, so they stay editable in PowerPoint. The PDF export shows every element.
* Rebuilding overwrites hand edits made to the .pptx.
"""

import argparse
import csv
import re
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path("docs/slides/EmberAlert_slides.pptx")
TEMPLATE = Path("docs/slides/Dynamic.potx")
SCRIPT = Path("docs/video/script.md")
EMU = 914400
RED, BLACK, WHITE, GREY, TINT, LINE = "D6001C", "000000", "FFFFFF", "595959", "FBEAE8", "BFBFBF"
WARM, PALE = "8C857B", "F2A9AD"  # template dark-2 for baselines, a light red for the other models

NS = (
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
)
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CT = "application/vnd.openxmlformats-officedocument.presentationml"
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def emu(inches):
    return int(round(inches * EMU))


def xfrm(x, y, w, h, tag="a:xfrm", flip=""):
    return f'<{tag}{flip}><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></{tag}>'


def solid(color):
    return f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'


def para(text, size=22, bold=False, color=BLACK, align="l", bullet=False, after=0, italic=False):
    ppr_inner = f'<a:spcAft><a:spcPts val="{after * 100}"/></a:spcAft>'
    if bullet:
        attrs = f'algn="{align}" marL="285750" indent="-285750"'
        ppr_inner += '<a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>'
    else:
        attrs = f'algn="{align}" marL="0" indent="0"'
        ppr_inner += "<a:buNone/>"
    rpr = f'lang="en-CA" sz="{int(size * 100)}" b="{int(bold)}" i="{int(italic)}" dirty="0"'
    return (
        f"<a:p><a:pPr {attrs}>{ppr_inner}</a:pPr><a:r><a:rPr {rpr}>{solid(color)}</a:rPr>"
        f"<a:t>{escape(text)}</a:t></a:r></a:p>"
    )


# ------------------------------------------------------------------ results used on the slides


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {row["name"]: row for row in csv.DictReader(f)}


TEST = load("results/test_metrics.csv")
CV = load("results/cv_summary.csv")
LATER = load("results/chronological/test_metrics.csv")
LATER_CV = load("results/chronological/cv_summary.csv")


def f3(value):
    return f"{float(value):.3f}"


def pct(value, digits=1):
    return f"{100 * float(value):.{digits}f}%"


def check(value, expected, tol, label):
    assert abs(float(value) - expected) <= tol, f"{label}: results say {value}, slide text says {expected}"


NAMES = {
    "dummy": "Dummy baseline",
    "size_only_logreg": "Size-only baseline",
    "linear_svc": "Linear SVC",
    "logreg": "Logistic Regression",
    "gradient_boosting": "Gradient Boosting",
    "knn": "k-NN",
    "random_forest": "Random Forest",
    "svc_rbf": "SVC (RBF)",
}
FULL = ["gradient_boosting", "svc_rbf", "linear_svc", "logreg", "random_forest", "knn"]

# headline figures quoted in the text of the slides; each is checked against the saved results
check(TEST["gradient_boosting"]["test_ap"], 0.610, 5e-4, "GB test AP")
check(TEST["size_only_logreg"]["test_ap"], 0.444, 5e-4, "size-only test AP")
check(TEST["gradient_boosting"]["recall_10"], 0.871, 5e-4, "GB recall at 10%")
check(TEST["size_only_logreg"]["recall_10"], 0.747, 5e-4, "size-only recall at 10%")
check(CV["size_only_logreg"]["oof_ap"], 0.519, 5e-4, "size-only OOF AP")
check(CV["linear_svc"]["oof_ap"], 0.629, 5e-4, "linear SVC OOF AP")
check(LATER["linear_svc"]["test_ap"], 0.735, 5e-4, "linear SVC chronological AP")
check(LATER["gradient_boosting"]["test_ap"], 0.687, 5e-4, "GB chronological AP")

# confusion counts at the 10% budget (the top 557 of the 5,566 test fires), derived from the saved metrics
N_TEST, N_LARGE_TEST, FLAGGED = 5566, 186, 557
TP = round(float(TEST["gradient_boosting"]["recall_10"]) * N_LARGE_TEST)
FP = FLAGGED - TP
FN = N_LARGE_TEST - TP
TN = N_TEST - TP - FP - FN
assert (TP, FP, FN, TN) == (162, 395, 24, 4985), (TP, FP, FN, TN)
assert round(float(TEST["gradient_boosting"]["precision_10"]) * FLAGGED) == TP
# the test set holds about four years of fires, so annual estimates are the test counts divided by four
assert (round(FLAGGED / 4), round(FP / 4), round(FN / 4), int(TP / 4)) == (139, 99, 6, 40)


# ------------------------------------------------------------------ slide objects


class Slide:
    def __init__(self, layout, section, title, transition="fade"):
        self.layout, self.section, self.title, self.transition = layout, section, title, transition
        self.shapes, self.images, self.notes, self._id, self.fills = [], [], "", 1, []
        self.kind, self.filled, self.clicks = {}, set(), []

    def next_id(self):
        self._id += 1
        return self._id

    def fill(self, ph, lines):
        """Fill one of the layout's own placeholders (ph is its attribute string) with plain lines."""
        self.fills.append((ph, lines))

    def animate(self, *clicks, effect="fade"):
        """Each click is a list of shape ids that appear together on one click of the presenter."""
        self.clicks = [(list(c), effect) for c in clicks]

    def box(
        self,
        x,
        y,
        w,
        h,
        paras,
        fill=None,
        line=None,
        anchor="t",
        geom="rect",
        inset=0.08,
        name=None,
        dash=False,
        lw=19050,
    ):
        i = self.next_id()
        fill_xml = solid(fill) if fill else "<a:noFill/>"
        dash_xml = '<a:prstDash val="dash"/>' if dash else ""
        line_xml = f'<a:ln w="{lw}">{solid(line)}{dash_xml}</a:ln>' if line else "<a:ln><a:noFill/></a:ln>"
        ins = emu(inset)
        body = "".join(paras) or '<a:p><a:endParaRPr lang="en-CA"/></a:p>'
        tx = ' txBox="1"' if not (fill or line) else ""
        label = name or f"Shape {i}"
        self.kind[i] = "sp"
        if fill or line:
            self.filled.add(i)
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{escape(label)}"/><p:cNvSpPr{tx}/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>{xfrm(x, y, w, h)}<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>{fill_xml}{line_xml}</p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{ins}" tIns="{ins}" rIns="{ins}" bIns="{ins}" anchor="{anchor}">'
            f"<a:noAutofit/></a:bodyPr><a:lstStyle/>{body}</p:txBody></p:sp>"
        )
        return i

    def line(self, x1, y1, x2, y2, color=RED, width=38100, dash=False):
        i = self.next_id()
        flip = ""
        if y2 < y1:
            flip = ' flipV="1"'
        x, y, w, h = min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)
        dash_xml = '<a:prstDash val="dash"/>' if dash else ""
        self.kind[i] = "cxn"
        self.shapes.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{i}" name="Line {i}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr>{xfrm(x, y, w, h, flip=flip)}<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{width}">{solid(color)}{dash_xml}</a:ln></p:spPr></p:cxnSp>'
        )
        return i

    def bullets(self, x, y, w, h, items, size=24, after=10):
        return self.box(x, y, w, h, [para(t, size=size, bullet=True, after=after) for t in items])

    def stat(self, x, y, w, number, label, color=RED, size=60, h=2.1, label_size=22, fill=TINT, name=None):
        return self.box(
            x,
            y,
            w,
            h,
            [para(number, size=size, bold=True, color=color, align="ctr"), para(label, size=label_size, align="ctr")],
            fill=fill,
            anchor="ctr",
            name=name,
        )

    def source(self, text):
        self.box(0.95, 6.93, 10.5, 0.4, [para("Source: " + text, size=14, color=GREY)], anchor="ctr", inset=0)

    def picture(self, path, x, y, w=None, h=None, crop=(0.0, 1.0), alt="", name=None):
        data = Path(path).read_bytes()
        px_w, px_h = struct.unpack(">II", data[16:24])
        aspect = (px_w * (crop[1] - crop[0])) / px_h
        if w is None:
            w = h * aspect
        elif h is None:
            h = w / aspect
        elif w / h > aspect:
            x, w = x + (w - h * aspect) / 2, h * aspect
        else:
            y, h = y + (h - w / aspect) / 2, w / aspect
        i = self.next_id()
        rid = f"rId{len(self.images) + 10}"
        self.images.append((rid, Path(path)))
        src = ""
        if crop != (0.0, 1.0):
            src = f'<a:srcRect l="{int(crop[0] * 100000)}" r="{int((1 - crop[1]) * 100000)}"/>'
        self.kind[i] = "pic"
        self.shapes.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="{escape(name or f"Picture {i}")}" descr="{escape(alt, {chr(34): "&quot;"})}"/>'
            '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/>{src}<a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr>{xfrm(x, y, w, h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
        )
        return i

    def table(self, x, y, widths, rows, row_h=0.5, size=20, highlight=None, first_col_left=True, head_size=None):
        i = self.next_id()
        grid = "".join(f'<a:gridCol w="{emu(w)}"/>' for w in widths)
        trs = []
        for r, row in enumerate(rows):
            head = r == 0
            cells = []
            for c, text in enumerate(row):
                color = WHITE if head else BLACK
                fill = RED if head else (TINT if r == highlight else WHITE)
                borders = "".join(
                    f'<a:{side} w="9525">{solid(LINE)}</a:{side}>' for side in ("lnL", "lnR", "lnT", "lnB")
                )
                align = "l" if (c == 0 and first_col_left) else "ctr"
                p = para(
                    text,
                    size=(head_size or size) if head else size,
                    bold=head or r == highlight,
                    color=color,
                    align=align,
                )
                cells.append(
                    f"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{p}</a:txBody>"
                    f'<a:tcPr marL="91440" marR="91440" anchor="ctr">{borders}{solid(fill)}</a:tcPr></a:tc>'
                )
            trs.append(f'<a:tr h="{emu(row_h)}">{"".join(cells)}</a:tr>')
        self.kind[i] = "tbl"
        self.shapes.append(
            f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{i}" name="Table {i}"/><p:cNvGraphicFramePr>'
            '<a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f"{xfrm(x, y, sum(widths), row_h * len(rows), tag='p:xfrm')}"
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{"".join(trs)}</a:tbl>'
            "</a:graphicData></a:graphic></p:graphicFrame>"
        )
        return i

    # -- composite pieces -----------------------------------------------------------------------------------

    def hbars(self, x, y, label_w, bar_w, rows, bar_h=0.44, gap=0.12, vmax=None, size=20):
        """Horizontal bar chart from native shapes. rows: (label, value, color, value_text). Returns ids per row."""
        vmax = vmax or max(r[1] for r in rows)
        groups = []
        for k, (label, value, color, text) in enumerate(rows):
            top = y + k * (bar_h + gap)
            ids = [self.box(x, top, label_w, bar_h, [para(label, size=size, bold=color == RED)], anchor="ctr", inset=0)]
            width = max(bar_w * value / vmax, 0.04)
            ids.append(self.box(x + label_w, top, width, bar_h, [], fill=color, name=f"Bar {label}"))
            ids.append(
                self.box(
                    x + label_w + width + 0.1,
                    top,
                    1.6,
                    bar_h,
                    [para(text, size=size, bold=True)],
                    anchor="ctr",
                    inset=0,
                )
            )
            groups.append(ids)
        return groups

    def sketch(self, x, y, w, h, kind):
        """A small conceptual picture of a decision boundary (not our data)."""
        self.box(x, y, w, h, [], fill=WHITE, line=LINE, name=f"Sketch {kind}")
        small = [
            (0.08, 0.78),
            (0.16, 0.55),
            (0.24, 0.86),
            (0.33, 0.62),
            (0.12, 0.30),
            (0.36, 0.34),
            (0.42, 0.8),
            (0.27, 0.18),
            (0.47, 0.55),
            (0.05, 0.5),
        ]
        large = [(0.76, 0.2), (0.86, 0.36), (0.72, 0.42), (0.9, 0.14), (0.66, 0.27), (0.82, 0.56)]
        if kind == "tree":
            small.append((0.8, 0.82))
        ids = []
        r = 0.09
        for px, py in small:
            ids.append(
                self.box(x + px * w - r / 2, y + py * h - r / 2, r, r, [], fill=WARM, geom="ellipse", name="dot")
            )
        for px, py in large:
            ids.append(self.box(x + px * w - r / 2, y + py * h - r / 2, r, r, [], fill=RED, geom="ellipse", name="dot"))
        if kind == "linear":
            self.line(x + 0.53 * w, y + h, x + 0.63 * w, y, RED)
        elif kind == "tree":
            self.line(x + 0.58 * w, y, x + 0.58 * w, y + h, RED)
            self.line(x + 0.58 * w, y + 0.68 * h, x + w, y + 0.68 * h, RED)
        elif kind == "rbf":
            self.box(
                x + 0.55 * w, y + 0.02 * h, 0.44 * w, 0.72 * h, [], line=RED, geom="ellipse", lw=38100, name="boundary"
            )
        elif kind == "knn":
            radius = 0.9  # inches: holds the nearest few fires, a mix of grey and red
            self.box(
                x + 0.6 * w - radius,
                y + 0.48 * h - radius,
                2 * radius,
                2 * radius,
                [],
                line=GREY,
                geom="ellipse",
                dash=True,
                name="neighbours",
            )
            self.box(
                x + 0.6 * w - 0.08, y + 0.48 * h - 0.08, 0.16, 0.16, [], fill=BLACK, geom="diamond", name="new fire"
            )


# ------------------------------------------------------------------ speaker notes


def script_notes():
    """slide number -> notes text, read from docs/video/script.md."""
    text = SCRIPT.read_text(encoding="utf-8")
    notes = {}
    parts = re.split(r"^## Slide (\d+):.*$", text, flags=re.M)
    for number, block in zip(parts[1::2], parts[2::2]):
        speaker = re.search(r"^- Speaker: (.*)$", block, flags=re.M)
        seconds = re.search(r"^- Time: (.*)$", block, flags=re.M)
        quoted = [line[1:].strip().strip('"') for line in block.splitlines() if line.startswith(">")]
        head = f"Speaker: {speaker.group(1) if speaker else '?'}. About {seconds.group(1) if seconds else '?'}. [click] means advance the animation."
        notes[int(number)] = head + "\n" + " ".join(q for q in quoted if q)
    return notes


# ------------------------------------------------------------------ slide content


def build_slides():
    slides = []

    def new(layout, section, title, transition="fade"):
        s = Slide(layout, section, title, transition)
        slides.append(s)
        return s

    members = ["Iesrat Jahan", "Md Jubayer Khan", "Navjot Singh Shienh", "Nikita Williams", "Satyam Bhanot"]
    cover_members = [
        "Iesrat Jahan (30304908)",
        "Md Jubayer Khan (30336019)",
        "Navjot Singh Shienh (30332849)",
        "Nikita Williams (30143759)",
        "Satyam Bhanot (30336297)",
    ]
    P1, P2, P3, P4, P5, AP = (
        "1 Problem and goals",
        "2 Data and workflow",
        "3 Models",
        "4 Results",
        "5 Impact, changes and conclusions",
        "Appendix (not recorded)",
    )

    # ---- 1 opening
    s = new(1, P1, "EmberAlert")
    s.fill('type="subTitle" idx="1"', ["Can we predict which new Alberta wildfires will become large?"])
    s.fill('type="body" sz="quarter" idx="10"', cover_members)
    s.fill('type="body" sz="quarter" idx="11"', ["ENSF 611 Project, Group 12  |  December 2026"])

    # ---- 2 why it matters
    s = new(2, P1, "3.3% of fires burn 99.7% of the area")

    def share_bar(y, label, large_share, large_text, small_text):
        a = s.box(0.6, y, 2.3, 0.8, [para(label, size=24, bold=True)], anchor="ctr")
        total, x0 = 9.4, 2.9
        small_w = total * (1 - large_share)
        large_w = total - small_w
        b = s.box(x0, y, max(small_w, 0.05), 0.8, [], fill=LINE, name=f"{label} small")
        c = s.box(x0 + small_w, y, large_w, 0.8, [], fill=RED, name=f"{label} large")
        d = s.box(x0, y + 0.82, 4.7, 0.42, [para(small_text, size=20, color=GREY)])
        e = s.box(x0 + 4.7, y + 0.82, 4.7, 0.42, [para(large_text, size=20, color=RED, bold=True, align="r")])
        return [a, b, c, d, e]

    g1 = share_bar(1.65, "Fires", 0.033, "Large: 932 (3.3%)", "Small: 26,896 (96.7%)")
    g2 = share_bar(3.1, "Area burned", 0.997, "Large: 99.7% of 7.3 million ha", "Small: 0.3%")
    flow = []
    for k, text in enumerate(
        ["Fire is reported", "Crew makes the first assessment", "Duty officer decides on resources"]
    ):
        flow.append(
            s.box(
                0.6 + k * 4.2,
                4.95,
                3.55,
                1.1,
                [para(text, size=22, bold=True, align="ctr")],
                fill=TINT,
                line=RED if k == 2 else None,
                anchor="ctr",
                geom="roundRect",
            )
        )
        if k < 2:
            flow.append(s.box(4.2 + k * 4.2, 5.33, 0.5, 0.34, [], fill=RED, geom="rightArrow"))
    flow.append(
        s.box(
            0.6,
            6.15,
            11,
            0.5,
            [para("Client: Alberta Wildfire duty officers. The decision comes early.", size=22, color=GREY)],
            anchor="ctr",
            inset=0,
        )
    )
    s.animate(g1, g2, flow)
    s.source("scripts/baseline_check.py; project proposal")

    # ---- 3 research questions
    s = new(2, P1, "Two questions guide this project")
    cards = []
    for k, (number, question, note) in enumerate(
        [
            (
                "1",
                "At the first assessment, can we tell which fires will become large?",
                "Large: size class D or E, over 40 ha",
            ),
            (
                "2",
                "If crews can follow up only 1 fire in 10, how many large fires do we find?",
                "Follow-up budget: the 10% of fires with the highest scores",
            ),
        ]
    ):
        x = 0.6 + k * 6.15
        ids = [
            s.box(x, 1.75, 5.85, 4.3, [], fill=TINT, geom="roundRect", name=f"Question {number} card"),
            s.box(
                x + 0.3,
                2.0,
                0.9,
                0.9,
                [para(number, size=40, bold=True, color=WHITE, align="ctr")],
                fill=RED,
                geom="ellipse",
                anchor="ctr",
                inset=0,
            ),
            s.box(x + 0.3, 3.1, 5.25, 1.9, [para(question, size=28, bold=True)]),
            s.box(x + 0.3, 5.1, 5.25, 0.8, [para(note, size=20, color=GREY)]),
        ]
        cards.append(ids)
    s.animate(*cards)
    s.source("docs/proposal/proposal_v5.pdf")

    # ---- 4 success criteria
    s = new(2, P1, "Three targets decide whether the model succeeds")
    rows = []
    texts = [
        "Higher average precision than size alone",
        "Clearly more large fires than size alone in the top 10%",
        "About 80% of large fires in the top 10%",
    ]
    for k, text in enumerate(texts):
        y = 1.65 + k * 1.2
        rows.append(
            [
                s.box(0.6, y, 11.0, 1.0, [], fill=TINT, geom="roundRect", name=f"Target {k + 1} card"),
                s.box(
                    0.8,
                    y + 0.15,
                    0.7,
                    0.7,
                    [para(str(k + 1), size=28, bold=True, color=WHITE, align="ctr")],
                    fill=RED,
                    geom="ellipse",
                    anchor="ctr",
                    inset=0,
                ),
                s.box(1.7, y, 9.7, 1.0, [para(text, size=26, bold=True)], anchor="ctr"),
            ]
        )
    rows.append(
        [
            s.box(
                0.6,
                5.3,
                11.0,
                0.85,
                [para("Our extra target: at least 65% of large fires in the top 5%", size=22, bold=True)],
                line=RED,
                geom="roundRect",
                anchor="ctr",
                inset=0.25,
                dash=True,
            ),
            s.box(
                8.2,
                5.3,
                3.4,
                0.85,
                [para("added by us", size=20, color=GREY, align="r", italic=True)],
                anchor="ctr",
                inset=0.25,
            ),
        ]
    )
    s.box(
        0.6,
        6.25,
        10.8,
        0.5,
        [para("Top 10% = the 10% of fires with the highest scores.", size=20, color=GREY)],
        inset=0,
    )
    s.animate(*rows)
    s.source("docs/proposal/proposal_v5.pdf; docs/DEVIATIONS.md")

    # ---- 5 dataset
    s = new(2, P2, "Large fires are rare: 932 of 27,828 Alberta fires")
    classes = [
        ("A  up to 0.1 ha", 18280, WARM, "18,280"),
        ("B  up to 4 ha", 7272, WARM, "7,272"),
        ("C  up to 40 ha", 1344, WARM, "1,344"),
        ("D  up to 200 ha", 407, RED, "407"),
        ("E  over 200 ha", 525, RED, "525"),
    ]
    groups = s.hbars(0.6, 1.7, 2.6, 4.6, classes, bar_h=0.62, gap=0.18, vmax=18280, size=22)
    s.box(0.6, 5.7, 7.8, 0.45, [para("Final size class of each fire. Large = D or E.", size=20, color=GREY)], inset=0)
    c1 = s.stat(8.9, 1.7, 3.8, "27,828", "fires, 2006 to 2025", size=48, h=1.55, name="!!stat top")
    c2 = s.stat(8.9, 3.45, 3.8, "932", "large fires", size=48, h=1.55, name="!!stat large")
    s.box(
        0.6,
        6.25,
        10.8,
        0.6,
        [
            para(
                "Government of Alberta wildfire data for the Forest Protection Area, Open Government Licence.",
                size=18,
                color=GREY,
            )
        ],
        inset=0,
    )
    s.animate([c1], [g for grp in groups for g in grp], [c2], effect="wipe")
    s.source("data/README.md; wildfire_project.ipynb, step 1")

    # ---- 6 challenges
    s = new(2, P2, "Two challenges: rare large fires and missing values", transition="morph")
    a = s.stat(0.6, 1.75, 3.9, "3.3%", "of fires are large", size=60, h=2.4, name="!!stat large")
    b = s.stat(4.7, 1.75, 3.9, "27.9%", "have no fuel type", size=60, h=2.4, color=WARM)
    c = s.stat(8.8, 1.75, 3.9, "10.2%", "have every weather field missing", size=60, h=2.4, color=WARM)
    d = s.box(
        0.6,
        4.4,
        3.9,
        1.7,
        [para("Always saying “small” is 96.7% accurate and finds no large fire.", size=22, bold=True)],
        anchor="t",
    )
    e = s.box(
        4.7,
        4.4,
        8.0,
        1.7,
        [
            para(
                "None of the 2,835 fires with all weather missing became large, so the gap itself may carry signal.",
                size=22,
            ),
            para("We fill or mark missing values inside each model's pipeline.", size=22),
        ],
    )
    s.animate([d], [b], [c], [e])
    s.source("wildfire_project.ipynb, steps 2.1 to 2.6; scripts/baseline_check.py")

    # ---- 7 leakage
    s = new(2, P2, "Only what is known at the first assessment is allowed")
    a = s.stat(0.6, 1.7, 5.0, "65.3%", "of 559 named fires were large", size=60, h=2.1)
    b = s.stat(0.6, 3.95, 5.0, "2.1%", "of 27,269 unnamed fires were large", size=60, h=2.1, color=WARM)
    c = s.box(
        0.6, 6.15, 5.0, 0.6, [para("A fire is named only after it proves significant.", size=18, color=GREY)], inset=0
    )
    t1 = s.box(
        6.1,
        1.7,
        6.6,
        1.35,
        [
            para("24 columns dropped", size=30, bold=True, color=RED),
            para("known only later, such as final size", size=22),
        ],
        fill=TINT,
        anchor="ctr",
        inset=0.25,
    )
    t2 = s.box(
        6.1,
        3.2,
        6.6,
        1.35,
        [
            para("9 more left unused", size=30, bold=True, color=RED),
            para("for example year and discovery fields", size=22),
        ],
        fill=TINT,
        anchor="ctr",
        inset=0.25,
    )
    t3 = s.box(
        6.1,
        4.7,
        6.6,
        1.35,
        [para("18 features kept", size=30, bold=True, color=RED), para("9 categorical and 9 numeric", size=22)],
        fill=TINT,
        anchor="ctr",
        inset=0.25,
    )
    s.animate([a, b, c], [t1], [t2], [t3])
    s.source("wildfire_project.ipynb, step 2.2; src/features.py")

    # ---- 8 workflow
    s = new(2, P2, "Every model follows the same workflow")
    flow = [
        "1. Build 18 features",
        "2. Set aside a 20% test set",
        "3. Fill, encode and scale inside the pipeline",
        "4. Tune using 5-fold cross-validation",
        "5. Set the 10% alert cutoff from training scores",
        "6. Score the test set once",
    ]
    spots = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)]
    ids = []
    for k, (text, (col, row)) in enumerate(zip(flow, spots)):
        x, y = 0.6 + col * 4.2, 1.7 + row * 2.45
        last = k == 5
        step = [
            s.box(
                x,
                y,
                3.55,
                1.65,
                [para(text, size=22, bold=True, color=WHITE if last else BLACK, align="ctr")],
                fill=RED if last else TINT,
                anchor="ctr",
                geom="roundRect",
                name=f"Step {k + 1}",
            )
        ]
        if k in (0, 1):
            step.append(s.box(x + 3.62, y + 0.65, 0.5, 0.34, [], fill=RED, geom="rightArrow"))
        if k == 2:
            step.append(s.box(x + 1.52, y + 1.72, 0.5, 0.58, [], fill=RED, geom="downArrow"))
        if k in (3, 4):
            step.append(s.box(x - 0.57, y + 0.65, 0.5, 0.34, [], fill=RED, geom="leftArrow"))
        ids.append(step)
    key = s.box(
        0.6,
        6.15,
        11.0,
        0.55,
        [para("Steps 4 and 5 use training data only. The test set is touched once, at step 6.", size=20, color=GREY)],
        inset=0,
    )
    s.animate(*ids, [key])
    s.source("src/features.py; src/splits.py; src/tuning.py; src/runner.py")

    # ---- 9 baseline
    s = new(2, P3, "Fire size alone already beats a dummy")
    t = s.table(
        0.6,
        1.8,
        [3.9, 2.0, 2.2],
        [
            ["Average precision", "Dummy", "Size only"],
            ["Training (out-of-fold)", f3(CV["dummy"]["oof_ap"]), f3(CV["size_only_logreg"]["oof_ap"])],
            ["Test", f3(TEST["dummy"]["test_ap"]), f3(TEST["size_only_logreg"]["test_ap"])],
        ],
        row_h=0.8,
        size=22,
        highlight=None,
    )
    n = s.box(
        0.6,
        4.4,
        8.1,
        1.3,
        [
            para(
                "Out-of-fold: each training fire is scored by a model that never saw it. The test set is separate.",
                size=20,
                color=GREY,
            )
        ],
        inset=0,
    )
    big = s.stat(
        9.2,
        1.8,
        3.5,
        "0.32",
        "average precision lost when fire size is shuffled; the next feature loses 0.11",
        size=54,
        h=3.6,
        label_size=20,
    )
    s.animate([t, n], [big])
    s.source("results/cv_summary.csv; results/test_metrics.csv; notebook step 5")

    # ---- 10 linear and trees
    s = new(2, P3, "Linear models are readable; trees are flexible")
    ids = []
    for k, (head, models, kind, lines) in enumerate(
        [
            ("Linear", "Logistic Regression, Linear SVC", "linear", ["One straight boundary", "Readable coefficients"]),
            (
                "Tree ensembles",
                "Random Forest, Gradient Boosting",
                "tree",
                ["Split on one feature, then another", "Can capture interactions"],
            ),
        ]
    ):
        x = 0.6 + k * 6.15
        group = [
            s.box(x, 1.65, 5.85, 0.6, [para(head, size=30, bold=True, color=RED)], inset=0),
            s.box(x, 2.25, 5.85, 0.5, [para(models, size=22, bold=True)], inset=0),
        ]
        s.sketch(x, 2.85, 5.85, 2.1, kind)
        group.append(s.bullets(x, 5.05, 5.85, 1.2, lines, size=24, after=4))
        ids.append(group)
    s.box(
        0.6,
        6.3,
        10.0,
        0.45,
        [
            para(
                "Conceptual sketches, not our data. Red = large fire, grey = small fire.",
                size=16,
                color=GREY,
                italic=True,
            )
        ],
        inset=0,
    )
    s.animate(*ids)
    s.source("src/models/linear.py; src/models/trees.py")

    # ---- 11 kernel and neighbours
    s = new(2, P3, "Kernel and neighbour models compare similar fires")
    ids = []
    for k, (head, models, kind, lines) in enumerate(
        [
            ("Kernel", "SVC with an RBF kernel", "rbf", ["Curved boundary", "C: how strict; gamma: how local"]),
            (
                "Neighbours",
                "k-nearest neighbours",
                "knn",
                ["Scores a fire by its 51 closest past fires", "Numbers scaled; no class weight"],
            ),
        ]
    ):
        x = 0.6 + k * 6.15
        group = [
            s.box(x, 1.65, 5.85, 0.6, [para(head, size=30, bold=True, color=RED)], inset=0),
            s.box(x, 2.25, 5.85, 0.5, [para(models, size=22, bold=True)], inset=0),
        ]
        s.sketch(x, 2.85, 5.85, 2.1, kind)
        group.append(s.bullets(x, 5.05, 5.85, 1.2, lines, size=24, after=4))
        ids.append(group)
    s.box(
        0.6,
        6.3,
        10.0,
        0.45,
        [
            para(
                "Conceptual sketches, not our data. Red = large fire, grey = small fire.",
                size=16,
                color=GREY,
                italic=True,
            )
        ],
        inset=0,
    )
    s.animate(*ids)
    s.source("src/models/kernel_distance.py")

    # ---- 12 tuning
    s = new(2, P3, "All six models were tuned the same way")
    t = s.table(
        0.6,
        1.75,
        [3.3, 4.7],
        [
            ["Model", "Chosen setting"],
            ["Logistic Regression", "C = 0.1"],
            ["Linear SVC", "C = 0.01"],
            ["Random Forest", "no depth limit, leaf size 1"],
            ["Gradient Boosting", "200 trees, depth 2, rate 0.1"],
            ["SVC (RBF)", "C = 0.5, gamma = 0.003"],
            ["k-NN", "51 neighbours, distance weights"],
        ],
        row_h=0.6,
        size=20,
    )
    c = s.box(
        9.0,
        1.75,
        3.7,
        4.2,
        [
            para(
                "5-fold cross-validation on the training data, scored by average precision",
                size=22,
                bold=True,
                after=14,
            ),
            para("The SVC was searched on 25% of the rows.", size=20, after=10),
            para("All but k-NN use class weights for the rare large fires.", size=20),
        ],
        fill=TINT,
        geom="roundRect",
        inset=0.25,
        anchor="ctr",
    )
    s.animate([t], [c])
    s.source("results/best_params.json; docs/DEVIATIONS.md")

    # ---- 13 performance
    s = new(2, P4, "Four models score within 0.011 AP of each other")
    rows = []
    for name in FULL:
        top = name in FULL[:4]
        rows.append((NAMES[name], float(TEST[name]["test_ap"]), RED if top else PALE, f3(TEST[name]["test_ap"])))
    rows.append(
        (
            NAMES["size_only_logreg"],
            float(TEST["size_only_logreg"]["test_ap"]),
            WARM,
            f3(TEST["size_only_logreg"]["test_ap"]),
        )
    )
    rows.append((NAMES["dummy"], float(TEST["dummy"]["test_ap"]), WARM, f3(TEST["dummy"]["test_ap"])))
    groups = s.hbars(0.6, 1.65, 3.2, 6.0, rows, bar_h=0.42, gap=0.1, vmax=0.7, size=20)
    brace = s.box(11.1, 1.65, 0.3, 1.98, [], line=RED, geom="rightBracket", lw=28575)
    note = s.box(11.5, 1.97, 1.8, 1.35, [para("top four", size=20, bold=True, color=RED)], inset=0, anchor="ctr")
    s.box(
        0.6,
        5.95,
        10.0,
        0.4,
        [para("Average precision on the test set: 5,566 fires, 186 large. Higher is better.", size=20, color=GREY)],
        inset=0,
    )
    s.animate(groups[6] + groups[7], [g for grp in groups[:6] for g in grp], [brace, note], effect="wipe")
    s.source("results/test_metrics.csv")

    # ---- 14 clear winner?
    s = new(2, P4, "No clear winner: the order keeps changing")
    best_oof = max(FULL, key=lambda n: float(CV[n]["oof_ap"]))
    best_later = max(FULL, key=lambda n: float(LATER[n]["test_ap"]))
    assert best_oof == "linear_svc" and best_later == "linear_svc"
    gb_oof_rank = sorted(FULL, key=lambda n: -float(CV[n]["oof_ap"])).index("gradient_boosting") + 1
    gb_later_rank = sorted(FULL, key=lambda n: -float(LATER[n]["test_ap"])).index("gradient_boosting") + 1
    assert (gb_oof_rank, gb_later_rank) == (5, 5)
    t = s.table(
        0.6,
        1.75,
        [4.4, 3.9, 3.8],
        [
            ["How the models are scored", "Best model", "Gradient Boosting"],
            [
                "Test, random split (our choice)",
                f"Gradient Boosting {f3(TEST['gradient_boosting']['test_ap'])}",
                "1st of 6",
            ],
            [
                "Training, out-of-fold",
                f"Linear SVC {f3(CV['linear_svc']['oof_ap'])}",
                f"5th of 6 ({f3(CV['gradient_boosting']['oof_ap'])})",
            ],
            [
                "Test, 2022 to 2025 fires",
                f"Linear SVC {f3(LATER['linear_svc']['test_ap'])}",
                f"5th of 6 ({f3(LATER['gradient_boosting']['test_ap'])})",
            ],
        ],
        row_h=0.85,
        size=22,
    )
    c = s.box(
        0.6,
        5.3,
        10.9,
        1.25,
        [
            para(
                "We picked Gradient Boosting using the test set, so its 0.610 is slightly optimistic. The evidence says “similar”, not “winner”.",
                size=24,
                bold=True,
            )
        ],
        fill=TINT,
        geom="roundRect",
        anchor="ctr",
        inset=0.3,
    )
    s.animate([t], [c])
    s.source("results/test_metrics.csv; results/cv_summary.csv; results/chronological/")

    # ---- 15 budget
    s = new(2, P4, "A 10% budget finds 83% to 87% of large fires")
    p = s.picture(
        "figures/recall_vs_budget.png",
        0.5,
        1.6,
        h=5.2,
        alt="Share of large fires found as more fires are flagged, for all eight models",
    )
    lo, hi = pct(TEST["gradient_boosting"]["recall_10_lo"]), pct(TEST["gradient_boosting"]["recall_10_hi"])
    a = s.stat(
        8.6,
        1.75,
        4.1,
        pct(TEST["gradient_boosting"]["recall_10"]),
        f"Gradient Boosting finds this share of large fires. 95% interval {lo} to {hi}",
        size=54,
        h=2.5,
        label_size=20,
    )
    b = s.stat(
        8.6,
        4.45,
        4.1,
        pct(TEST["size_only_logreg"]["recall_10"]),
        "size alone finds this share",
        size=54,
        h=1.75,
        color=WARM,
        label_size=20,
    )
    s.animate([p], [a], [b])
    s.source("results/test_metrics.csv; figures/recall_vs_budget.png")

    # ---- 16 criteria
    s = new(2, P4, "Gradient Boosting meets all three proposal targets")
    gb, so = TEST["gradient_boosting"], TEST["size_only_logreg"]
    items = [
        ("Higher average precision than size alone", f"{f3(gb['test_ap'])} vs {f3(so['test_ap'])}", "Met"),
        (
            "Clearly more large fires than size alone in the top 10%",
            f"{pct(gb['recall_10'])} vs {pct(so['recall_10'])}, intervals do not overlap",
            "Met",
        ),
        ("About 80% of large fires in the top 10%", f"{pct(gb['recall_10'])}, interval {lo} to {hi}", "Met"),
        ("Our extra target: 65% in the top 5%", f"{pct(gb['recall_5'])}", "Met"),
    ]
    assert float(gb["recall_10_lo"]) > float(so["recall_10_hi"])
    rows = []
    for k, (target, result, verdict) in enumerate(items):
        y = 1.65 + k * 1.15
        extra = k == 3
        rows.append(
            [
                s.box(
                    0.6,
                    y,
                    11.0,
                    1.0,
                    [],
                    fill=WHITE if extra else TINT,
                    line=RED if extra else None,
                    geom="roundRect",
                    dash=extra,
                    name=f"Criterion {k + 1}",
                ),
                s.box(0.8, y, 4.8, 1.0, [para(target, size=22, bold=True)], anchor="ctr", inset=0.05),
                s.box(5.7, y, 4.4, 1.0, [para(result, size=22)], anchor="ctr", inset=0.05),
                s.box(
                    10.2,
                    y + 0.2,
                    1.2,
                    0.6,
                    [para(verdict, size=22, bold=True, color=WHITE, align="ctr")],
                    fill=RED,
                    geom="roundRect",
                    anchor="ctr",
                    inset=0,
                ),
            ]
        )
    s.box(
        0.6,
        6.3,
        10.8,
        0.5,
        [para("These targets show a gain over size alone, not that this model beats the others.", size=20, color=GREY)],
        inset=0,
    )
    s.animate(*rows)
    s.source("results/test_metrics.csv; docs/proposal/proposal_v5.pdf")

    # ---- 17 operational impact
    s = new(2, P5, "What a 10% budget could mean in an average year")
    mx, my, cw, ch = 0.6, 2.15, 2.45, 1.7
    s.box(
        mx + 0.55,
        1.62,
        2 * cw,
        0.45,
        [para("Top 10% of the 5,566 test fires", size=20, bold=True, align="ctr")],
        inset=0,
    )
    cells = [
        (TN, "not flagged, small", WARM, 0, 0),
        (FP, "false alarms", WARM, 1, 0),
        (FN, "large fires missed", RED, 0, 1),
        (TP, "large fires found", RED, 1, 1),
    ]
    mat = []
    for number, label, color, col, row in cells:
        mat.append(
            s.box(
                mx + 0.55 + col * cw,
                my + row * ch,
                cw - 0.06,
                ch - 0.06,
                [
                    para(f"{number:,}", size=40, bold=True, color=WHITE, align="ctr"),
                    para(label, size=18, color=WHITE, align="ctr"),
                ],
                fill=color,
                anchor="ctr",
                inset=0.04,
                name=f"Cell {label}",
            )
        )
    s.box(mx - 0.1, my, 0.6, ch, [para("Small", size=18, color=GREY, align="ctr")], anchor="ctr", inset=0)
    s.box(mx - 0.1, my + ch, 0.6, ch, [para("Large", size=18, color=GREY, align="ctr")], anchor="ctr", inset=0)
    s.box(mx + 0.55, my + 2 * ch + 0.02, cw, 0.35, [para("Not flagged", size=18, color=GREY, align="ctr")], inset=0)
    s.box(mx + 0.55 + cw, my + 2 * ch + 0.02, cw, 0.35, [para("Flagged", size=18, color=GREY, align="ctr")], inset=0)
    s.box(
        mx + 0.55,
        my + 2 * ch + 0.4,
        2 * cw,
        0.4,
        [para("Rows: what the fire really was", size=16, color=GREY, align="ctr", italic=True)],
        inset=0,
    )
    rx = 6.5
    a = s.stat(
        rx, 1.65, 6.2, "≈ 139 alerts a year", "about 1,391 fires a year, top 10% flagged", size=40, h=1.5, label_size=20
    )
    b = s.stat(rx, 3.3, 2.0, "≈ 40", "found", size=40, h=1.55, label_size=20)
    c = s.stat(rx + 2.1, 3.3, 2.0, "≈ 99", "false alarms", size=40, h=1.55, color=WARM, label_size=20)
    d = s.stat(rx + 4.2, 3.3, 2.0, "≈ 6", "missed", size=40, h=1.55, color=WARM, label_size=20)
    e = s.box(
        rx,
        5.05,
        6.2,
        1.2,
        [
            para(
                "2.44 false alarms for each large fire found. Estimates from past test results, not deployment.",
                size=20,
                color=GREY,
            )
        ],
        inset=0,
    )
    s.animate(mat, [a], [b], [c], [d, e])
    s.source("results/test_metrics.csv; wildfire_project.ipynb, step 6")

    # ---- 18 changes 1
    s = new(2, P5, "Four changes to our methods, each with a reason")
    changes = [
        (
            "Removed the cause feature",
            "An audit showed it changed average precision by under 0.01, and it might leak the outcome",
        ),
        ("Added a Linear SVC", "To test whether the choice of linear model matters. It did not: within 0.003 AP"),
        ("Added a 2022 to 2025 test", "Big fire seasons cluster in time, so a random split can mix seasons"),
        ("Tuned the SVC on 25% of rows", "Full tuning was too slow. 25%, 50% and 100% chose the same settings"),
    ]
    rows = []
    for k, (what, why) in enumerate(changes):
        y = 1.65 + k * 1.28
        rows.append(
            [
                s.box(0.6, y, 11.0, 1.12, [], fill=TINT, geom="roundRect", name=f"Change {k + 1}"),
                s.box(0.8, y, 4.2, 1.12, [para(what, size=24, bold=True, color=RED)], anchor="ctr", inset=0.05),
                s.box(5.1, y, 6.4, 1.12, [para(why, size=21)], anchor="ctr", inset=0.05),
            ]
        )
    s.animate(*rows)
    s.source("docs/DEVIATIONS.md")

    # ---- 19 changes 2
    s = new(2, P5, "One extra target and three things we did not deliver")
    items = [
        ("Added a 5% target", "A stricter check than the proposal's 80% at 10%. The best model passes both"),
        ("No F1 score", "Not computed. We report average precision, recall and precision at the budgets"),
        ("One confusion matrix", "Drawn for the best model only. The others are compared by recall and precision"),
        (
            "No false-alarm limit",
            "We have no cost figures, so we report 2.44 false alarms per large fire and leave the limit to the client",
        ),
    ]
    rows = []
    for k, (what, why) in enumerate(items):
        y = 1.65 + k * 1.28
        rows.append(
            [
                s.box(0.6, y, 11.0, 1.12, [], fill=TINT, geom="roundRect", name=f"Gap {k + 1}"),
                s.box(0.8, y, 4.2, 1.12, [para(what, size=24, bold=True, color=RED)], anchor="ctr", inset=0.05),
                s.box(5.1, y, 6.4, 1.12, [para(why, size=21)], anchor="ctr", inset=0.05),
            ]
        )
    s.animate(*rows)
    s.source("docs/DEVIATIONS.md; wildfire_project.ipynb, step 6")

    # ---- 20 statement
    s = new(5, P5, "Are our results good enough?")
    s.fill('type="body" sz="quarter" idx="10"', ["Are our results good enough?"])

    # ---- 21 verdict
    s = new(2, P5, "Useful as a decision aid, not yet a dispatch rule")
    cols = []
    for k, (head, verdict, lines) in enumerate(
        [
            (
                "Statistical",
                "Yes",
                ["AP 0.610 vs 0.444 for size alone", "All three targets met", "But the top four are very close"],
            ),
            (
                "Operational",
                "Partly",
                [
                    "Finds about 87% of large fires at a 10% budget",
                    "About 99 false alarms a year",
                    "About 6 large fires still missed",
                ],
            ),
            (
                "Practical",
                "Not yet shown",
                ["No cost figures", "One province, 186 large test fires", "Ranking changes over time"],
            ),
        ]
    ):
        x = 0.6 + k * 4.1
        cols.append(
            [
                s.box(x, 1.7, 3.9, 4.5, [], fill=TINT, geom="roundRect", name=f"{head} card"),
                s.box(x + 0.2, 1.85, 3.5, 0.55, [para(head, size=24, bold=True)], inset=0),
                s.box(x + 0.2, 2.4, 3.5, 0.75, [para(verdict, size=34, bold=True, color=RED)], inset=0),
                s.bullets(x + 0.2, 3.3, 3.5, 2.8, lines, size=21, after=8),
            ]
        )
    s.animate(*cols)
    s.source("results/; docs/DEVIATIONS.md; wildfire_project.ipynb, step 6")

    # ---- 22 conclusion
    s = new(2, P5, "What we found and what comes next")
    a = s.box(
        0.6,
        1.7,
        11.0,
        1.35,
        [para("1. The features beat fire size alone: average precision 0.610 against 0.444.", size=24, bold=True)],
        fill=TINT,
        geom="roundRect",
        anchor="ctr",
        inset=0.3,
    )
    b = s.box(
        0.6,
        3.2,
        11.0,
        1.35,
        [
            para(
                "2. A 10% budget finds about 87% of large fires, with about 2.4 false alarms for each one found.",
                size=24,
                bold=True,
            )
        ],
        fill=TINT,
        geom="roundRect",
        anchor="ctr",
        inset=0.3,
    )
    c = s.box(
        0.6,
        4.7,
        11.0,
        1.35,
        [para("Next: check new fire seasons and add cost figures before any real use.", size=24, bold=True, color=RED)],
        line=RED,
        geom="roundRect",
        anchor="ctr",
        inset=0.3,
    )
    s.animate([a], [b], [c])
    s.source("results/test_metrics.csv; docs/DEVIATIONS.md")

    # ---- 23 thank you
    s = new(6, P5, "Thank you")
    s.fill('type="subTitle" idx="1"', ["github.com/satyambhanot/EmberAlert"])
    s.fill('type="body" sz="quarter" idx="10"', members)

    # ================= appendix =================
    s = new(2, AP, "Appendix A: all eight models on the test set")
    rows = [["Model", "Test AP", "ROC AUC", "Recall at 10% (95% interval)", "Recall at 5% (95% interval)"]]
    for name in FULL + ["size_only_logreg", "dummy"]:
        m = TEST[name]
        rows.append(
            [
                NAMES[name],
                f3(m["test_ap"]),
                f3(m["test_roc_auc"]),
                f"{pct(m['recall_10'])} [{pct(m['recall_10_lo'])}, {pct(m['recall_10_hi'])}]",
                f"{pct(m['recall_5'])} [{pct(m['recall_5_lo'])}, {pct(m['recall_5_hi'])}]",
            ]
        )
    s.table(0.6, 1.6, [2.9, 1.3, 1.4, 3.3, 3.2], rows, row_h=0.52, size=16, head_size=16)
    s.box(
        0.6,
        6.35,
        11,
        0.45,
        [
            para(
                "Bootstrap intervals (1,000 resamples) show test-sample uncertainty, not uncertainty about future seasons.",
                size=16,
                color=GREY,
            )
        ],
        inset=0,
    )
    s.source("results/test_metrics.csv")

    s = new(2, AP, "Appendix B: precision-recall curves")
    s.picture("figures/precision_recall.png", 0.6, 1.55, h=5.3, alt="Precision-recall curves of the eight models")
    s.bullets(
        8.4,
        2.0,
        4.3,
        4.0,
        [
            "Average precision is the area under each curve",
            "All six full models sit above the size-only baseline",
            "The dashed horizontal line is the 3.3% base rate",
        ],
        size=22,
    )
    s.source("figures/precision_recall.png")

    s = new(2, AP, "Appendix C: which features matter")
    s.picture(
        "figures/permutation_importance.png",
        0.5,
        1.6,
        w=6.2,
        alt="Drop in average precision when each feature is shuffled",
    )
    s.picture("figures/logreg_coefficients.png", 6.8, 1.6, w=6.0, alt="Largest logistic regression coefficients")
    s.box(
        0.6,
        5.0,
        12,
        1.2,
        [
            para(
                "Left: permutation importance of Gradient Boosting on the test set. Right: largest Logistic Regression coefficients. These are links in the data, not causes.",
                size=18,
                color=GREY,
            )
        ],
        inset=0,
    )
    s.source("figures/permutation_importance.png; figures/logreg_coefficients.png")

    s = new(2, AP, "Appendix D: Random Forest depth and overfitting")
    s.picture(
        "figures/random_forest_depth_curve.png",
        0.5,
        1.55,
        h=5.2,
        alt="Random Forest training and validation AP by depth",
    )
    s.bullets(
        8.4,
        2.0,
        4.3,
        4.0,
        [
            "Depth 2 underfits: validation AP 0.392",
            "Training AP reaches 1.000 with no limit; validation AP is highest there (0.578)",
            "So we did not limit the depth",
        ],
        size=22,
    )
    s.source("results/depth_curve.csv")

    s = new(2, AP, "Appendix E: fires from 2022 to 2025")
    rows = [["Model", "Test AP", "Recall at 10%"]]
    for name in sorted(FULL, key=lambda n: -float(LATER[n]["test_ap"])) + ["size_only_logreg", "dummy"]:
        rows.append([NAMES[name], f3(LATER[name]["test_ap"]), pct(LATER[name]["recall_10"])])
    s.table(0.6, 1.6, [4.5, 2.2, 2.6], rows, row_h=0.52, size=18, head_size=18)
    s.bullets(
        10.2, 1.8, 2.6, 3.5, ["Trained on 2006 to 2021, tested on 2022 to 2025", "Later fires are 6.2% large"], size=18
    )
    s.source("results/chronological/test_metrics.csv; docs/DEVIATIONS.md")

    s = new(2, AP, "Appendix F: references")
    s.bullets(
        0.6,
        1.7,
        12.0,
        4.8,
        [
            "Government of Alberta, Forestry and Parks. Historical wildfire data: 2006 to 2025 and Historical Wildfire Data Dictionary. Open Government Licence, Alberta.",
            "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
            "Müller, A. C. and Guido, S. (2016). Introduction to Machine Learning with Python. O'Reilly Media.",
            "All figures and numbers come from this project's saved results; sources are listed at the foot of each slide.",
        ],
        size=20,
        after=14,
    )
    s.source("docs/report/main.tex")

    notes = script_notes()
    for number, slide in enumerate(slides, start=1):
        if slide.section == AP:
            slide.notes = "Appendix slide: not part of the recorded video. Use it to answer questions."
        else:
            assert number in notes, f"slide {number} has no script block in {SCRIPT}"
            slide.notes = notes[number]
    return slides


# ------------------------------------------------------------------ package parts

LAYOUT_OF = {1: 1, 2: 2, 5: 5, 6: 6}  # slide kind -> layout number in the template


def tree(shapes):
    return (
        f'<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        f"<p:grpSpPr/>{shapes}</p:spTree></p:cSld>"
    )


def placeholder(i, name, ph, body=""):
    paragraphs = body or '<a:p><a:endParaRPr lang="en-CA"/></a:p>'
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{name}"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
        f"<p:nvPr><p:ph {ph}/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{paragraphs}</p:txBody></p:sp>"
    )


def plain(lines, white=False):
    rpr = (
        '<a:rPr lang="en-CA" dirty="0"><a:solidFill><a:schemeClr val="bg1"/></a:solidFill></a:rPr>'
        if white
        else '<a:rPr lang="en-CA" dirty="0"/>'
    )
    return "".join(f"<a:p><a:r>{rpr}<a:t>{escape(t)}</a:t></a:r></a:p>" for t in lines)


def number_field():
    return (
        '<a:p><a:fld id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="slidenum"><a:rPr lang="en-CA"/>'
        "<a:t>‹#›</a:t></a:fld></a:p>"
    )


def rels(items):
    body = "".join(f'<Relationship Id="{i}" Type="{REL}/{t}" Target="{target}"/>' for i, t, target in items)
    return f'{HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>'


MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
P159 = "http://schemas.microsoft.com/office/powerpoint/2015/09/main"


def transition_xml(kind):
    """Fade (0.5 s) or Morph (0.7 s); Morph falls back to Fade in versions of PowerPoint that lack it."""
    if kind == "morph":
        return (
            f'<mc:AlternateContent xmlns:mc="{MC}"><mc:Choice xmlns:p159="{P159}" xmlns:p14="{P14}" Requires="p159">'
            '<p:transition spd="slow" p14:dur="700"><p159:morph option="byObject"/></p:transition></mc:Choice>'
            '<mc:Fallback><p:transition spd="med"><p:fade/></p:transition></mc:Fallback></mc:AlternateContent>'
        )
    return (
        f'<mc:AlternateContent xmlns:mc="{MC}"><mc:Choice xmlns:p14="{P14}" Requires="p14">'
        '<p:transition spd="med" p14:dur="500"><p:fade/></p:transition></mc:Choice>'
        '<mc:Fallback><p:transition spd="med"><p:fade/></p:transition></mc:Fallback></mc:AlternateContent>'
    )


def timing_xml(slide):
    """Click-triggered entrance animations: the first shape of a click starts it, the others appear with it."""
    if not slide.clicks:
        return ""
    counter = [2]

    def nid():
        counter[0] += 1
        return counter[0]

    pending, built = [], []
    for ids, effect in slide.clicks:
        inner = ""
        for n, spid in enumerate(ids):
            node = "clickEffect" if n == 0 else "withEffect"
            is_sp = slide.kind[spid] == "sp"
            if is_sp:
                pending.append(spid)
            grp = ' grpId="0"' if is_sp else ""
            if effect == "wipe":
                preset, subtype, filt, dur = 22, 8, "wipe(left)", 500
            else:
                preset, subtype, filt, dur = 10, 0, "fade", 500
            inner += (
                f'<p:par><p:cTn id="{nid()}" presetID="{preset}" presetClass="entr" presetSubtype="{subtype}" fill="hold"{grp} nodeType="{node}">'
                '<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{nid()}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
                '<p:to><p:strVal val="visible"/></p:to></p:set>'
                f'<p:animEffect transition="in" filter="{filt}"><p:cBhvr><p:cTn id="{nid()}" dur="{dur}"/>'
                f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>'
                "</p:childTnLst></p:cTn></p:par>"
            )
        outer, mid = nid(), nid()
        built.append(
            f'<p:par><p:cTn id="{outer}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="{mid}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{inner}</p:childTnLst></p:cTn></p:par>'
            "</p:childTnLst></p:cTn></p:par>"
        )
    bld = ""
    for i in pending:
        bg = ' animBg="1"' if i in slide.filled else ""
        bld += f'<p:bldP spid="{i}" grpId="0"{bg}/>'

    return (
        '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
        '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
        + "".join(built)
        + '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
        '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
        "</p:childTnLst></p:cTn></p:par></p:tnLst>" + (f"<p:bldLst>{bld}</p:bldLst>" if bld else "") + "</p:timing>"
    )


def write(slides, template, out):
    """Copy the template's master, layouts, theme and media, and add our slides on its layouts."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(template) as z:
        kept = {n: z.read(n) for n in z.namelist()}
    for name in list(kept):
        if name.startswith("ppt/slides/") or name == "docProps/thumbnail.jpeg":
            del kept[name]
    parts, overrides, media = {}, [], {}

    def add(name, xml, ctype):
        parts[name] = xml
        overrides.append((name, ctype))

    for n, slide in enumerate(slides, start=1):
        layout = LAYOUT_OF[slide.layout]
        shapes = ""
        if layout != 5:
            kind = "ctrTitle" if layout in (1, 6) else "title"
            slide._id += 1
            shapes = placeholder(slide._id, "Title", f'type="{kind}"', body=plain([slide.title]))
        for ph, lines in slide.fills:
            slide._id += 1
            shapes += placeholder(
                slide._id, "Text", ph, body=plain(lines, white=("subTitle" in ph or 'idx="11"' in ph))
            )
        if layout == 2:
            slide._id += 1
            shapes += placeholder(slide._id, "Slide number", 'type="sldNum" sz="quarter" idx="12"', body=number_field())
        shapes += "".join(slide.shapes)
        add(
            f"ppt/slides/slide{n}.xml",
            f"{HEAD}<p:sld {NS}>{tree(shapes)}<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"
            f"{transition_xml(slide.transition)}{timing_xml(slide)}</p:sld>",
            f"{CT}.slide+xml",
        )
        slide_rels = [("rId1", "slideLayout", f"../slideLayouts/slideLayout{layout}.xml")]
        for rid, path in slide.images:
            media[path.name] = path
            slide_rels.append((rid, "image", f"../media/{path.name}"))
        if slide.notes:
            slide_rels.append(("rId2", "notesSlide", f"../notesSlides/notesSlide{n}.xml"))
            note_shapes = (
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide image"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr>'
                '<p:nvPr><p:ph type="sldImg" idx="2"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
                + placeholder(3, "Notes", 'type="body" sz="quarter" idx="3"', body=plain(slide.notes.split("\n")))
            )
            add(
                f"ppt/notesSlides/notesSlide{n}.xml",
                f"{HEAD}<p:notes {NS}>{tree(note_shapes)}<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>",
                f"{CT}.notesSlide+xml",
            )
            parts[f"ppt/notesSlides/_rels/notesSlide{n}.xml.rels"] = rels(
                [
                    ("rId1", "notesMaster", "../notesMasters/notesMaster1.xml"),
                    ("rId2", "slide", f"../slides/slide{n}.xml"),
                ]
            )
        parts[f"ppt/slides/_rels/slide{n}.xml.rels"] = rels(slide_rels)

    # presentation.xml: our slide list and sections in place of the template's two sample slides
    sections, order = [], []
    for n, slide in enumerate(slides):
        if slide.section not in order:
            order.append(slide.section)
            sections.append((slide.section, []))
        sections[order.index(slide.section)][1].append(256 + n)
    section_xml = "".join(
        f'<p14:section name="{escape(name)}" id="{{00000000-0000-4000-8000-{k + 1:012d}}}"><p14:sldIdLst>'
        + "".join(f'<p14:sldId id="{i}"/>' for i in ids)
        + "</p14:sldIdLst></p14:section>"
        for k, (name, ids) in enumerate(sections)
    )
    section_ext = (
        '<p:ext uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}">'
        f'<p14:sectionLst xmlns:p14="{P14}">{section_xml}</p14:sectionLst></p:ext>'
    )
    slide_ids = "".join(f'<p:sldId id="{256 + n}" r:id="rId{100 + n}"/>' for n in range(len(slides)))
    pres = kept["ppt/presentation.xml"].decode("utf-8")
    pres = re.sub(r"<p:sldIdLst>.*?</p:sldIdLst>", f"<p:sldIdLst>{slide_ids}</p:sldIdLst>", pres, flags=re.S)
    assert "<p:extLst>" in pres
    pres = pres.replace("<p:extLst>", "<p:extLst>" + section_ext, 1)
    kept["ppt/presentation.xml"] = pres.encode("utf-8")

    prel = kept["ppt/_rels/presentation.xml.rels"].decode("utf-8")
    prel = re.sub(r'<Relationship [^>]*relationships/slide" Target="slides/[^>]*/>', "", prel)
    prel = prel.replace(
        "</Relationships>",
        "".join(
            f'<Relationship Id="rId{100 + n}" Type="{REL}/slide" Target="slides/slide{n + 1}.xml"/>'
            for n in range(len(slides))
        )
        + "</Relationships>",
    )
    kept["ppt/_rels/presentation.xml.rels"] = prel.encode("utf-8")

    root = kept["_rels/.rels"].decode("utf-8")
    kept["_rels/.rels"] = re.sub(r"<Relationship [^>]*thumbnail[^>]*/>", "", root).encode("utf-8")
    kept["docProps/app.xml"] = (
        f'{HEAD}<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        "<Application>Microsoft Office PowerPoint</Application></Properties>"
    ).encode("utf-8")

    types = kept["[Content_Types].xml"].decode("utf-8")
    types = types.replace("presentationml.template.main+xml", "presentationml.presentation.main+xml")
    types = re.sub(r'<Override PartName="/ppt/slides/slide\d+\.xml"[^>]*/>', "", types)
    types = types.replace(
        '<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"', 1
    )
    types = types.replace(
        "</Types>", "".join(f'<Override PartName="/{n}" ContentType="{t}"/>' for n, t in overrides) + "</Types>"
    )
    kept["[Content_Types].xml"] = types.encode("utf-8")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", kept.pop("[Content_Types].xml"))
        for name, data in kept.items():
            z.writestr(name, data)
        for name, xml in parts.items():
            z.writestr(name, xml)
        for name, path in media.items():
            z.write(path, f"ppt/media/{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    deck = build_slides()
    write(deck, args.template, args.out)
    print(f"wrote {args.out} with {len(deck)} slides")
