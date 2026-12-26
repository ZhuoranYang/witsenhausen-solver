"""Render the experiment report after scripts/figures.py and scripts/rerun.py."""

from pathlib import Path
from io import BytesIO
import json
import matplotlib
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader, simpleSplit

root = Path(__file__).resolve().parents[1]
target = root / "output/pdf/particle-solver.pdf"
target.parent.mkdir(parents=True, exist_ok=True)
fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
for name, face in [
    ("body", "DejaVuSans"),
    ("bold", "DejaVuSans-Bold"),
    ("serif", "DejaVuSerif"),
]:
    pdfmetrics.registerFont(TTFont(name, str(fonts / (face + ".ttf"))))
W, H = 612, 818
L = 43
R = W - L
B = R - L
ink = "#223f39"
green = "#4d8174"
gray = "#536963"
rust = "#ae603e"
blue = "#58778b"
rule = "#d5ddd5"
bg = "#fffefa"
pale = "#eaf0eb"
c = Canvas(str(target), pagesize=(W, H))
c.setTitle("Adaptive transport particles for Witsenhausen’s counterexample")
c.setAuthor("Witsenhausen solver experiment")


def text(x, y, s, size=10, font="body", color=ink, align="left"):
    width = pdfmetrics.stringWidth(s, font, size)
    if align == "center":
        x -= width / 2
    if align == "right":
        x -= width
    if x + width > W - 20 or x < 20:
        print("check width", s)
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, H - y, s)


def rect(x, y, w, h, col, r=0):
    c.setFillColor(HexColor(col))
    c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=0)


def line(x, y, u, v, col=rule, width=1):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(width)
    c.line(x, H - y, u, H - v)


def para(y, s, x=L, w=B, size=10.6, lead=15.7, color=ink, font="body"):
    for row in simpleSplit(s, font, size, w):
        text(x, y, row, size, font, color)
        y += lead
    return y


def caption(y, s):
    return para(y, s, size=9, lead=12.7, color=gray)


def sub(y, s):
    text(L, y, s, 15, "serif")


def begin(n, section, title):
    rect(0, 0, W, H, bg)
    text(L, 35, "WITSENHAUSEN    /    SCALAR CONTROL", 8.4, "bold", green)
    text(R, 35, section.upper(), 8.4, "bold", gray, "right")
    line(L, 46, R, 46)
    text(L, 86, title, 23, "serif")
    line(L, 779, R, 779)
    text(
        L,
        798,
        "SOLVER LAB     /     Numerical study     /     26 December 2026",
        8,
        "body",
        gray,
    )
    text(R, 798, f"{n}   /   7", 8.5, "bold", green, "right")


def eq(y, latex):
    buf = BytesIO()
    math_to_image(
        r"$\quad " + latex + r"\quad$",
        buf,
        prop=FontProperties(size=13),
        dpi=240,
        format="png",
        color=ink,
    )
    image = ImageReader(buf)
    w, h = image.getSize()
    scale = min(72 / 240, (B - 22) / w, 38 / h)
    c.drawImage(
        image,
        (W - w * scale) / 2,
        H - y - h * scale / 2,
        w * scale,
        h * scale,
        mask="auto",
    )


def fig(y, name):
    img = ImageReader(str(root / f"docs/figures/{name}.png"))
    w, h = img.getSize()
    ht = B * h / w
    c.drawImage(img, L, H - y - ht, B, ht)
    return y + ht


def band(y, title, s, h=73):
    rect(L, y, B, h, pale, 6)
    text(L + 13, y + 19, title, 10, "bold", ink)
    last = para(y + 37, s, x=L + 13, w=B - 26, size=9.7, lead=13.6)
    if last - 11 > y + h:
        print("band overflow", title)


def table(y, rows, widths, ht=24, size=9.4):
    assert sum(widths) == B
    for i, row in enumerate(rows):
        rect(L, y, B, ht, ink if not i else (pale if i % 2 else bg))
        x = L
        for j, (t, w) in enumerate(zip(row, widths, strict=True)):
            f = "bold" if not i else "body"
            fs = size - 0.4 if not i else size
            if pdfmetrics.stringWidth(t, f, fs) > w - 12:
                print("cell overflow", t)
            text(
                x + 7 if j == 0 else x + w - 7,
                y + ht / 2 + 3,
                t,
                fs,
                f,
                "#ffffff" if not i else ink,
                "left" if j == 0 else "right",
            )
            x += w
        y += ht
    line(L, y, R, y)


def arrow(x, y, u):
    line(x, y, u, y, gray, 1.4)
    line(u - 5, y - 3.6, u, y, gray, 1.4)
    line(u - 5, y + 3.6, u, y, gray, 1.4)


def dot(x, y, r, col):
    c.setFillColor(HexColor(col))
    c.circle(x, H - y, r, fill=1, stroke=0)


begin(1, "Results", "Adaptive transport particles")
para(
    117,
    "Can a cloud of point masses discover a useful signaling policy, and how much of that solution can we keep after merging the points?",
    size=12.4,
    lead=18,
)
sub(182, "The classical experiment")
para(
    204,
    "Alice observes a centered Gaussian X with standard deviation 5. She changes it to S = f(X). Bob sees Y = S + Z with independent unit Gaussian noise and estimates S by h(Y).",
)
eq(247, r"J=\mathbb{E}\left[k^2(S-X)^2+(S-h(Y))^2\right],\qquad k=0.2")
for j, (name, val, note) in enumerate(
    [
        ("START", "31 levels", "Crowded groups"),
        ("MERGE", "5 levels", "Pool neighbors"),
        ("GROW", "35,999 levels", "Move and split"),
        ("COMPRESS", "143 pieces", "Keep local slopes"),
    ]
):
    x = L + 138 * j
    rect(x, 271, 112, 77, pale if j < 3 else "#f5e8dc", 6)
    text(x + 56, 290, name, 8.5, "bold", rust if j == 3 else green, "center")
    text(x + 56, 313, val, 12, "serif", ink, "center")
    text(x + 56, 333, note, 8.3, "body", gray, "center")
    if j < 3:
        arrow(x + 115, 310, x + 135)
caption(
    366,
    "The classical centered run learned the signal locations from the objective. The final conversion adds a slope in each merged input interval. The resulting signal law is no longer purely atomic.",
)
sub(422, "What changed the result?")
table(
    439,
    [
        ["Controller", "Size", "Reference cost", "Local rank"],
        ["Flat particles", "719", "0.166922493907673", "6"],
        ["Flat particles", "35,999", "0.166922310168610", "4"],
        ["Merged, one slope per cell", "143", "0.166922310095648", "1, tie"],
        ["Kaiqing Zhang’s entry", "719", "0.166922310095541", "1, record"],
    ],
    [207, 60, 162, 97],
    25,
    9.5,
)
caption(
    582,
    "The scorer ranks each candidate separately against the 18 December feed. A first-place tie means the score is within the ranking tolerance. The 143-piece candidate costs slightly more than the record.",
)
band(
    632,
    "Main finding",
    "At a fixed budget, relocating and resplitting flat particles recovered the direct fit. Retaining local variation inside the merged cells gave a larger gain. That extra slope changes what Alice can communicate.",
    83,
)
caption(
    741,
    "The experiments are local and numerical. The solver uses no published controller coefficients, no polynomial branch fit and no global optimality certificate.",
)
c.showPage()

begin(2, "Derivation", "Which distribution do we move?")
para(
    115,
    "The source law P stays fixed. A particle at sᵢ represents the signal Alice sends for a source interval. Its mass wᵢ is the Gaussian probability of that interval. We optimize the signal law Q.",
)
eq(
    165,
    r"Q=\sum_i w_i\delta_{s_i},\qquad \mathcal{F}(Q)=K W_2^2(P,Q)+\mathrm{mmse}(Q),\quad K=k^2",
)
para(
    204,
    "For prescribed masses, match increasing source quantiles to increasing sites. This minimizes squared movement. It also constructs Alice’s map from Q. Given this map, Bob minimizes squared error by taking the conditional mean h. The unit Gaussian density is φ.",
)
eq(
    273,
    r"h(y)=\frac{\sum_i w_i s_i\,\varphi(y-s_i)}{\sum_i w_i\,\varphi(y-s_i)},\qquad R(s)=\mathbb{E}_Z[(s-h(s+Z))^2]",
)
sub(320, "1    Move the sites")
para(
    342,
    "Hold the masses fixed. The source centroid mᵢ is the mean of X inside cell i. Divide the cost derivative by wᵢ to obtain the particle velocity with the sign reversed. This is the Wasserstein gradient restricted to particles with fixed masses.",
)
eq(
    406,
    r"g_i=2K(s_i-m_i)+R^\prime(s_i),\qquad R^\prime(s)=\mathbb{E}[2e+Ze^2],\quad e=s-h(s+Z)",
)
para(
    440,
    "Differentiate the Gaussian kernel at a fixed observation y. Refitting Bob contributes no first-order term because his residual is orthogonal to every function of Y.",
)
sub(498, "2    Move the interval boundaries")
para(
    520,
    "At the cut b between two sites, moving the cut transfers probability. Let C(x,s) be the movement penalty K(s − x)² plus R(s). A stationary interior cut equates both choices.",
)
eq(576, r"\partial_b\mathcal{F}=p_X(b)\,[C(b,s_i)-C(b,s_{i+1})]")
para(
    611,
    "These boundary updates change masses separately from the fixed-mass site gradient. The code interleaves sites and cuts, scales the gradient with a tridiagonal curvature approximation, then uses up to six past gradient changes to accelerate descent with backtracking. Each trial recomputes Bob.",
)
band(
    687,
    "What is solved numerically?",
    "We try two odd policies, one crossing zero and one jumping there. The lower atomic cost wins. The procedure optimizes a nonconvex objective and can depend on initialization.",
    71,
)
c.showPage()

begin(3, "Classical trajectory", "How the signal law changes")
para(
    115,
    "The teal bars show Q. The rust curve shows the observation law after adding noise. Both give probability in bins of width 0.5. Horizontal axes show the central region. Labels give the accepted step and the full number of levels.",
)
fig(159, "signal-law")
caption(
    532,
    "At this scale 11 and 719 levels look almost identical. Many new sites occupy a small neighborhood of an old signal. Distant tail sites carry very little probability.",
)
fig(570, "central")
caption(
    722,
    "Zooming into the central group reveals what the histogram hides. Small splits let Alice move less by using the fine structure of X. The right panel shows actual point masses, without binning.",
)
c.showPage()

begin(4, "Adaptive algorithm", "Merge, move, then split")
para(
    116,
    "The algorithm changes the number of particles in two ways. Merging removes competing signal groups. Splitting creates either a new distant signal or more resolution inside one group.",
)
for j, (label, marks) in enumerate(
    [
        ("Crowded groups", [(0, 3), (8, 4), (23, 4), (31, 3), (86, 5)]),
        ("Pool mass", [(15, 8), (86, 5)]),
        ("Move sites", [(27, 8), (73, 5)]),
        ("Split again", [(20, 5), (33, 6), (73, 5)]),
    ]
):
    x = L + 138 * j
    rect(x, 157, 112, 79, pale, 5)
    line(x + 10, 204, x + 102, 204, "#aec0b7", 1.1)
    for u, r in marks:
        line(x + 13 + u, 204, x + 13 + u, 204 - 3.2 * r, green, 1.4)
        dot(x + 13 + u, 204 - 3.2 * r, r, rust if j == 3 else green)
    text(x + 56, 225, label, 8.4, "bold", ink, "center")
    if j < 3:
        arrow(x + 115, 195, x + 135)
caption(
    253,
    "Schematic of one neighborhood. The actual optimization also performs the reflected operations on the other side of zero.",
)
sub(301, "A    Merge redundant clusters")
para(
    324,
    "Adjacent sites less than or equal to one noise standard deviation apart belong to the same group by chaining. Test pooling two adjacent groups at their mass-weighted center. A symmetric group spanning zero stays at zero. Accept the best decrease with Bob refitted.",
)
sub(399, "B    Explore the tails")
para(
    421,
    "Move the surviving sites and cuts. Test distant children of the outer cell in half-unit increments from 1 to 12 at σ = 5. Split at the midpoint and keep a new tail when it improves cost. Recheck possible merges after adding a tail.",
)
sub(494, "C    Refine the interior")
para(
    516,
    "On a stable smooth stretch, implicitly differentiate the stationarity equation in the input. The local response slope α is clipped by flooring the denominator at 2K in the implementation.",
)
eq(
    565,
    r"\alpha_i=\frac{2K}{\max(2K,\,2K+R^{\prime\prime}(s_i))},\qquad \rho(x)\ \propto\ [p_X(x)\alpha_i]^{1/3}",
)
para(
    602,
    "The frozen cost of representing an interval of width ℓ by a constant is approximately Kαᵢ pₓ ℓ³ / 12. Minimizing the resulting sum at a fixed count gives the density ρ. Split cells with the largest integrated density, and displace each child by αᵢ times its change in source centroid.",
)
band(
    683,
    "Stopping and safeguards",
    "Reject unordered proposals, backtrack moves and reduce a failed split batch. Stop at the requested budget or if the proposed splits fail. The final redistribution preserves major gaps and improves allocation within them.",
    78,
)
c.showPage()


begin(5, "Diagnostics", "What changes at each step?")
para(
    116,
    "All four charts track the same 719-level classical run. The largest changes come early. Later moves reduce the remaining error by several orders of magnitude.",
)
fig(153, "trajectory")
caption(
    461,
    "Distance is W₂ between consecutive discrete signal laws, computed by integrating their two quantile maps on common source intervals. Rust marks merges, purple marks new tails, green marks local splits and gold marks redistribution. The lower plotting limit is 10⁻¹³.",
)
sub(534, "A controlled test of merging")
table(
    551,
    [
        ["Start", "Merge enabled", "End levels", "Final atomic cost"],
        ["31 levels", "No", "719", "0.9466135510"],
        ["31 levels", "Yes", "719", "0.1669224939"],
        ["One level", "Yes", "719", "0.1669224939"],
    ],
    [137, 111, 104, 174],
    22,
)
para(
    665,
    "From the crowded start, five merges reduced estimation error from 0.9584 to 0.0199 while raising movement cost from 0.0111 to 0.2299. Moving the five remaining sites then lowered movement cost to 0.1437. The final 719-level policy used 0.1348 for movement and 0.0321 for estimation.",
)
caption(
    743,
    "Controls use the centered configuration and the same final budget. A sparse start also works here. The comparison does not establish that merging helps at every initialization.",
)
c.showPage()

begin(6, "Compression", "What should a merged group keep?")
para(
    115,
    "After training, the budget can shrink. Put adjacent pairs into a priority queue. Repeatedly merge the least expensive pair, deferring merges across major gaps. Update just its neighbors. The choice of merge cost determines what information survives.",
)
sub(181, "Flat cells")
para(
    202,
    "Pooling two levels at their weighted mean incurs a local squared distortion proportional to w₁w₂(s₁ − s₂)² / (w₁ + w₂). Weight this by local curvature. At a fixed budget, temporarily free slots by merging, split high-distortion cells, redistribute and move again. Test the combined change with a freshly computed posterior.",
)
sub(286, "Cells with one slope")
para(
    308,
    "Use each particle’s position, source centroid, source variance and local slope α to approximate a linear response within its interval. Merge by keeping weighted means and the covariance of source and signal. The least-squares slope is Cov(X,S) / Var(X). Pin the intercept at zero in a central cell.",
)
para(
    386,
    "The weights include local curvature. After greedy merging, sweep over each pair of neighboring blocks and choose the shared cut with the least combined squared error on this approximation. Keep the large gaps fixed. Six alternating passes require no branch polynomial solve.",
)
fig(446, "scale")
caption(
    634,
    "Left, the observed excess approximately follows 0.0947 / N² in this classical run. The million-level check exceeds the evaluator’s 100,000-piece limit. Right, all curves use the same dense particle solution before compression. The one-slope curve is floored at 10⁻¹³ because differences this small are hard to resolve.",
)
band(
    692,
    "At 143 output pieces, refinement mattered",
    "Refining the shared cuts reduced the reference excess from 1.63 × 10⁻¹³ to 1.07 × 10⁻¹³. The flat output at the same count had an excess of 4.80 × 10⁻⁶.",
    69,
)
c.showPage()

begin(7, "Checks and scope", "Five benchmark settings")
para(
    116,
    "At σ = 5 the two initial symmetries compete separately. These trajectories use a common budget of 360 nonnegative sites. The final controller comparison below uses larger training budgets and a separate compression step.",
)
fig(160, "settings")
sub(341, "Compressed controllers evaluated locally")
rows = [["k", "Dense levels", "Pieces", "Reference cost", "Excess", "Tie margin"]]
for j, n, b in [
    (1, 4095, 80),
    (2, 35999, 72),
    (3, 4095, 360),
    (4, 9216, 360),
    (5, 9216, 360),
]:
    d = json.loads(
        (root / f"runs/scores/refined-affine-k0.{j}0-from{n}-n{b}.json").read_text()
    )
    assert d["rank"] == 1 and d["tied"]
    rows.append(
        [
            f"{j / 10:.1f}",
            f"{n:,}",
            str(d["result"]["n_pieces"]),
            format(d["result"]["cost"], ".15f"),
            format(d["excess"], ".2e"),
            format(d["margin"], ".2e"),
        ]
    )
table(357, rows, [39, 94, 55, 156, 89, 93], 21.5, 9)
caption(
    504,
    "Excess is the candidate score minus the incumbent score. The margin is 10⁻¹³ plus both estimated errors. Each selected candidate tied first in evaluator 1.1.0. None set a new record or was submitted.",
)
rep = json.loads((root / "runs/reproduction.json").read_text())
sub(556, "Reproducibility and limits")
para(
    578,
    f"A clean run reproduced {len(rep['replicas'])} files byte for byte and matched {len(rep['scores'])} repeated reference evaluations. This checks implementation consistency. The 143-piece budget was selected empirically. The procedure has no guarantee of minimal size, global optimality or generalization beyond these scalar settings.",
    size=10.1,
    lead=14.4,
)
text(L, 654, "Sources and related methods", 10.4, "bold", green)
for j, (title, url) in enumerate(
    [
        (
            "Wu and Verdú   /   Optimal transport formulation",
            "https://www.stat.yale.edu/~yw562/reprints/wasswitz.cdc11.pdf",
        ),
        (
            "Zhu   /   Variational analysis and finite quantization",
            "https://arxiv.org/abs/2609.18992",
        ),
        (
            "Astra and Zhang   /   Scalar branches and adaptive approximation",
            "https://github.com/kzhang66/kzhang66.github.io/tree/master/assets/Witsenhausen-Counterexample",
        ),
        (
            "Valafar   /   Reported classical value used for the gap plots",
            "https://github.com/Aram-Valafar/witsenhausen-counterexample",
        ),
        (
            "Witsenhausen leaderboard   /   Reference evaluator and ranking rule",
            "https://github.com/hassanmunif/witsenhausen-leaderboard/blob/faae1f6064ba054ff140603b98857d5dcb8b21f0/scripts/score_all.py#L267-L300",
        ),
    ]
):
    y = 674 + j * 18
    text(L, y, title, 9.2, "body", blue)
    text(R, y, "Open source  ↗", 8.7, "body", blue, "right")
    c.linkURL(url, (L, H - y - 4, R, H - y + 10), relative=0, thickness=0)
c.showPage()
c.save()
