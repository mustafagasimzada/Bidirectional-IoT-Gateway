"""
figures/make_architecture.py

Draws Figure 1 (bidirectional gateway architecture) as figures/architecture.svg
and renders figures/architecture.png (needs `pip install cairosvg`).

The diagram follows the paper exactly:
  * data plane: upstream -> eth0 -> br0 (transparent bridge, nftables forward
    hook) -> wlan0 -> protected IoT device;
  * control plane, once per 1-second window and per direction: Eq. 1 features,
    then RF, rules (Eq. 2) and guard (Eq. 3) evaluated in parallel, combined by
    Eq. 4 (a guarded union, not a fallback chain), then O(1) set updates.

Usage:  python figures/make_architecture.py
"""

from __future__ import annotations

import os

W, H = 1000, 1060
FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"
TEXT, MUTED = "#1f1f1f", "#5f5f5f"
BLUE, BLUE_BG = "#257de0", "#e8f1fc"
ORANGE, ORANGE_BG = "#e8642a", "#fdece3"
GRAY, GRAY_BG = "#9a9a9a", "#f6f6f6"
VIOLET, VIOLET_BG = "#6b4fbb", "#efeafb"

parts: list = []


def box(x, y, w, h, title, lines=(), stroke=GRAY, fill="#ffffff", title_size=19, rx=12, bold=True):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
    n = 1 + len(lines)
    line_h = 24
    top = y + h / 2 - (n - 1) * line_h / 2 + 6
    weight = "700" if bold else "400"
    parts.append(f'<text x="{x + w / 2}" y="{top}" text-anchor="middle" font-size="{title_size}" font-weight="{weight}" fill="{TEXT}">{title}</text>')
    for i, line in enumerate(lines, start=1):
        parts.append(f'<text x="{x + w / 2}" y="{top + i * line_h}" text-anchor="middle" font-size="16" fill="{MUTED}">{line}</text>')


def arrow(x1, y1, x2, y2, color=GRAY, dashed=False, marker="gray", width=2.2):
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{dash} marker-end="url(#{marker})"/>')


def path(d, color=GRAY, dashed=False, marker="gray", width=2.2):
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash} marker-end="url(#{marker})"/>')


def label(x, y, text, size=15, color=MUTED, anchor="middle", weight="400"):
    parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{text}</text>')


# ---------------------------------------------------------------- title
label(40, 46, "Figure 1 — Bidirectional edge security gateway (Raspberry Pi 4)", size=24, color=TEXT, anchor="start", weight="700")

# ---------------------------------------------------------------- data plane
label(40, 92, "DATA PLANE — every packet", size=14, color=BLUE, anchor="start", weight="700")
y0, bh = 110, 96
box(40, y0, 170, bh, "Upstream", ["untrusted network"], stroke=GRAY, fill=GRAY_BG)
box(290, y0, 420, bh, "br0 — transparent L2 bridge", ["eth0  ⇄  wlan0", "nftables drop: @blocked_in, @quarantined"], stroke=BLUE, fill=BLUE_BG, title_size=19)
box(790, y0, 170, bh, "IoT device", ["protected (MY_IP)", "no changes needed"], stroke=GRAY, fill=GRAY_BG)
for xa, xb in ((210, 290), (710, 790)):
    arrow(xa, y0 + 36, xb - 4, y0 + 36, color=BLUE, marker="blue")
    arrow(xb, y0 + 62, xa + 4, y0 + 62, color=BLUE, marker="blue")
label(250, y0 + 28, "in", size=13, color=BLUE)
label(250, y0 + 84, "out", size=13, color=BLUE)
label(750, y0 + 28, "in", size=13, color=BLUE)
label(750, y0 + 84, "out", size=13, color=BLUE)

# divider
parts.append(f'<line x1="40" y1="252" x2="960" y2="252" stroke="#dddddd" stroke-width="1.5"/>')
label(40, 284, "CONTROL PLANE — once per 1-second window", size=14, color=VIOLET, anchor="start", weight="700")

# ---------------------------------------------------------------- capture
arrow(500, y0 + bh, 500, 318, color=GRAY, marker="gray")
label(512, 238, "packet copy", size=14, anchor="start")
box(170, 322, 660, 78, "Direction split  (src/gateway.py)", ["inbound: dst = MY_IP    ·    outbound: src = MY_IP"])

# ---------------------------------------------------------------- features
arrow(500, 400, 500, 438)
box(170, 442, 660, 78, "Feature extractor — 7 features (Eq. 1)", ["count · bytes · avg size · inter-arrival · rate · unique IPs · SYN ratio"], title_size=18)

# ---------------------------------------------------------------- three components in parallel
cy, ch, cw = 580, 112, 280
xs = (40, 360, 680)
for x in xs:
    path(f"M500 520 L500 548 L{x + cw / 2} 548 L{x + cw / 2} {cy - 4}")
box(xs[0], cy, cw, ch, "RF  — Random Forest", ["one model per direction", "100 trees, depth ≤ 10"])
box(xs[1], cy, cw, ch, "R  — Rules (Eq. 2)", ["rand-source flood (u ≥ 20)", "small+fast · SYN flood"])
box(xs[2], cy, cw, ch, "G  — Guard (Eq. 3)", ["size ≥ 1000 B, SYN &lt; 0.1,", "≤ 2 peers → veto (video)"])
label(512, 540, "evaluated in parallel", size=14, anchor="start")

# ---------------------------------------------------------------- combined decision
dy = 758
for x in xs:
    path(f"M{x + cw / 2} {cy + ch} L{x + cw / 2} {dy - 26} L500 {dy - 26} L500 {dy - 4}")
box(220, dy, 560, 84, "D = (RF ∨ R) ∧ ¬G", ["combined decision (Eq. 4 / Algorithm 1)"], stroke=VIOLET, fill=VIOLET_BG, title_size=22)

# ---------------------------------------------------------------- enforcement
ey, eh = 912, 96
path(f"M500 {dy + 84} L500 {ey - 26} L250 {ey - 26} L250 {ey - 4}", color=ORANGE, marker="orange")
path(f"M500 {ey - 26} L750 {ey - 26} L750 {ey - 4}", color=ORANGE, marker="orange")
label(512, ey - 34, "BLOCK", size=14, color=ORANGE, anchor="start", weight="700")
box(80, ey, 340, eh, "Inbound attack", ["add source IPs → blocked_in", "(auto-expires, default 5 min)"], stroke=ORANGE, fill=ORANGE_BG)
box(580, ey, 340, eh, "Outbound bot behaviour", ["add MY_IP → quarantined", "(auto-expires, default 10 min)"], stroke=ORANGE, fill=ORANGE_BG)

# feedback to the data plane: O(1) set updates enter br0 from below,
# routed around every box (left and right margins, then the gap under the data plane).
fy = y0 + bh + 22
path(f"M80 {ey + eh / 2} L14 {ey + eh / 2} L14 {fy} L380 {fy} L380 {y0 + bh + 4}", color=ORANGE, dashed=True, marker="orange")
path(f"M920 {ey + eh / 2} L986 {ey + eh / 2} L986 {fy} L620 {fy} L620 {y0 + bh + 4}", color=ORANGE, dashed=True, marker="orange")
parts.append(f'<text x="30" y="600" text-anchor="middle" font-size="14" font-weight="700" fill="{ORANGE}" transform="rotate(-90 30 600)">O(1) nftables set update</text>')
parts.append(f'<text x="972" y="600" text-anchor="middle" font-size="14" font-weight="700" fill="{ORANGE}" transform="rotate(90 972 600)">O(1) nftables set update</text>')

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">
<defs>
  <marker id="gray" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{GRAY}"/></marker>
  <marker id="blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{BLUE}"/></marker>
  <marker id="orange" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ORANGE}"/></marker>
</defs>
<rect width="{W}" height="{H}" fill="#ffffff"/>
{chr(10).join(parts)}
</svg>
'''

here = os.path.dirname(os.path.abspath(__file__))
svg_path = os.path.join(here, "architecture.svg")
with open(svg_path, "w", encoding="utf-8") as f:
    f.write(svg)
print(f"wrote {svg_path}")

try:
    import cairosvg

    png_path = os.path.join(here, "architecture.png")
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=png_path, output_width=W * 2)
    print(f"wrote {png_path}")
except ImportError:
    print("cairosvg not installed; skipped PNG (pip install cairosvg)")
