"""Contact sheet for CP2 / the purpose audit: every figure at print size (same dpi), in paper order, each with its
one-line message. Missing figures get a labelled empty slot at their planned size.

    ~/lumen/.venv/bin/python papers/lumen_v1/viz/contact_sheet.py
Writes papers/lumen_v1/reviews/figs_contact.png (renders cached in /data/lumen/paper_viz/contact/).
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
FIGS = os.path.join(PAPER, "figs")
OUT = os.path.join(PAPER, "reviews", "figs_contact.png")
TMP = "/data/lumen/paper_viz/contact"
DPI = 200

# (file, figure number, planned size in inches, one-line message; FIGURES.md, with the two truth fixes noted there)
SHEET = [
    ("teaser.pdf", "Fig. 1", (7.16, 2.4),
     "At night the camera can name only what the lamp reaches, and lidar remembers everything else; lumen aims camera "
     "and light where its belief is least certain."),
    ("ranges.pdf", "Fig. 2", (7.16, 1.9),
     "Every sensor locates far but names near, and darkness and murk widen the gap. Every curve is checked against "
     "public real data."),
    ("system.pdf", "Fig. 3", (7.16, 1.7),
     "Each sensor enters only as a capability table; the same tables update the belief and score the lookahead."),
    ("headline.pdf", "Fig. 4", (7.16, 2.05),
     "lumen tops every rung on the surface and ties the published planner underwater; its picture rises faster than "
     "field practice's, on less energy at the surface and more underwater."),
    ("tracklife.pdf", "Fig. 6", (7.16, 2.3),
     "lidar locates a buoy far away and holds it in memory; when it is the most uncertain thing in the picture, lumen "
     "turns camera and lamp to it, closes in, names it, and moves on."),
]


def font(size, bold=False):
    for p in (os.path.expanduser("~/.local/share/fonts/DejaVuSans-Bold.ttf" if bold else
                                 "~/.local/share/fonts/DejaVuSans.ttf"),
              "/usr/share/fonts/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/noto/NotoSans-Regular.ttf",
              os.path.expanduser("~/.local/share/fonts/DejaVuSans.ttf")):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render(pdf):
    os.makedirs(TMP, exist_ok=True)
    base = os.path.join(TMP, os.path.splitext(os.path.basename(pdf))[0])
    subprocess.run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile", "-f", "1", "-l", "1", pdf, base], check=True)
    return Image.open(base + ".png").convert("RGB")


def wrap(draw, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def main():
    margin, gap = 40, 34
    W = int(7.16 * DPI) + 2 * margin
    fh, fb, fs = font(26, True), font(22), font(18)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    blocks = []
    for name, num, (w_in, h_in), msg in SHEET:
        p = os.path.join(FIGS, name)
        img = render(p) if os.path.exists(p) else None
        head = f"{num}  {name}" + ("" if img else "  (not delivered yet)")
        lines = wrap(probe, msg, fb, W - 2 * margin)
        blocks.append((head, lines, img, (int(w_in * DPI), int(h_in * DPI))))
    H = margin + 60
    for head, lines, img, (pw, ph) in blocks:
        H += 34 + 28 * len(lines) + 8 + (img.height if img else ph) + gap
    H += margin
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    d.text((margin, margin), f"lumen v1 figures at print size ({DPI} dpi, full width = 7.16 in) · {stamp}", font=fh,
           fill="#0b0b0b")
    y = margin + 60
    for head, lines, img, (pw, ph) in blocks:
        d.line([(margin, y - gap // 2), (W - margin, y - gap // 2)], fill="#e4e3df", width=2)
        d.text((margin, y), head, font=fh, fill="#0b0b0b" if img else "#d0021b")
        y += 34
        for ln in lines:
            d.text((margin, y), ln, font=fb, fill="#52514e")
            y += 28
        y += 8
        if img:
            sheet.paste(img, (margin, y))
            d.rectangle([margin - 1, y - 1, margin + img.width, y + img.height], outline="#c9c8c4", width=1)
            y += img.height
        else:
            d.rectangle([margin, y, margin + pw, y + ph], outline="#c9c8c4", width=3)
            d.text((margin + 20, y + ph // 2 - 12), "empty slot: figure not yet in figs/", font=fs, fill="#8a8985")
            y += ph
        y += gap
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    sheet.save(OUT, optimize=True)
    print(OUT, sheet.size)


if __name__ == "__main__":
    main()
