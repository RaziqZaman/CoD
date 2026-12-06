#!/usr/bin/env python3
"""Render square IMDb contrast graphics and the corresponding four-slide deck."""
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

from render_representation_slides import geometry, make_plot, txt, panel, NAVY, BLUE, TEAL, ORANGE, MUTED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phi10_no_cola_20261204/analysis/representation_slides_imdb"
VIEWS = [
    ("paper", None, "Paper prompt · 16 candidates", "One fixed paper prompt, sampled 16 times", "paper_candidates_square"),
    ("strategy", None, "Custom prompts · 16 candidates", "Eight editing strategies, sampled twice each", "custom_candidates_square"),
    ("strategy", "boundary", "Boundary selection · aligned directions", "The three smallest eligible teacher logit margins", "boundary_square"),
    ("strategy", "diverse", "Diversity selection · separated directions", "The actual global-diversity selection for this original", "diversity_square"),
]


def blank(width, height):
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def square(data, coordinates, audit, view):
    arm, method, title, subtitle, stem = view
    rows = data["candidates"][arm]
    for row in rows:
        row["slide_arm"] = arm
    selected = audit["selected_indices_zero_based"][method] if method else []
    color = ORANGE if method == "boundary" else TEAL if method == "diverse" else BLUE
    fig, ax = blank(10, 10)
    txt(ax, .43, .22, "PHI-3.5 MINI  /  IMDb · SEED 0  /  NO FLIP REQUIRED", 10, color=MUTED, weight="bold")
    txt(ax, .43, .58, title, 22, weight="bold")
    txt(ax, .43, 1.04, subtitle, 11.5, color=MUTED)
    panel(ax, .43, 1.43, 9.14, 1.15, fill="#EDF3FA")
    txt(ax, .62, 1.56, "ORIGINAL · TEACHER POSITIVE", 9, color=MUTED, weight="bold")
    txt(ax, .62, 1.83, "\n".join(textwrap.wrap(data["anchor"]["text"], width=108)), 11.6)
    make_plot(fig, rows, coordinates[:16] if arm == "paper" else coordinates[16:], selected, color,
              position=[.025, .14, .95, .60])
    if method:
        txt(ax, .63, 8.66, "ACTUAL PAIRWISE ANGLES · FULL 768-D SPACE", 9.5, color=MUTED, weight="bold")
        for j, (pair, angle) in enumerate(zip(audit[method]["pair_ids"], audit[method]["true_angles_degrees"])):
            x = .65 + j*3.12
            txt(ax, x, 8.97, f"{angle:.1f}°", 24, color=color, weight="bold")
            txt(ax, x+1.35, 9.14, " ↔ ".join(pair), 9, color=MUTED)
    else:
        n = sum(row["nominal_eligible"] for row in rows)
        txt(ax, .62, 8.79, f"16 generated outputs · {n} eligible · {16-n} filtered", 13, weight="bold")
        txt(ax, .62, 9.18, "● eligible candidate       × filtered output       ★ original", 10, color=MUTED)
    txt(ax, .43, 9.61, "Same 3D projection onto the diversity span. Selected diversity angles are preserved; other angles can change.", 8.3, color=MUTED)
    txt(ax, .43, 9.81, "Directions are normalized teacher edits. Exact texts and projection details accompany these images.", 8.3, color=MUTED)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT/f"{stem}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def list_panel(ax, rows, arm):
    prefix = "P" if arm == "paper" else "C"
    txt(ax, 9.15, .47, "All 16 generated outputs", 20, weight="bold")
    txt(ax, 9.15, .94, "Text excerpts · × indicates a filtered output", 10.3, color=MUTED)
    y = 1.38
    for i, row in enumerate(rows):
        label = f"{prefix}{i+1:02}" + (" ×" if not row["nominal_eligible"] else "")
        txt(ax, 9.15, y, label, 9.8, color=BLUE if row["nominal_eligible"] else MUTED, weight="bold")
        excerpt = textwrap.shorten(row["text"].replace("\\n", " ").replace("\n", " "), width=130, placeholder=" …")
        lines = textwrap.wrap(excerpt, width=80)
        txt(ax, 9.79, y, "\n".join(lines), 9.2, color=NAVY if row["nominal_eligible"] else MUTED)
        y += .18*len(lines) + .075
    assert y < 8.56, y


def selection_text(ax, rows, audit, method, color):
    title = "Three closely aligned edits" if method == "boundary" else "Three more separated edits"
    txt(ax, 9.15, .47, title, 20, weight="bold")
    txt(ax, 9.15, .94, "Exact selected CFE texts", 10.3, color=MUTED)
    y = 1.40
    for i in audit["selected_indices_zero_based"][method]:
        r = rows[i]
        gap = abs(r["teacher_logits"][1]-r["teacher_logits"][0])
        pred = "positive" if r["teacher_prediction"] else "negative"
        txt(ax, 9.15, y, f"C{i+1:02}  ·  teacher {pred}  ·  logit gap {gap:.3f}", 11.2, color=color, weight="bold")
        lines = textwrap.wrap(r["text"], width=76)
        txt(ax, 9.15, y+.33, "\n".join(lines), 11.1)
        y += .33 + .22*len(lines) + .32
    assert y < 7.35, y
    panel(ax, 9.06, 7.40, 6.42, .87, fill="#EDF3FA")
    note = ("Boundary angles: 12.0–13.9°.\nAll three edits point in similar directions."
            if method == "boundary" else "Diversity angles: 51.5–92.6°.\nMore separated, but not all mutually orthogonal.")
    txt(ax, 9.23, 7.57, note, 13, weight="bold")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((OUT/"example.json").read_text())
    coordinates, audit = geometry(data)
    audit["display_warning"] = "This projection compresses boundary angles. Printed values always use the full 768-dimensional representations."
    (OUT/"projection.json").write_text(json.dumps(audit, indent=2)+"\n")
    for view in VIEWS:
        square(data, coordinates, audit, view)
    with PdfPages(OUT/"phi_representation_slides.pdf") as pdf:
        for index, view in enumerate(VIEWS, 1):
            arm, method, _, _, stem = view
            fig, ax = blank(16, 9)
            picture = fig.add_axes([.0125, .0222, .5375, .9556])
            picture.imshow(mpimg.imread(OUT/f"{stem}.png"))
            picture.axis("off")
            panel(ax, 8.96, .25, 6.60, 8.25)
            if method:
                selection_text(ax, data["candidates"][arm], audit, method, ORANGE if method == "boundary" else TEAL)
            else:
                list_panel(ax, data["candidates"][arm], arm)
            txt(ax, 9.15, 8.65, "Full texts and source records are in the speaker notes.", 9.5, color=MUTED)
            txt(ax, 15.04, 8.65, f"{index}/4", 9.5, color=MUTED)
            fig.savefig(OUT/f"slide_{index:02}.png", dpi=160, facecolor="white")
            pdf.savefig(fig)
            plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
