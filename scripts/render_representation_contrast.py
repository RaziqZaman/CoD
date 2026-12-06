#!/usr/bin/env python3
"""Render square contrast graphics and a four-slide deck from an exported example."""
import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

from render_representation_slides import geometry, is_eligible, make_plot, txt, panel, NAVY, BLUE, TEAL, ORANGE, MUTED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phi10_no_cola_20261204/analysis/representation_slides_imdb"
VIEWS = [
    ("paper", None, "Paper prompt · 16 candidates", "One fixed paper prompt, sampled 16 times", "paper_candidates_square"),
    ("strategy", None, "Custom prompts · 16 candidates", "Eight editing strategies, sampled twice each", "custom_candidates_square"),
    ("strategy", "boundary", "Boundary selection · more aligned directions", "The three smallest eligible teacher logit margins", "boundary_square"),
    ("strategy", "diverse", "Diversity selection · separated directions", "The actual global-diversity selection for this original", "diversity_square"),
]


def blank(width, height):
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def square(data, coordinates, audit, view, cropped=False, plot_only=False):
    arm, method, title, subtitle, stem = view
    rows = data["candidates"][arm]
    for row in rows:
        row["slide_arm"] = arm
    selected = audit["selected_indices_zero_based"][method] if method else []
    color = ORANGE if method == "boundary" else TEAL if method == "diverse" else BLUE
    fig, ax = blank(10, 10)
    # Refit the retained vertical band into a square canvas. The 3D axes keep
    # their equal box aspect, so this changes layout without stretching geometry.
    cropped = cropped or plot_only
    crop_top, crop_bottom = (2.58 if plot_only else 1.39), 9.55
    if cropped:
        ax.set_ylim(crop_bottom, crop_top)
    record = data["search_record"]
    dataset = {"imdb": "IMDb", "yelp": "Yelp", "sst2": "SST-2", "amazon": "Amazon", "sentiment140": "Sentiment140"}[record["dataset"]]
    policy = "FLIP REQUIRED" if data["policy"] == "strict" else "NO FLIP REQUIRED"
    if not cropped:
        txt(ax, .43, .22, f"PHI-3.5 MINI  /  {dataset} · SEED {record['seed']}  /  {policy}", 10, color=MUTED, weight="bold")
        txt(ax, .43, .58, title, 22, weight="bold")
        txt(ax, .43, 1.04, subtitle, 11.5, color=MUTED)
    if not plot_only:
        panel(ax, .43, 1.43, 9.14, 1.15, fill="#EDF3FA")
        prediction = "POSITIVE" if data["anchor"]["teacher_prediction"] else "NEGATIVE"
        txt(ax, .62, 1.56, f"ORIGINAL · TEACHER {prediction}", 9, color=MUTED, weight="bold")
        original = data["anchor"]["text"]
        short = len(original) <= 130
        txt(ax, .62, 1.83, "\n".join(textwrap.wrap(original, width=78 if short else 108)), 14.2 if short else 11.6)
    plot_position = [.025, .14, .95, .60]
    if cropped:
        plot_position = [.025, (crop_bottom-8.6)/(crop_bottom-crop_top),
                         .95, 6/(crop_bottom-crop_top)]
    make_plot(fig, rows, coordinates[:16] if arm == "paper" else coordinates[16:], selected, color,
              position=plot_position, camera=audit["camera"], axis_limits=audit["axis_limits"])
    if method:
        txt(ax, .63, 8.66, "ACTUAL PAIRWISE ANGLES · FULL 768-D SPACE", 9.5, color=MUTED, weight="bold")
        for j, (pair, angle) in enumerate(zip(audit[method]["pair_ids"], audit[method]["true_angles_degrees"])):
            x = .65 + j*3.12
            txt(ax, x, 8.97, f"{angle:.1f}°", 24, color=color, weight="bold")
            txt(ax, x+1.35, 9.14, " ↔ ".join(pair), 9, color=MUTED)
    else:
        n = sum(is_eligible(row) for row in rows)
        txt(ax, .62, 8.68, f"16 generated outputs · {n} eligible · {16-n} filtered", 13, weight="bold")
        spread = audit["prompt_angular_spread"][arm]["full_space"]["mean"]
        if audit["projection_method"] == "balanced_prompt_svd":
            projected_spread = audit["prompt_angular_spread"][arm]["projected"]["mean"]
            spread_text = f"Eligible mean pairwise angle: {spread:.1f}° full space · {projected_spread:.1f}° in 3D"
        else:
            spread_text = f"Eligible CFEs · mean pairwise angle in full space: {spread:.1f}°"
        txt(ax, .62, 9.02, spread_text, 12.2, color=BLUE, weight="bold")
    if not method or cropped:
        txt(ax, .62, 9.36, "● eligible candidate       × filtered output       ★ original", 9, color=MUTED)
    true_b = audit["boundary"]["true_angles_degrees"]
    projected_b = audit["boundary"]["projected_angles_degrees"]
    if not cropped and audit["projection_method"] == "balanced_prompt_svd":
        txt(ax, .43, 9.61, "One joint 3D projection, fitted to both eligible prompt pools with equal arm weights. Unit teacher-edit directions.", 8.3, color=MUTED)
        if method:
            projected_d = audit["diverse"]["projected_angles_degrees"]
            disclosure = (f"Projected angles: boundary {min(projected_b):.1f}–{max(projected_b):.1f}°; diversity {min(projected_d):.1f}–{max(projected_d):.1f}°. "
                          "The numerical angles above use the full 768-D space.")
        else:
            disclosure = "Full-space and projected means are both shown above. The projection changes angles. Repeated texts share a point."
        txt(ax, .43, 9.81, disclosure, 8.3, color=MUTED)
    elif not cropped:
        txt(ax, .43, 9.61, "Unit teacher-edit directions projected onto the selected diversity span. Selected diversity angles are preserved.", 8.3, color=MUTED)
        txt(ax, .43, 9.81, f"Boundary: {min(true_b):.1f}–{max(true_b):.1f}° in full space; {min(projected_b):.1f}–{max(projected_b):.1f}° in 3D. Repeated texts share a point.", 8.3, color=MUTED)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT/f"{stem}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def text_square(data, audit, method):
    """Complement a selection plot with only its original and exact CFE texts."""
    color = ORANGE if method == "boundary" else TEAL
    stem = "boundary_text_square" if method == "boundary" else "diversity_text_square"
    fig, ax = blank(10, 10)
    panel(ax, .35, .28, 9.30, 1.63, fill="#EDF3FA")
    prediction = "POSITIVE" if data["anchor"]["teacher_prediction"] else "NEGATIVE"
    txt(ax, .58, .48, f"ORIGINAL · TEACHER {prediction}", 11.5, color=MUTED, weight="bold")
    txt(ax, .58, .87, "\n".join(textwrap.wrap(data["anchor"]["text"], width=87)), 15)
    texts = []
    for rank, i in enumerate(audit["selected_indices_zero_based"][method]):
        row = data["candidates"]["strategy"][i]
        y = 2.40 + rank*2.40
        gap = abs(row["teacher_logits"][1]-row["teacher_logits"][0])
        pred = "positive" if row["teacher_prediction"] else "negative"
        txt(ax, .58, y, f"C{i+1:02}  ·  teacher {pred}  ·  logit gap {gap:.3f}", 14, color=color, weight="bold")
        texts.append(txt(ax, .58, y+.43, "\n".join(textwrap.wrap(row["text"], width=76)), 17))
    fig.canvas.draw()
    for artist in texts:
        bounds = artist.get_window_extent(fig.canvas.get_renderer())
        assert bounds.x1 < fig.bbox.x1-.15*fig.dpi, "CFE text exceeds right margin"
        assert bounds.y0 > .15*fig.dpi, "CFE text exceeds bottom margin"
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT/f"{stem}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def list_panel(ax, rows, arm):
    prefix = "P" if arm == "paper" else "C"
    txt(ax, 9.15, .47, "All 16 generated outputs", 20, weight="bold")
    txt(ax, 9.15, .94, "Text excerpts · × indicates a filtered output", 10.3, color=MUTED)
    y = 1.38
    for i, row in enumerate(rows):
        eligible = is_eligible(row)
        label = f"{prefix}{i+1:02}" + (" ×" if not eligible else "")
        txt(ax, 9.15, y, label, 9.8, color=BLUE if eligible else MUTED, weight="bold")
        excerpt = textwrap.shorten(row["text"].replace("\\n", " ").replace("\n", " "), width=130, placeholder=" …")
        lines = textwrap.wrap(excerpt, width=80)
        txt(ax, 9.79, y, "\n".join(lines), 9.2, color=NAVY if eligible else MUTED)
        y += .18*len(lines) + .075
    assert y < 8.56, y


def selection_text(ax, rows, audit, method, color):
    title = "Three more aligned edits" if method == "boundary" else "Three more separated edits"
    txt(ax, 9.15, .47, title, 20, weight="bold")
    subtitle = ("Exact selected CFE texts · 3/3 teacher flips verified" if audit["require_teacher_flip"]
                else "Exact selected CFE texts")
    txt(ax, 9.15, .94, subtitle, 10.3, color=MUTED)
    y = 1.40
    short = all(len(rows[i]["text"]) <= 160 for i in audit["selected_indices_zero_based"][method])
    for i in audit["selected_indices_zero_based"][method]:
        r = rows[i]
        gap = abs(r["teacher_logits"][1]-r["teacher_logits"][0])
        pred = "positive" if r["teacher_prediction"] else "negative"
        txt(ax, 9.15, y, f"C{i+1:02}  ·  teacher {pred}  ·  logit gap {gap:.3f}", 11.2, color=color, weight="bold")
        lines = textwrap.wrap(r["text"], width=61 if short else 76)
        txt(ax, 9.15, y+.33, "\n".join(lines), 14 if short else 11.1)
        y += max(1.65, .33 + .28*len(lines) + .32) if short else .33 + .22*len(lines) + .32
    assert y < 7.35, y
    panel(ax, 9.06, 7.40, 6.42, .87, fill="#EDF3FA")
    angles = audit[method]["true_angles_degrees"]
    label = "Boundary" if method == "boundary" else "Diversity"
    detail = ("The three edits have more similar directions." if method == "boundary"
              else "More separated, but not all mutually orthogonal.")
    note = f"{label} angles: {min(angles):.1f}–{max(angles):.1f}°.\n{detail}"
    txt(ax, 9.23, 7.57, note, 13, weight="bold")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Directory containing example.json and receiving the rendered assets")
    parser.add_argument("--crop-square-frame", action="store_true",
                        help="Remove headings and footers from standalone squares, retaining original through legend")
    parser.add_argument("--squares-only", action="store_true",
                        help="Export standalone images without rebuilding the presentation")
    parser.add_argument("--plot-only-squares", action="store_true",
                        help="Start standalone plot squares at the representation figure and end at its legend")
    parser.add_argument("--text-companions", action="store_true",
                        help="Export complementary square original-and-CFE-text images for slides 3 and 4")
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((OUT/"example.json").read_text())
    if data["policy"] == "strict":
        for indices in data["search_record"]["selected_indices"].values():
            for i in indices:
                row = data["candidates"]["strategy"][i]
                assert is_eligible(row)
                assert row["teacher_prediction"] != data["anchor"]["teacher_prediction"]
    coordinates, audit = geometry(data)
    audit["display_warning"] = "This projection can change both prompt-pool and selected-trio angles. Printed values always use the full 768-dimensional representations."
    (OUT/"projection.json").write_text(json.dumps(audit, indent=2)+"\n")
    for view in VIEWS:
        square(data, coordinates, audit, view, cropped=args.crop_square_frame, plot_only=args.plot_only_squares)
    if args.text_companions:
        for method in ("boundary", "diverse"):
            text_square(data, audit, method)
    if args.squares_only:
        print(OUT)
        return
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
