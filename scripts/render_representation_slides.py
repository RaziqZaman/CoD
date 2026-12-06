#!/usr/bin/env python3
"""Render four presentation slides from actual Phi candidate pools and selections.

A common orthogonal projection is used throughout each deck. It can be fitted
jointly to both prompt pools or to the selected diversity span. Full-space and
projected angular measurements are stored separately.
"""
import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import proj3d
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/phi10_no_cola_20261204/analysis/representation_slides"
NAVY, BLUE, TEAL, ORANGE = "#173047", "#4472c4", "#00877A", "#D47B24"
MUTED, GRAY = "#617487", "#A7B3BE"
PAIRS = [(0, 1), (0, 2), (1, 2)]


def is_eligible(row):
    """Use the exported experiment policy, falling back to older nominal exports."""
    return row["eligible_for_policy"] if "eligible_for_policy" in row else row["nominal_eligible"]


def angles(v):
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return [float(np.degrees(np.arccos(np.clip(v[a] @ v[b], -1, 1)))) for a, b in PAIRS]


def pairwise_angle_summary(v):
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    values = np.degrees(np.arccos(np.clip(v @ v.T, -1, 1)))[np.triu_indices(len(v), 1)]
    return {"n": len(v), "mean": float(values.mean()), "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max())}


def geometry(data):
    rows = data["candidates"]["paper"] + data["candidates"]["strategy"]
    h = np.asarray(data["anchor"]["representation"])
    delta = np.asarray([r["representation"] for r in rows]) - h
    assert delta.shape == (32, 768)
    norms = np.linalg.norm(delta, axis=1)
    assert np.all(norms > 1e-8)
    unit = delta / norms[:, None]
    selected = data["search_record"]["selected_indices"]
    indices = np.asarray(selected["diverse"]) + 16
    eligible_indices = {arm: np.asarray([offset+i for i, r in enumerate(data["candidates"][arm])
                                        if is_eligible(r)])
                        for arm, offset in [("paper", 0), ("strategy", 16)]}
    balanced = data.get("projection_method") == "balanced_prompt_svd"
    if balanced:
        # Each prompt arm contributes half the squared weight, independent of
        # its eligible count. Filtered attempts and method selections do not fit the basis.
        weighted = np.concatenate([unit[ii] / np.sqrt(2*len(ii)) for ii in eligible_indices.values()])
        _, _, vt = np.linalg.svd(weighted, full_matrices=False)
        basis = vt[:3].T
        mean = np.mean([unit[ii].mean(axis=0) for ii in eligible_indices.values()], axis=0) @ basis
        mean /= np.linalg.norm(mean)
        difference = mean - np.ones(3)/np.sqrt(3)
        display = np.eye(3)
        if difference @ difference > 1e-12:
            display -= 2*np.outer(difference, difference)/(difference @ difference)
        basis = basis @ display
        method = ("Uncentered rank-3 SVD of unit teacher-edit directions from both eligible prompt pools, "
                  "with equal total weight per arm, followed by an orthogonal display rotation aligning "
                  "the pooled mean with the positive diagonal. No selected trio determines the basis.")
    else:
        basis, _ = np.linalg.qr(unit[indices].T)
        coordinates = unit @ basis
        u, _, vt = np.linalg.svd(coordinates[indices])
        display = (u @ vt).T
        basis = basis @ display
        method = "Orthogonal projection onto the span of the actual selected diversity directions, followed by a common orthogonal display transform."
    coordinates = unit @ basis
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    if not balanced:
        np.testing.assert_allclose(unit[indices] @ unit[indices].T,
                                  coordinates[indices] @ coordinates[indices].T, atol=1e-12)
    audit = {
        "method": method,
        "projection_method": "balanced_prompt_svd" if balanced else "selected_diversity_span",
        "selected_diversity_angles_preserved": not balanced,
        "normalization": "Unit h(candidate)-h(original), where h is the cached masked mean final hidden layer.",
        "dimension": 768, "basis": basis.tolist(),
        "camera": data.get("display_camera", {"elev": 24, "azim": 43, "type": "orthographic"}),
        "same_projection_camera_limits_across_slides": True,
        "axis_limits": [min(-.5, float(coordinates.min())-.05), 1.1],
        "selection_policy": ("strict: teacher flip required" if data["policy"] == "strict"
                             else "nominal: teacher flip not required"),
        "require_teacher_flip": data["policy"] == "strict",
        "angle_measurements_use_full_space": True,
        "coordinates": {"paper": coordinates[:16].tolist(), "strategy": coordinates[16:].tolist()},
        "squared_norm_retained": {"paper": (coordinates[:16]**2).sum(1).tolist(), "strategy": (coordinates[16:]**2).sum(1).tolist()},
        "overall_squared_norm_retained": float((coordinates**2).sum()/32),
        "selected_indices_zero_based": selected,
        "prompt_angular_spread": {arm: {"full_space": pairwise_angle_summary(unit[ii]),
                                       "projected": pairwise_angle_summary(coordinates[ii])}
                                  for arm, ii in eligible_indices.items()},
    }
    for method in ("boundary", "diverse"):
        ii = np.asarray(selected[method])+16
        audit[method] = {"true_angles_degrees": angles(unit[ii]), "projected_angles_degrees": angles(coordinates[ii]),
                         "pair_ids": [[f"C{selected[method][a]+1:02}", f"C{selected[method][b]+1:02}"] for a, b in PAIRS]}
    return coordinates, audit


def canvas():
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    overlay = fig.add_axes([0, 0, 1, 1])
    overlay.set(xlim=(0, 16), ylim=(9, 0))
    overlay.axis("off")
    return fig, overlay


def txt(ax, x, y, value, size=12, color=NAVY, weight="normal", **kwargs):
    return ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                   ha="left", va="top", linespacing=1.3, **kwargs)


def panel(ax, x, y, w, h, fill="#F4F7FB", edge="none"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                              facecolor=fill, edgecolor=edge, lw=.8))


def make_plot(fig, rows, xyz, selected, color, position=None, camera=None, axis_limits=None):
    ax = fig.add_axes(position or [.015, .155, .55, .595], projection="3d")
    ax.set_facecolor("none")
    ax.set_proj_type("ortho")
    camera = camera or {"elev": 24, "azim": 43}
    ax.view_init(elev=camera["elev"], azim=camera["azim"])
    ax.set_box_aspect((1, 1, 1))
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(*(axis_limits or [-.50, 1.10]))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_ticks([0, .5, 1])
        axis.set_tick_params(labelsize=8, colors=MUTED, pad=1)
        axis.pane.fill = False
        axis.pane.set_edgecolor("#E7EDF2")
        axis._axinfo["grid"]["color"] = "#E4EAF0"
        axis.line.set_color("#CBD5DE")
    ax.set_xlabel("Display direction 1", fontsize=9, color=MUTED, labelpad=2)
    ax.set_ylabel("Display direction 2", fontsize=9, color=MUTED, labelpad=2)
    ax.set_zlabel("Display direction 3", fontsize=9, color=MUTED, labelpad=2)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["text"], []).append(i)
    for ids in groups.values():
        i = ids[0]
        chosen = any(j in selected for j in ids)
        eligible = any(is_eligible(rows[j]) for j in ids)
        c = color if chosen else (BLUE if not selected and eligible else GRAY)
        alpha = 1 if chosen or not selected else .30
        ax.quiver(0, 0, 0, *xyz[i], color=c, alpha=.90 if chosen else .15,
                  linewidth=2.4 if chosen else .7, arrow_length_ratio=.065)
        ax.scatter(*xyz[i], s=120 if chosen else 48, c=c, marker="o" if eligible else "x",
                   alpha=alpha, depthshade=False, linewidths=1.3, edgecolors="white" if eligible else None)
    ax.scatter(0, 0, 0, marker="*", s=230, c=NAVY, depthshade=False)
    fig.canvas.draw()
    occupied = []
    renderer = fig.canvas.get_renderer()
    label_font = FontProperties(size=8.5, weight="bold")
    points = []
    for ids in groups.values():
        x, y, _ = proj3d.proj_transform(*xyz[ids[0]], ax.get_proj())
        points.append(ax.transData.transform((x, y))*72/fig.dpi)
    prefix = "P" if rows[0]["slide_arm"] == "paper" else "C"
    for ids in groups.values():
        i = ids[0]
        x, y, _ = proj3d.proj_transform(*xyz[i], ax.get_proj())
        px, py = ax.transData.transform((x, y))*72/fig.dpi
        label = "/".join(f"{prefix}{j+1:02}" for j in ids)
        width = renderer.get_text_width_height_descent(label, label_font, False)[0]*72/fig.dpi
        offsets = [(dx, dy) for dx in range(-96, 97, 12) for dy in range(-72, 73, 12)
                   if abs(dx)+abs(dy) >= 12]
        def cost(offset):
            dx, dy = offset
            box = (px+dx-3, py+dy-3, px+dx+width+3, py+dy+12)
            overlap = sum(max(0, min(box[2], b[2])-max(box[0], b[0])) *
                          max(0, min(box[3], b[3])-max(box[1], b[1])) for b in occupied)
            over_points = sum(box[0]-4 < qx < box[2]+4 and box[1]-4 < qy < box[3]+4 for qx,qy in points)
            return overlap*10000 + over_points*10000 + (dx+width/2)**2+dy*dy
        offset = min(offsets, key=cost)
        dx, dy = offset
        occupied.append((px+dx-3, py+dy-3, px+dx+width+3, py+dy+12))
        chosen = any(j in selected for j in ids)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=8.5,
                    color=color if chosen else MUTED, weight="bold" if chosen else "normal",
                    bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.90),
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=.5))
    ox, oy, _ = proj3d.proj_transform(0, 0, 0, ax.get_proj())
    ax.annotate("Original", (ox, oy), xytext=(-40, -19), textcoords="offset points",
                fontsize=10, weight="bold", color=NAVY)
    return ax


def candidate_list(ax, rows, arm):
    prefix = "P" if arm == "paper" else "C"
    eligible = sum(r["nominal_eligible"] for r in rows)
    txt(ax, 9.35, 2.21, f"16 outputs · {eligible} eligible", 17, weight="bold")
    txt(ax, 9.35, 2.62, "Candidate texts  /  × = filtered", 10.5, color=MUTED)
    y = 3.00
    for i, row in enumerate(rows):
        display = row["text"].replace("\\n", " ").replace("\n", " ")
        display = textwrap.shorten(display, width=102, placeholder=" …")
        wrapped = textwrap.wrap(display, width=57)
        valid = row["nominal_eligible"]
        txt(ax, 9.35, y, f"{prefix}{i+1:02}" + (" ×" if not valid else ""), 10, BLUE if valid else MUTED, "bold")
        txt(ax, 10.03, y, "\n".join(wrapped), 10.4, NAVY if valid else MUTED)
        y += .21*len(wrapped)+.065
    assert y < 8.28, f"Candidate list overflow: {y}"


def selection_panel(ax, rows, audit, method, color):
    chosen = audit["selected_indices_zero_based"][method]
    title = "Smallest teacher logit margins" if method == "boundary" else "Near-orthogonal directions"
    txt(ax, 9.35, 2.22, title, 19, weight="bold")
    y = 2.82
    for i in chosen:
        row = rows[i]
        margin = abs(row["teacher_logits"][1]-row["teacher_logits"][0])
        txt(ax, 9.35, y, f"C{i+1:02}", 14, color, "bold")
        txt(ax, 10.08, y, row["text"], 15, weight="bold")
        pred = "positive" if row["teacher_prediction"] else "negative"
        txt(ax, 10.08, y+.32, f"Teacher: {pred}  ·  logit gap {margin:.3f}", 10.5, color=MUTED)
        y += .84
    panel(ax, 9.18, 5.46, 6.10, 1.62, fill="#FFFFFF", edge="#DEE6EF")
    txt(ax, 9.42, 5.66, "PAIRWISE ANGLES IN THE FULL 768-D SPACE", 10, color=MUTED, weight="bold")
    for j, (ids, value) in enumerate(zip(audit[method]["pair_ids"], audit[method]["true_angles_degrees"])):
        txt(ax, 9.42+j*1.94, 6.08, f"{value:.1f}°", 25, color, "bold")
        txt(ax, 9.42+j*1.94, 6.61, " ↔ ".join(ids), 10.5, color=MUTED)
    note = ("These boundary selections are also spread out.\nBoundary closeness does not imply a common edit direction."
            if method == "boundary" else "All three angles are close to 90°.\nC01 and C06 overlap with boundary; C02 replaces C10.")
    txt(ax, 9.35, 7.34, note, 12, color=NAVY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.root
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((out/"example.json").read_text())
    xyz, audit = geometry(data)
    (out/"projection.json").write_text(json.dumps(audit, indent=2)+"\n")
    settings = [
        ("paper", None, "Paper prompt: 16 candidate CFEs", "One fixed paper prompt, sampled 16 times"),
        ("strategy", None, "Custom prompts: 16 candidate CFEs", "Eight editing strategies, sampled twice each"),
        ("strategy", "boundary", "Boundary selection", "Highlight the three CFEs with the smallest teacher logit margins"),
        ("strategy", "diverse", "Diversity selection", "Highlight the three near-orthogonal teacher edit directions"),
    ]
    with PdfPages(out/"phi_representation_slides.pdf") as pdf:
        for index, (arm, method, title, subtitle) in enumerate(settings, 1):
            rows = data["candidates"][arm]
            for r in rows:
                r["slide_arm"] = arm
            fig, ax = canvas()
            txt(ax, .55, .25, f"PHI-3.5 MINI  /  SENTIMENT140  /  SEED 3  /  NO FLIP REQUIRED", 10, color=MUTED, weight="bold")
            txt(ax, .55, .62, title, 29, weight="bold")
            txt(ax, .55, 1.17, subtitle, 13.5, color=MUTED)
            panel(ax, .55, 1.66, 14.90, .49, fill="#EDF3FA")
            txt(ax, .76, 1.76, "ORIGINAL", 10, color=MUTED, weight="bold")
            txt(ax, 2.00, 1.72, data["anchor"]["text"].rstrip(), 18, weight="bold")
            txt(ax, 11.80, 1.79, "Teacher prediction: positive", 11.5, color=MUTED)
            panel(ax, 9.14, 2.19, 6.34, 5.99)
            selected = audit["selected_indices_zero_based"][method] if method else []
            color = ORANGE if method == "boundary" else TEAL if method == "diverse" else BLUE
            make_plot(fig, rows, xyz[:16] if arm == "paper" else xyz[16:], selected, color)
            if method:
                selection_panel(ax, rows, audit, method, color)
            else:
                candidate_list(ax, rows, arm)
            txt(ax, .62, 7.80, "● eligible candidate    × filtered output    ★ original", 10.5, color=MUTED)
            txt(ax, .62, 8.10, "Repeated outputs share a point; (+n) indicates additional identical outputs.", 9.5, color=MUTED)
            ax.plot([.55, 15.45], [8.43, 8.43], color="#DCE5ED", lw=.8)
            txt(ax, .55, 8.57, "Same 3D view on every slide: unit teacher edit directions projected onto the selected diversity span.", 10, color=MUTED)
            txt(ax, .55, 8.78, "Diversity-trio angles are preserved exactly; other directions are projected. Full candidate texts and provenance are in the notes.", 9.5, color=MUTED)
            txt(ax, 15.10, 8.72, f"{index}/4", 10, color=MUTED)
            stem = f"slide_{index:02}_{'paper' if index==1 else 'custom' if index==2 else method}"
            for extension in ("png", "svg", "pdf"):
                fig.savefig(out/f"{stem}.{extension}", dpi=160, facecolor="white")
            pdf.savefig(fig)
            plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
