#!/usr/bin/env python3
"""Render the actual Phi paper-prompt resampling protocol as a vector diagram."""
import json
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/phi10_no_cola_20261204/analysis/paper_resampling"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    examples = json.loads((OUTPUT / "paper_prompt_examples.json").read_text())
    example = next(e for e in examples["examples"]
                   if e["dataset"] == "sst2" and e["seed"] == 6)
    prompt = example["candidates"][0]["generation_metadata"]["prompt"]
    assert all(c["generation_metadata"]["prompt"] == prompt for c in example["candidates"])
    sentence = next(line for line in prompt.splitlines() if line.startswith("Given a sentence"))
    excerpt = f". . . {sentence.removesuffix('.')} . . ."
    wrapper = textwrap.TextWrapper(width=60, replace_whitespace=False,
                                  drop_whitespace=False, break_long_words=False,
                                  break_on_hyphens=False)
    prompt_lines = [wrapped for line in excerpt.split("\n")
                    for wrapped in (wrapper.wrap(line) or [""])]
    prompt_size, prompt_spacing = 15, 1.28
    prompt_height = .95 + len(prompt_lines)*prompt_size*prompt_spacing/72
    extra_height = prompt_height - 1.12
    height = 17.1 + extra_height

    def y_position(value):
        return value + extra_height if value >= 4.40 else value

    fig = plt.figure(figsize=(16, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(height, 0))
    ax.axis("off")
    navy, muted, line = "#173047", "#526877", "#78909F"
    blue, green, amber = "#EDF4FA", "#EAF6F1", "#FFF3DF"

    def text(x, y, value, size=12, weight="normal", color=navy, ha="center"):
        return ax.text(x, y_position(y), value, fontsize=size, fontweight=weight, color=color,
                       ha=ha, va="center", linespacing=1.42)

    def box(x, y, w, h, title, body, fill=blue, title_size=13, body_size=11.5):
        ax.add_patch(FancyBboxPatch((x, y_position(y)), w, h, boxstyle="round,pad=0.025,rounding_size=0.09",
                                   facecolor=fill, edgecolor="#BBCDD7", linewidth=1.0))
        text(x+w/2, y+.25, title, title_size, "bold")
        if body:
            text(x+w/2, y+.29+(h-.29)/2, body, body_size)

    def arrow(points, color=line):
        points = [(x, y_position(y)) for x, y in points]
        for start, end in zip(points[:-2], points[1:-1]):
            ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=1.5)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                    mutation_scale=14, linewidth=1.5, color=color,
                                    shrinkA=0, shrinkB=1))

    text(.6, .42, "COUNTERFACTUAL DISTILLATION  /  EXPERIMENT PROTOCOL", 10, "bold", muted, "left")
    text(.6, .95, "Paper-prompt resampling", 27, "bold", ha="left")
    text(.6, 1.46, "Our Phi-3.5 Mini experiment · 8 originals → 24 selected counterfactuals → 32 training examples",
         12, color=muted, ha="left")

    box(3.0, 2.02, 8.2, .87, "1   Start with 8 originals",
        "Use the frozen teacher’s prediction for each original.")
    arrow([(7.1, 2.92), (7.1, 3.22)])
    prompt_box = FancyBboxPatch((3.0, 3.25), 8.2, prompt_height,
                               boxstyle="round,pad=0.025,rounding_size=0.09",
                               facecolor=blue, edgecolor="#BBCDD7", linewidth=1.0)
    ax.add_patch(prompt_box)
    text(7.1, 3.51, "2   Paper-prompt excerpt", 14, "bold")
    prompt_artist = ax.text(3.3, 3.89, "\n".join(prompt_lines), fontsize=prompt_size,
                            fontweight="bold", fontfamily="DejaVu Sans Mono", color=navy,
                            va="top", ha="left", linespacing=prompt_spacing)
    arrow([(7.1, 4.40), (7.1, 4.69)])
    box(3.0, 4.72, 8.2, 1.08, "3   Sample 16 candidate outputs per original",
        "Same prompt each time · temperature 0.9 · top-p 0.95\nBatch size 4 · output limit: 128 tokens (768 for IMDb)")
    arrow([(7.1, 5.83), (7.1, 6.12)])
    box(3.0, 6.15, 8.2, 1.27, "4   Clean, score and filter the accumulated candidates",
        "Strip surrounding quotes; retain every raw attempt in the cache.\nReject malformed, truncated, unchanged, duplicate or overlapping text.\nTeacher supplies predictions, logits and representations; validate edit directions.",
        body_size=11.2)
    arrow([(7.1, 7.45), (7.1, 7.79)])

    ax.add_patch(Polygon([(x, y_position(y)) for x, y in
                         [(7.1, 7.82), (10.7, 8.62), (7.1, 9.42), (3.5, 8.62)]],
                         facecolor=amber, edgecolor="#CDB37C", linewidth=1.2))
    text(7.1, 8.62, "≥3 strict-eligible candidates per original\nin BOTH paper and custom prompt arms?", 11.8, "bold")
    box(12.0, 7.94, 3.4, 1.36, "Top up deficient originals",
        "Add 16 attempts in BOTH arms.\nSame original, same prompt.\nMaximum 80 attempts per arm.",
        fill=amber, title_size=10.7, body_size=10.0)
    arrow([(10.72, 8.62), (11.97, 8.62)])
    text(11.35, 8.03, "No +\nbudget left", 9.3, color=muted)
    arrow([(13.7, 7.91), (13.7, 5.26), (11.23, 5.26)])
    arrow([(7.1, 9.45), (7.1, 9.99)])
    text(9.55, 9.72, "Yes, or attempt cap reached", 10, color=muted)
    box(3.0, 10.02, 8.2, .73, "5   Freeze the final paper candidate pool",
        "Use this same pool for the two eligibility policies below.", fill=green)

    arrow([(7.1, 10.78), (7.1, 11.00), (4.1, 11.00), (4.1, 11.22)])
    arrow([(7.1, 11.00), (11.9, 11.00), (11.9, 11.22)])
    box(.8, 11.25, 6.6, 1.10, "NO FLIP REQUIRED",
        "Keep quality-eligible candidates from either teacher class.\nA teacher nonflip can still be selected.", fill=blue)
    box(8.6, 11.25, 6.6, 1.10, "FLIP REQUIRED",
        "Also require teacher prediction to flip\nand agree with the requested target class.", fill=green)
    arrow([(4.1, 12.38), (4.1, 12.48), (8, 12.48), (8, 12.56)])
    arrow([(11.9, 12.38), (11.9, 12.48), (8, 12.48)])
    ax.add_patch(FancyBboxPatch((.8, y_position(12.59)), 14.4, .39,
                               boxstyle="round,pad=0.025,rounding_size=0.06",
                               facecolor=amber, edgecolor="#CDB37C", linewidth=.8))
    text(8, 12.785, "Each policy runs BOTH selectors separately. Any original with <3 eligible candidates → condition infeasible.",
         10.5, color=navy)
    arrow([(8, 13.01), (8, 13.11), (4.1, 13.11), (4.1, 13.20)])
    arrow([(8, 13.11), (11.9, 13.11), (11.9, 13.20)])
    box(.8, 13.22, 6.6, 1.24, "6a   Global diversity · 3 per original",
        "Maximize the smallest cosine distance among all\n24 normalized teacher-representation edit directions.\nRequire an optimality certificate.", fill=blue, body_size=11)
    box(8.6, 13.22, 6.6, 1.24, "6b   Global boundary closeness · 3 per original",
        "Minimize the total absolute teacher logit margin.\nFor binary labels: |positive logit − negative logit|.\nChoose the 3 smallest eligible margins per original.", fill=blue, body_size=11)
    arrow([(4.1, 14.49), (4.1, 14.72), (8, 14.72), (8, 14.99)])
    arrow([(11.9, 14.49), (11.9, 14.72), (8, 14.72)])
    box(3.0, 15.02, 10.0, .87, "7   Distill a separate student for each configuration",
        "8 originals + 24 selected CFEs = 32 examples · final checkpoint evaluated once", fill=green)

    ax.plot([.6, 15.4], [y_position(16.22)]*2, lw=.8, color="#BBCDD7")
    text(.6, 16.46, "Paper/custom top-ups are paired to match attempt counts. Both Phi policies therefore use a pool grown using the strict quota.",
         10, color=muted, ha="left")
    text(.6, 16.74, "“Global optimum” applies to the sampled eligible pool. Teacher flips and surface filters do not certify human-valid counterfactuals.",
         10, color=muted, ha="left")
    fig.canvas.draw()
    bounds = prompt_artist.get_window_extent(fig.canvas.get_renderer())
    box_bounds = prompt_box.get_window_extent(fig.canvas.get_renderer())
    assert box_bounds.contains(bounds.x0, bounds.y0) and box_bounds.contains(bounds.x1, bounds.y1), "Prompt exceeds block 2"
    (OUTPUT / "paper_prompt_sst2_verbatim.txt").write_text(prompt)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT/f"paper_prompt_resampling.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
