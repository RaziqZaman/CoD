#!/usr/bin/env python3
"""Render the first three stages of the Phi paper-prompt resampling protocol."""
import json
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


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
    highlight = "make the minimal necessary change to flip the sentiment"
    assert excerpt.count(highlight) == 1
    highlight_start = excerpt.index(highlight)
    highlight_end = highlight_start + len(highlight)
    wrapper = textwrap.TextWrapper(width=60, replace_whitespace=False,
                                  drop_whitespace=False, break_long_words=False,
                                  break_on_hyphens=False)
    prompt_lines = wrapper.wrap(excerpt)
    assert "".join(prompt_lines) == excerpt
    prompt_size, prompt_spacing = 15, 1.28
    line_height = prompt_size*prompt_spacing/72
    prompt_height = .95 + len(prompt_lines)*line_height
    prompt_top = 1.58
    sampling_top = prompt_top + prompt_height + .35
    width, height = 9.4, sampling_top + 1.43
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    navy, line, fill = "#173047", "#78909F", "#EDF4FA"
    highlight_color = "#4472c4"
    left, center, box_width = .6, width/2, 8.2

    def text(x, y, value, size=12, weight="normal"):
        return ax.text(x, y, value, fontsize=size, fontweight=weight, color=navy,
                       ha="center", va="center", linespacing=1.42)

    def box(y, h, title, body=None, title_size=13):
        patch = FancyBboxPatch((left, y), box_width, h,
                              boxstyle="round,pad=0.025,rounding_size=0.09",
                              facecolor=fill, edgecolor="#BBCDD7", linewidth=1.0)
        ax.add_patch(patch)
        text(center, y+.25, title, title_size, "bold")
        if body:
            text(center, y+.29+(h-.29)/2, body, 11.5)
        return patch

    def arrow(top, bottom):
        ax.add_patch(FancyArrowPatch((center, top), (center, bottom), arrowstyle="-|>",
                                    mutation_scale=14, linewidth=1.5, color=line,
                                    shrinkA=0, shrinkB=1))

    box(.35, .87, "1   Start with 8 originals",
        "Use the frozen teacher’s prediction for each original.")
    arrow(1.25, prompt_top-.03)
    prompt_box = box(prompt_top, prompt_height, "2   Paper-prompt excerpt", title_size=14)

    # Place colored spans on common baselines so the requested phrase can wrap
    # across lines without changing its font, spacing, or exact wording.
    font = FontProperties(family="DejaVu Sans Mono", weight="bold", size=prompt_size)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    offset, prompt_artists, colored_text = 0, [], []
    for index, content in enumerate(prompt_lines):
        cuts = sorted({0, len(content), max(0, min(len(content), highlight_start-offset)),
                       max(0, min(len(content), highlight_end-offset))})
        for start, end in zip(cuts[:-1], cuts[1:]):
            value = content[start:end]
            colored = highlight_start <= offset+start < highlight_end
            if colored:
                colored_text.append(value)
            prefix_width = renderer.get_text_width_height_descent(content[:start], font, False)[0]/fig.dpi
            prompt_artists.append(ax.text(
                left+.3+prefix_width, prompt_top+.82+index*line_height, value,
                fontproperties=font, color=highlight_color if colored else navy,
                va="baseline", ha="left"))
        offset += len(content)
    assert "".join(colored_text) == highlight

    arrow(prompt_top+prompt_height+.03, sampling_top-.03)
    box(sampling_top, 1.08, "3   Sample 16 candidate outputs per original",
        "Same prompt each time · temperature 0.9 · top-p 0.95\nBatch size 4 · output limit: 128 tokens (768 for IMDb)")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box_bounds = prompt_box.get_window_extent(renderer)
    for artist in prompt_artists:
        bounds = artist.get_window_extent(renderer)
        assert box_bounds.contains(bounds.x0, bounds.y0) and box_bounds.contains(bounds.x1, bounds.y1), "Prompt exceeds block 2"
    (OUTPUT / "paper_prompt_sst2_verbatim.txt").write_text(prompt)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT/f"paper_prompt_resampling.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
