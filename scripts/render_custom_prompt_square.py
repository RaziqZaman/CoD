#!/usr/bin/env python3
"""Render an exact saved custom prompt and its eight strategy alternatives."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diverse_cod.generate import STRATEGIES, PROMPT_VERSION, build_prompt

SOURCE = ROOT / "results/phi10_no_cola_20261204/analysis/representation_slides_starbucks_flip/example.json"
OUT = ROOT / "results/phi10_no_cola_20261204/analysis/custom_prompt"
NAVY, BLUE, MUTED = "#173047", "#4472c4", "#617487"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(SOURCE.read_text())
    settings = data["prompt_manifests"]["strategy"][0]["settings"]
    assert settings["prompt_version"] == PROMPT_VERSION
    messages_by_strategy = {}
    serialized = {}
    counts = Counter()
    for candidate in data["candidates"]["strategy"]:
        meta = candidate["generation_metadata"]
        name = meta["strategy"]
        messages = build_prompt(data["anchor"], name,
                                label_names=settings["label_names"],
                                task_description=settings["task_description"],
                                prompt_version=settings["prompt_version"])
        expected = (f"<|system|>\n{messages[0]['content']}<|end|>\n"
                    f"<|user|>\n{messages[1]['content']}<|end|>\n<|assistant|>\n")
        assert meta["prompt"] == expected
        assert not meta["input_truncated"]
        messages_by_strategy[name] = messages
        serialized[name] = expected
        counts[name] += 1
    assert counts == Counter({name: 2 for name in STRATEGIES})
    messages = messages_by_strategy["lexical"]
    highlight = STRATEGIES["lexical"]
    assert messages[1]["content"].count(highlight) == 1

    fig = plt.figure(figsize=(10, 10), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 10), ylim=(10, 0))
    ax.axis("off")
    tracked = []

    def text(x, y, value, size=12, color=NAVY, weight="normal", **kwargs):
        artist = ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                         va="top", ha="left", linespacing=1.25, **kwargs)
        tracked.append(artist)
        return artist

    def panel(x, y, width, height, edge="#D6E1F2", linewidth=.7):
        patch = FancyBboxPatch((x, y), width, height,
                              boxstyle="round,pad=0.025,rounding_size=0.07",
                              facecolor="#EDF3FA", edgecolor=edge, linewidth=linewidth,
                              zorder=-1)
        ax.add_patch(patch)
        return patch

    text(.43, .23, "Verbatim Yelp example · lexical strategy shown in blue", 11, color=MUTED)
    font = FontProperties(family="DejaVu Sans Mono", size=10.8)
    font_bold = FontProperties(family="DejaVu Sans Mono", size=10.8, weight="bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    wrapper = textwrap.TextWrapper(width=95, replace_whitespace=False,
                                  drop_whitespace=False, break_long_words=False,
                                  break_on_hyphens=False)
    highlighted_parts = []
    prompt_artists = []

    def verbatim(x, y, value, emphasized=None):
        start = value.index(emphasized) if emphasized else -1
        end = start+len(emphasized) if emphasized else -1
        offset = 0
        for paragraph in value.split("\n"):
            if not paragraph:
                y += .13
            for line in wrapper.wrap(paragraph):
                cuts = sorted({0, len(line), max(0, min(len(line), start-offset)),
                               max(0, min(len(line), end-offset))})
                for left, right in zip(cuts[:-1], cuts[1:]):
                    piece = line[left:right]
                    active = start <= offset+left < end
                    if active:
                        highlighted_parts.append(piece)
                    advance = renderer.get_text_width_height_descent(line[:left], font, False)[0]/fig.dpi
                    artist = text(x+advance, y, piece, size=10.8, color=BLUE if active else NAVY,
                                  weight="bold" if active else "normal",
                                  fontproperties=font_bold if active else font)
                    prompt_artists.append(artist)
                offset += len(line)
                y += .215
            offset += 1  # Original paragraph delimiter, not a display-only wrap.
        return y

    text(.58, .71, "SYSTEM", 9.5, color=MUTED, weight="bold")
    y = verbatim(.58, .97, messages[0]["content"])
    text(.58, y+.14, "USER", 9.5, color=MUTED, weight="bold")
    bottom = verbatim(.58, y+.40, messages[1]["content"], highlight)
    assert "".join(highlighted_parts) == highlight
    prompt_box = panel(.40, .58, 9.20, bottom-.58+.13)

    heading_y = bottom+.43
    text(.43, heading_y, "Edit strategies", 16, weight="bold")
    text(2.65, heading_y+.035, "One exact instruction is inserted per query", 11, color=MUTED)
    grid_top = heading_y+.48
    gap = .12
    card_height = (9.72-grid_top-3*gap)/4
    assert card_height >= .90, card_height
    cards = []
    for i, (name, instruction) in enumerate(STRATEGIES.items()):
        x = .43+(i % 2)*4.72
        y = grid_top+(i // 2)*(card_height+gap)
        patch = panel(x, y, 4.42, card_height,
                      edge=BLUE if name == "lexical" else "#D6E1F2",
                      linewidth=1.5 if name == "lexical" else .7)
        text(x+.15, y+.12, f"{i+1:02}  {name.upper()}", 10.5, color=BLUE, weight="bold")
        lines = textwrap.wrap(instruction, width=40, break_long_words=False, break_on_hyphens=False)
        assert " ".join(lines) == instruction
        artist = text(x+.15, y+.37, "\n".join(lines), 12.2, weight="bold")
        cards.append((patch, artist))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in prompt_artists:
        bounds = artist.get_window_extent(renderer)
        box = prompt_box.get_window_extent(renderer)
        assert box.contains(bounds.x0, bounds.y0) and box.contains(bounds.x1, bounds.y1), (artist.get_text(), bounds.bounds, box.bounds)
    for patch, artist in cards:
        bounds = artist.get_window_extent(renderer)
        box = patch.get_window_extent(renderer)
        assert box.contains(bounds.x0, bounds.y0) and box.contains(bounds.x1, bounds.y1), (artist.get_text(), bounds.bounds, box.bounds)
    for artist in tracked:
        bounds = artist.get_window_extent(renderer)
        assert bounds.x0 >= 0 and bounds.y0 >= 0 and bounds.x1 <= fig.bbox.x1 and bounds.y1 <= fig.bbox.y1
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT/f"custom_prompt_square.{extension}", dpi=200, facecolor="white")
    plt.close(fig)

    (OUT/"custom_prompt_lexical_verbatim.txt").write_text(serialized["lexical"])
    (OUT/"custom_prompt_messages.json").write_text(json.dumps(messages_by_strategy, indent=2, ensure_ascii=False)+"\n")
    (OUT/"strategy_instructions.json").write_text(json.dumps(STRATEGIES, indent=2)+"\n")
    validation = {
        "example_path": str(SOURCE.relative_to(ROOT)),
        "example_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "prompt_version": PROMPT_VERSION,
        "strategy_counts": dict(counts),
        "all_16_cached_prompts_match_source_and_phi_wrapper": True,
        "all_16_inputs_untruncated": True,
        "displayed_prompt": "Exact system/user message content of the lexical query; role labels replace the Phi control tokens.",
        "strategies": "All eight instructions are exact alternatives. Exactly one is inserted in each prompt.",
        "highlight_verbatim": highlight,
        "all_text_bounds_verified": True,
        "custom_prompt_heading_removed": True,
        "bottom_footnotes_removed": True,
        "image_dimensions": [2000, 2000],
    }
    validation["artifact_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in OUT.iterdir() if p.suffix in {".png", ".svg", ".pdf", ".txt"}}
    (OUT/"validation.json").write_text(json.dumps(validation, indent=2)+"\n")
    print(OUT)


if __name__ == "__main__":
    main()
