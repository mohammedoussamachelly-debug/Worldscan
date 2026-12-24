"""Write the result tables of benchmarks/README.md from the JSON files in results/.

python benchmarks/make_tables.py          # update the README
python benchmarks/make_tables.py --check  # fail if the README is out of date (CI)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FOLDER = Path(__file__).parent
README = FOLDER / "README.md"
HEADER = [
    "Scene", "Preset", "Test size", "PSNR (dB)", "SSIM", "LPIPS (VGG)", "Gaussians",
    "Training", "Peak memory", "`.ply`", "GPU", "Commit",
]  # fmt: skip


VIEWER_HEADER = [
    "Scene", "Gaussians", "Most visible", "Size", "Project (ms)", "Sort (ms)", "Draw (ms)",
    "Total (ms)", "95% of frames under (ms)", "GPU",
]  # fmt: skip


def to_markdown(rows: list[list[str]]) -> str:
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


def reconstruction_table() -> str:
    rows = [HEADER, ["---"] * len(HEADER)]
    for path in sorted((FOLDER / "results").glob("*-colab.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        for preset in ("small", "standard"):
            if preset not in report:
                continue
            train, scores = report[preset]["train"], report[preset]["evaluate"]
            width, height = scores["resolution"]
            rows.append(
                [
                    report["scene"],
                    preset,
                    f"{width}x{height}",
                    f"{scores['psnr']:.2f}",
                    f"{scores['ssim']:.3f}",
                    f"{scores['lpips_vgg']:.3f}",
                    f"{scores['gaussians']:,}",
                    f"{train['training_seconds'] / 60:.1f} min",
                    f"{train['peak_memory_gb']:.2f} GiB",
                    f"{scores['ply_megabytes']:.0f} MB",
                    train["hardware"]["device"],
                    f"`{report['commit']}`",
                ]
            )
    return to_markdown(rows)


def viewer_table() -> str:
    rows = [VIEWER_HEADER, ["---"] * len(VIEWER_HEADER)]
    for path in sorted((FOLDER / "results").glob("*-viewer.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        parts, total = report["median_ms"], report["total_ms"]
        rows.append(
            [
                report["scene"],
                f"{report['gaussians']:,}",
                f"{report['most_visible']:,}",
                "x".join(str(side) for side in report["resolution"]),
                *(f"{parts[name]:.2f}" for name in ("project", "sort", "draw")),
                f"{total['median']:.1f}",
                f"{total['p95']:.1f}",
                report["gpu"],
            ]
        )
    return to_markdown(rows)


SEARCH_HEADER = [
    "Scene", "Method", "Queries", "Right place in the image", "Right object first",
    "Present: found", "Absent: refused",
]  # fmt: skip


def search_table() -> str:
    rows = [SEARCH_HEADER, ["---"] * len(SEARCH_HEADER)]
    for path in sorted((FOLDER / "results").glob("*-search.json"), reverse=True):
        report = json.loads(path.read_text(encoding="utf-8"))
        method = report["index"]["settings"]["method"]
        scene = report["scene"].removesuffix(f"-{method}")
        name = {"regions": "SAM 2 regions", "patches": "CLIP patches (baseline)"}[method]
        for group in ("test", "calibration"):
            cells = []
            for measure in ("localisation", "answers", "present_found", "absent_refused"):
                value = report[group][measure]
                low, high = (round(100 * v) for v in value["interval"])
                cells.append(f"{value['hits']}/{value['total']} ({low}-{high}%)")
            rows.append([scene, name, group, *cells])
    return to_markdown(rows)


COMPRESSION_HEADER = ["Scene", "Version", "Gaussians", "Size", "Smaller", "PSNR (dB)", "SSIM"]


def compression_table(part: str) -> str:
    rows = [COMPRESSION_HEADER, ["---"] * len(COMPRESSION_HEADER)]
    for path in sorted((FOLDER / "results").glob("*-compression.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        original = report["ply_bytes"]
        for row in report[part]:
            label = row["label"]
            if part == "curve":
                label = f"keep {100 * float(label):g}% of the contributions"
            elif part == "loading":
                label = "part of the file"
            rows.append(
                [
                    report["scene"],
                    label,
                    f"{row['gaussians']:,}",
                    f"{row['bytes'] / 1e6:.1f} MB",
                    f"{original / row['bytes']:.1f}x",
                    f"{row['psnr']:.2f}",
                    f"{row['ssim']:.3f}",
                ]
            )
    return to_markdown(rows)


def replace_table(text: str, name: str, table: str) -> str:
    start, end = f"<!-- {name}:start -->\n", f"<!-- {name}:end -->"
    before, rest = text.split(start)
    _, after = rest.split(end)
    return before + start + table + end + after


def main() -> None:
    current = README.read_text(encoding="utf-8")
    updated = replace_table(current, "results", reconstruction_table())
    updated = replace_table(updated, "viewer", viewer_table())
    updated = replace_table(updated, "search", search_table())
    for part in ("curve", "ablation", "loading"):
        updated = replace_table(updated, f"compression-{part}", compression_table(part))
    if "--check" not in sys.argv[1:]:
        README.write_text(updated, encoding="utf-8", newline="\n")
    elif updated != current:
        raise SystemExit("benchmarks/README.md is out of date: run benchmarks/make_tables.py")


if __name__ == "__main__":
    main()
