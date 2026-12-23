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
START, END = "<!-- results:start -->\n", "<!-- results:end -->"
HEADER = [
    "Scene", "Preset", "Test size", "PSNR (dB)", "SSIM", "LPIPS (VGG)", "Gaussians",
    "Training", "Peak memory", "`.ply`", "GPU", "Commit",
]  # fmt: skip


def make_table() -> str:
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
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


def main() -> None:
    current = README.read_text(encoding="utf-8")
    before, rest = current.split(START)
    _, after = rest.split(END)
    updated = before + START + make_table() + END + after
    if "--check" not in sys.argv[1:]:
        README.write_text(updated, encoding="utf-8", newline="\n")
    elif updated != current:
        raise SystemExit("benchmarks/README.md is out of date: run benchmarks/make_tables.py")


if __name__ == "__main__":
    main()
