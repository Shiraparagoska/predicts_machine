"""Resize training/fight plots to 1080x1920 for vertical video."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGET = (1080, 1920)


def export_vertical(src: Path, dst: Path, caption: str = "") -> None:
    img = Image.open(src).convert("RGB")
    img.thumbnail((TARGET[0] - 80, TARGET[1] - 280), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", TARGET, (18, 18, 24))
    x = (TARGET[0] - img.width) // 2
    y = 200 + (TARGET[1] - 280 - img.height) // 2
    canvas.paste(img, (x, y))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default()
    draw.text((40, 60), caption, fill=(240, 240, 240), font=font)
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst)


def main() -> None:
    src_dir = ROOT / "outputs" / "training"
    dst_dir = ROOT / "outputs" / "video_vertical" / "training"
    if not src_dir.exists():
        print(f"No plots in {src_dir}. Run train_model.py first.")
        return
    for png in src_dir.glob("*.png"):
        export_vertical(png, dst_dir / png.name, caption=png.stem.replace("_", " "))
    print(f"Exported to {dst_dir}")


if __name__ == "__main__":
    main()
