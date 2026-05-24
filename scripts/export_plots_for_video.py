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


def _export_tree(src_dir: Path, dst_dir: Path) -> int:
    count = 0
    if not src_dir.exists():
        return count
    for png in src_dir.glob("*.png"):
        export_vertical(png, dst_dir / png.name, caption=png.stem.replace("_", " "))
        count += 1
    return count


def main() -> None:
    n_train = _export_tree(
        ROOT / "outputs" / "training",
        ROOT / "outputs" / "video_vertical" / "training",
    )
    n_fight = 0
    fight_root = ROOT / "outputs" / "fight_reports"
    if fight_root.exists():
        for report_dir in fight_root.iterdir():
            if not report_dir.is_dir():
                continue
            n_fight += _export_tree(
                report_dir,
                ROOT / "outputs" / "video_vertical" / "fights" / report_dir.name,
            )
    if n_train + n_fight == 0:
        print("No PNGs found. Run train_model.py and/or generate fight reports in Streamlit.")
        return
    print(f"Exported {n_train} training + {n_fight} fight plot(s) to outputs/video_vertical/")


if __name__ == "__main__":
    main()
