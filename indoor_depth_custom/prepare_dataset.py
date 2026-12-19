"""Reproduce the curated public-photo dataset (download only missing images)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
HEADERS = {"User-Agent": "IndoorDepthEval/1.0 (academic image curation; public Wikimedia files)"}
FIELDS = [
    "id", "category", "file", "title", "author", "license", "license_url",
    "source_url", "image_url", "provider", "source_size_note", "pageid", "date", "width", "height", "size",
    "sha1", "source_sha256", "oriented_width", "oriented_height", "crop_left",
    "crop_top", "crop_width", "crop_height", "output_width", "output_height",
    "output_sha256", "status",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_png(path: Path) -> str:
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        if (img.format, img.mode, img.size) != ("PNG", "RGB", (640, 480)):
            raise ValueError(f"{path}: expected RGB PNG 640x480")
    return sha256(data)


def prepare(row: dict) -> None:
    target = ROOT / row["file"]
    if target.exists():
        digest = inspect_png(target)
        if digest != row.get("output_sha256"):
            raise ValueError(f"{target}: missing or mismatched expected checksum; "
                             "move the file aside rather than overwriting it")
        return

    with urlopen(Request(row["image_url"], headers=HEADERS), timeout=60) as response:
        original = response.read(50_000_001)
    if len(original) != row["size"] or hashlib.sha1(original).hexdigest() != row["sha1"]:
        raise ValueError(f"{row['id']}: source bytes differ from recorded metadata")
    with Image.open(io.BytesIO(original)) as raw:
        raw.load()
        if raw.format != "JPEG" or raw.size != (row["width"], row["height"]):
            raise ValueError(f"{row['id']}: invalid JPEG or source dimensions")
        image = ImageOps.exif_transpose(raw).convert("RGB")
    w, h = image.size
    k = min(w // 4, h // 3)
    cw, ch = 4 * k, 3 * k
    if cw < 640 or ch < 480:
        raise ValueError(f"{row['id']}: source would require upsampling")
    left, top = (w - cw) // 2, (h - ch) // 2
    image = image.crop((left, top, left + cw, top + ch)).resize(
        (640, 480), Image.Resampling.BOX
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    image.save(tmp, format="PNG", optimize=True)
    digest = inspect_png(tmp)
    expected = row.get("output_sha256")
    if expected and digest != expected:
        tmp.unlink()
        raise ValueError(f"{row['id']}: generated PNG bytes differ from canonical image; "
                         "use the recorded Pillow version")
    tmp.replace(target)
    row.update(
        source_sha256=sha256(original), oriented_width=w, oriented_height=h,
        crop_left=left, crop_top=top, crop_width=cw, crop_height=ch,
        output_width=640, output_height=480, output_sha256=digest,
    )
    time.sleep(5)


def write_metadata(rows: list[dict]) -> None:
    for row in rows:
        try:
            row["status"] = (
                "verified"
                if row.get("output_sha256") and inspect_png(ROOT / row["file"]) == row["output_sha256"]
                else "missing_or_unverified"
            )
        except (OSError, ValueError):
            row["status"] = "missing_or_unverified"
    (ROOT / "sources.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (ROOT / "SOURCES.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["status"] == "verified"]
    result = {
        "planned": len(rows),
        "verified": len(valid),
        "complete": len(valid) == len(rows),
        "counts": {cat: sum(r["category"] == cat for r in valid)
                   for cat in sorted({r["category"] for r in rows})},
        "files": {r["file"]: r["output_sha256"] for r in valid},
        "missing_or_unverified": [r["id"] for r in rows if r["status"] != "verified"],
    }
    (ROOT / "dataset_status.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    rows = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    try:
        for row in rows:
            try:
                prepare(row)
                print("Verified", row["id"])
            except HTTPError as exc:
                if exc.code == 429:
                    print("Image provider rate limit: stop. Retry-After:", exc.headers.get("Retry-After", "not specified"))
                    break
                print(f"Failed {row['id']}: HTTP {exc.code}")
            except (OSError, ValueError) as exc:
                print(f"Failed {row['id']}: {exc}")
    finally:
        write_metadata(rows)
    status = json.loads((ROOT / "dataset_status.json").read_text(encoding="utf-8"))
    print("Verified images:", status["verified"], "/", status["planned"])
    if not status["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
