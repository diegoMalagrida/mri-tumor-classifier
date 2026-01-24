import random
import shutil
import struct
from pathlib import Path

# ====== CONFIG ======
DATASET_ROOT = Path("dataset")

SPLIT_NAME = "Testing"
N_PER_CLASS = 100
SEED = 42

# If True -> move files instead of copying
MOVE_FILES = True

# Output dataset folder
OUT_ROOT = Path("testing2")

# Only match common image extensions
IMG_EXTS = {".jpg", ".jpeg", ".png"}

# Required image size
REQ_W = 512
REQ_H = 512

# If True -> only accept images that are REQ_W x REQ_H
# If False -> accept all images regardless of size
SIZE_FILTER = False
# ====================


def copy_or_move(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if MOVE_FILES:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))


def get_png_size(path: Path):
    try:
        with open(path, "rb") as f:
            sig = f.read(8)
            if sig != b"\x89PNG\r\n\x1a\n":
                return None, None

            _chunk_len = f.read(4)
            chunk_type = f.read(4)
            if chunk_type != b"IHDR":
                return None, None

            w = struct.unpack(">I", f.read(4))[0]
            h = struct.unpack(">I", f.read(4))[0]
            return w, h
    except Exception:
        return None, None


def get_jpeg_size(path: Path):
    try:
        with open(path, "rb") as f:
            data = f.read()

        if len(data) < 4 or data[0:2] != b"\xFF\xD8":
            return None, None

        i = 2
        while i < len(data):
            if data[i] != 0xFF:
                i += 1
                continue

            marker = data[i + 1]
            i += 2

            # Markers without length
            if marker in (0xD8, 0xD9):
                continue

            if i + 2 > len(data):
                break

            seg_len = struct.unpack(">H", data[i:i + 2])[0]
            if seg_len < 2:
                break

            # SOF0 or SOF2 => contains size
            if marker in (0xC0, 0xC2):
                if i + 7 > len(data):
                    break

                h = struct.unpack(">H", data[i + 3:i + 5])[0]
                w = struct.unpack(">H", data[i + 5:i + 7])[0]
                return w, h

            i += seg_len

        return None, None

    except Exception:
        return None, None


def get_image_size(path: Path):
    ext = path.suffix.lower()

    if ext == ".png":
        return get_png_size(path)

    if ext in (".jpg", ".jpeg"):
        return get_jpeg_size(path)

    return None, None


def is_required_size(img_path: Path) -> bool:
    if not SIZE_FILTER:
        return True

    w, h = get_image_size(img_path)
    return (w == REQ_W) and (h == REQ_H)


def main():
    random.seed(SEED)

    train_dir = DATASET_ROOT / SPLIT_NAME
    out_dir = OUT_ROOT / SPLIT_NAME

    if not train_dir.exists():
        raise FileNotFoundError(f"Training folder not found: {train_dir}")

    class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
    if not class_dirs:
        raise RuntimeError(f"No class folders found inside: {train_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input:  {train_dir}")
    print(f"Output: {out_dir}")
    print(f"Mode:   {'MOVE' if MOVE_FILES else 'COPY'}")
    print(f"Seed:   {SEED}")
    print(f"Images per class: {N_PER_CLASS}")

    if SIZE_FILTER:
        print(f"Filter size: {REQ_W}x{REQ_H}\n")
    else:
        print(f"Filter size: OFF (all sizes allowed)\n")

    for cdir in sorted(class_dirs, key=lambda p: p.name.lower()):
        all_images = [
            f for f in cdir.iterdir()
            if f.is_file() and f.suffix.lower() in IMG_EXTS
        ]

        valid_images = [f for f in all_images if is_required_size(f)]

        total_all = len(all_images)
        total_valid = len(valid_images)

        if total_valid == 0:
            if SIZE_FILTER:
                print(f"[SKIP] {cdir.name}: 0 valid images ({REQ_W}x{REQ_H}) out of {total_all}")
            else:
                print(f"[SKIP] {cdir.name}: 0 images out of {total_all}")
            continue

        if total_valid < N_PER_CLASS:
            chosen = valid_images
            if SIZE_FILTER:
                print(f"[WARN] {cdir.name}: only {total_valid} valid images ({REQ_W}x{REQ_H}) out of {total_all}")
            else:
                print(f"[WARN] {cdir.name}: only {total_valid} images out of {total_all}")
        else:
            chosen = random.sample(valid_images, N_PER_CLASS)

        target_dir = out_dir / cdir.name
        target_dir.mkdir(parents=True, exist_ok=True)

        for img in chosen:
            copy_or_move(img, target_dir / img.name)

        print(f"[OK] {cdir.name}: {len(chosen)} selected (valid {total_valid} / total {total_all})")

    print("\nDone.")


if __name__ == "__main__":
    main()
