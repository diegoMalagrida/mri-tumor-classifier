import random
from pathlib import Path
from PIL import Image

# ====== CONFIG ======
SRC_DIR = Path("dataset") / "Training" / "notumor"
DST_DIR = Path("dataset") / "Training" / "notumor_512"

N_SELECT = 500
SEED = 42

TARGET_W = 512
TARGET_H = 512

# Recommended: keep aspect ratio + pad to 512x512
KEEP_ASPECT_AND_PAD = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Small-image cutoff (avoid very tiny sources unless needed)
MIN_SIDE_OK = 256
# ====================


def letterbox_to_target(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size

    scale = min(TARGET_W / w, TARGET_H / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = img.resize((new_w, new_h), Image.BICUBIC)

    canvas = Image.new("RGB", (TARGET_W, TARGET_H), (0, 0, 0))
    left = (TARGET_W - new_w) // 2
    top = (TARGET_H - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


def resize_to_target(img: Image.Image) -> Image.Image:
    return img.convert("RGB").resize((TARGET_W, TARGET_H), Image.BICUBIC)


def get_size(path: Path):
    try:
        with Image.open(path) as im:
            return im.size  # (w, h)
    except Exception:
        return None, None


def main():
    random.seed(SEED)

    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Source folder not found: {SRC_DIR}")

    DST_DIR.mkdir(parents=True, exist_ok=True)

    files = [
        p for p in SRC_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]

    if not files:
        raise RuntimeError(f"No images found in: {SRC_DIR}")

    big = []     # w>=512 and h>=512 (best)
    mid = []     # one side >=512, other <512 (usable)
    small = []   # both <512 (last resort)
    bad = 0

    for p in files:
        w, h = get_size(p)
        if w is None:
            bad += 1
            continue

        if w >= TARGET_W and h >= TARGET_H:
            big.append(p)
        elif (w >= TARGET_W) or (h >= TARGET_H):
            mid.append(p)
        else:
            small.append(p)

    # Within "small", prefer those not extremely tiny
    small_ok = []
    small_tiny = []
    for p in small:
        w, h = get_size(p)
        if min(w, h) >= MIN_SIDE_OK:
            small_ok.append(p)
        else:
            small_tiny.append(p)

    # Shuffle for randomness inside each bucket
    random.shuffle(big)
    random.shuffle(mid)
    random.shuffle(small_ok)
    random.shuffle(small_tiny)

    chosen = []
    for bucket in (big, mid, small_ok, small_tiny):
        need = N_SELECT - len(chosen)
        if need <= 0:
            break
        chosen.extend(bucket[:need])

    if len(chosen) < N_SELECT:
        print(f"[WARN] Only {len(chosen)} images could be selected (requested {N_SELECT}).")

    # Export chosen
    ok = 0
    fail = 0
    for p in chosen:
        out_path = DST_DIR / (p.stem + ".jpg")
        try:
            with Image.open(p) as im:
                if KEEP_ASPECT_AND_PAD:
                    out = letterbox_to_target(im)
                else:
                    out = resize_to_target(im)

                out.save(out_path, format="JPEG", quality=95, optimize=True)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"[FAIL] {p.name}: {e}")

    print(f"Input:  {SRC_DIR}")
    print(f"Output: {DST_DIR}")
    print(f"Requested: {N_SELECT}")
    print(f"Selected:  {len(chosen)}")
    print(f"Buckets: big={len(big)}, mid={len(mid)}, small_ok={len(small_ok)}, small_tiny={len(small_tiny)}, unreadable={bad}")
    print(f"Mode: {'PAD(letterbox)' if KEEP_ASPECT_AND_PAD else 'RESIZE'}")
    print(f"Saved: ok={ok}, fail={fail}")


if __name__ == "__main__":
    main()
