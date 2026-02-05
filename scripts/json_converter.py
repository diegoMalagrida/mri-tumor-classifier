import json
from pathlib import Path

# ====== CONFIG ======
ROOT_DIR = Path("dataset/Testing")

# Where to save the JSON
OUT_JSON = Path("categories.json")

# Image extensions to include
IMG_EXTS = {".jpg", ".jpeg", ".png"}

#   "glioma" -> "Glioma", "notumor" -> "Notumor"
TITLE_CASE_NAME = True

# Leave as None to use ROOT_DIR as-is.
BASE_PATH_OVERRIDE = None
# ====================


def prettify_name(folder_name: str) -> str:
    if not TITLE_CASE_NAME:
        return folder_name
    # (glioma->Glioma, notumor->Notumor)
    return folder_name[:1].upper() + folder_name[1:]


def list_images(folder: Path):
    files = [
        p.name for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]
    # Simple natural ordering by name (lexicographic)
    files.sort()
    return files


def main():
    if not ROOT_DIR.exists():
        raise FileNotFoundError(f"Folder does not exist: {ROOT_DIR}")

    if not ROOT_DIR.is_dir():
        raise NotADirectoryError(f"Not a folder: {ROOT_DIR}")

    class_dirs = [d for d in ROOT_DIR.iterdir() if d.is_dir()]
    class_dirs.sort(key=lambda p: p.name.lower())

    categories = []
    for cdir in class_dirs:
        samples = list_images(cdir)
        categories.append({
            "samples": samples,
            "name": prettify_name(cdir.name),
            "folder": cdir.name
        })

    base_path = BASE_PATH_OVERRIDE if BASE_PATH_OVERRIDE is not None else (str(ROOT_DIR.as_posix()) + "/")
    if not base_path.endswith("/"):
        base_path += "/"

    data = {
        "categories": categories,
        "base_path": base_path
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print(f"[OK] JSON generated: {OUT_JSON}")
    print(f"     Folders detected: {len(categories)}")
    total_imgs = sum(len(c["samples"]) for c in categories)
    print(f"     Total images listed: {total_imgs}")
    print(f"     base_path: {base_path}")


if __name__ == "__main__":
    main()
