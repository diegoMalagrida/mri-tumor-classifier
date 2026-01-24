import json
from pathlib import Path

# ====== CONFIG ======
# Carpeta que contiene las subcarpetas (clases)
# Ejemplo: Path("../dataset/Testing")
ROOT_DIR = Path("dataset/Testing")

# Donde guardar el JSON
OUT_JSON = Path("categories.json")

# Extensiones de imagen a incluir
IMG_EXTS = {".jpg", ".jpeg", ".png"}

# Si quieres que el "name" sea el nombre de carpeta "bonito":
#   "glioma" -> "Glioma", "notumor" -> "Notumor"
TITLE_CASE_NAME = True

# Si quieres poner un base_path distinto (por ejemplo "../dataset/Testing/"):
# Déjalo en None para que use ROOT_DIR tal cual.
BASE_PATH_OVERRIDE = None
# ====================


def prettify_name(folder_name: str) -> str:
    if not TITLE_CASE_NAME:
        return folder_name
    # Ajustes simples tipo tu ejemplo (glioma->Glioma, notumor->Notumor)
    return folder_name[:1].upper() + folder_name[1:]


def list_images(folder: Path):
    files = [
        p.name for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]
    # Orden natural simple por nombre (lexicográfico)
    files.sort()
    return files


def main():
    if not ROOT_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta: {ROOT_DIR}")

    if not ROOT_DIR.is_dir():
        raise NotADirectoryError(f"No es una carpeta: {ROOT_DIR}")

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

    print(f"[OK] JSON generado: {OUT_JSON}")
    print(f"     Carpetas detectadas: {len(categories)}")
    total_imgs = sum(len(c["samples"]) for c in categories)
    print(f"     Total imágenes listadas: {total_imgs}")
    print(f"     base_path: {base_path}")


if __name__ == "__main__":
    main()
