# build_database.py
import os
import sys
import pickle
import cv2
import numpy as np
from tqdm import tqdm
from PIL import Image
import pillow_heif
from face_engine import FaceEngine
import shutil

# Enable HEIC support
pillow_heif.register_heif_opener()

# Base folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVENT_DIR = os.path.join(BASE_DIR, "static", "event_photos")
CROP_DIR_BASE = os.path.join(BASE_DIR, "static", "face_crops")
DB_DIR = os.path.join(BASE_DIR, "db")

# Allowed file types
ALLOWED = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic")

# Ensure DB folder exists
os.makedirs(DB_DIR, exist_ok=True)


def read_bgr(path: str):
    """Reads image in BGR format, handles HEIC."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".heic":
        try:
            img = Image.open(path).convert("RGB")
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"[HEIC] Failed to load {path}: {e}")
            return None
    return cv2.imread(path)


def process_event(event_name: str, event_folder: str, crop_dir: str, db_file: str, rebuild: bool):
    os.makedirs(crop_dir, exist_ok=True)

    # Handle rebuild mode
    if rebuild:
        if os.path.exists(db_file):
            os.remove(db_file)
        if os.path.exists(crop_dir):
            shutil.rmtree(crop_dir)
        os.makedirs(crop_dir, exist_ok=True)
        db = []
        print(f"[RESET] Cleared DB + crops for '{event_name}'")
    else:
        if os.path.exists(db_file):
            with open(db_file, "rb") as fp:
                db = pickle.load(fp)
            print(f"[LOAD] Existing DB loaded for '{event_name}' with {len(db)} faces")
        else:
            db = []
            print(f"[INIT] New DB created for '{event_name}'")

    # Collect already processed originals
    processed = {row["original_path"] for row in db}

    # Gather all photos in this folder
    all_images = [os.path.join(event_folder, f)
                  for f in os.listdir(event_folder)
                  if os.path.splitext(f)[1].lower() in ALLOWED]

    # Decide what to process
    if rebuild:
        to_process = all_images
    else:
        to_process = [img for img in all_images if img not in processed]

    if not to_process:
        print(f"[INFO] No new photos to process for '{event_name}'")
        return

    print(f"[INFO] Processing {len(to_process)} photos for '{event_name}'")

    engine = FaceEngine(det_size=(960, 960), use_gpu=True, tta_flip=False)
    print(f"[DEVICE] Database builder using {engine.device}")

    added_faces = 0
    for img_path in tqdm(to_process, desc=f"Building DB ({event_name})"):
        img = read_bgr(img_path)
        if img is None:
            print(f"[WARN] Cannot read {img_path}, skipping.")
            continue

        faces = engine.detect_and_embed(img)
        if not faces:
            print(f"[INFO] No faces in {img_path}")
            continue

        stem, _ = os.path.splitext(os.path.basename(img_path))
        for i, f in enumerate(faces):
            crop_name = f"{stem}_face{i}.jpg"
            crop_path = os.path.join(crop_dir, crop_name)
            cv2.imwrite(crop_path, f["aligned"])

            db.append({
                "embedding": f["embedding"].astype("float32"),
                "crop_path": crop_path,
                "original_path": img_path,
                "bbox": f["bbox"],
                "det_score": f["det_score"],
            })
            added_faces += 1

    # Save updated DB
    with open(db_file, "wb") as fp:
        pickle.dump(db, fp)

    print(f"[OK] Database for '{event_name}' updated → {len(db)} faces in {db_file} (added {added_faces})")


def build_all(rebuild: bool = False):
    # Process global photos first
    global_crop_dir = os.path.join(CROP_DIR_BASE, "global")
    global_db_file = os.path.join(DB_DIR, "faces_db.pkl")
    process_event("global", EVENT_DIR, global_crop_dir, global_db_file, rebuild)

    # Process each subfolder as its own event
    for folder in os.listdir(EVENT_DIR):
        folder_path = os.path.join(EVENT_DIR, folder)
        if os.path.isdir(folder_path):
            crop_dir = os.path.join(CROP_DIR_BASE, folder)
            db_file = os.path.join(DB_DIR, f"faces_db_{folder}.pkl")
            process_event(folder, folder_path, crop_dir, db_file, rebuild)


if __name__ == "__main__":
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    rebuild_flag = "--rebuild" in sys.argv

    if not args:
        # Mode 1: build everything (global + subfolders)
        print("[RUN] Building ALL databases (global + subfolders)")
        build_all(rebuild=rebuild_flag)

    elif args[0].lower() == "global":
        # Mode 3: build only global
        print("[RUN] Building GLOBAL database only")
        global_crop_dir = os.path.join(CROP_DIR_BASE, "global")
        global_db_file = os.path.join(DB_DIR, "faces_db.pkl")
        process_event("global", EVENT_DIR, global_crop_dir, global_db_file, rebuild_flag)

    else:
        # Mode 2: build only specific subfolder
        event_name = args[0]
        event_folder = os.path.join(EVENT_DIR, event_name)
        if not os.path.isdir(event_folder):
            print(f"[ERROR] Event folder not found: {event_folder}")
            sys.exit(1)
        print(f"[RUN] Building database for event '{event_name}'")
        crop_dir = os.path.join(CROP_DIR_BASE, event_name)
        db_file = os.path.join(DB_DIR, f"faces_db_{event_name}.pkl")
        process_event(event_name, event_folder, crop_dir, db_file, rebuild_flag)
