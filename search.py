# search.py 
import os
import pickle
import shutil
import cv2
import numpy as np
from typing import List, Dict, Any, Optional
from PIL import Image
import pillow_heif
from face_engine import FaceEngine

# Enable HEIC support
pillow_heif.register_heif_opener()

# Folders
UPLOADS_DIR = "static/uploads"
RESULTS_DIR = "static/results"
RESULT_CROPS = os.path.join(RESULTS_DIR, "crops")
DB_FILE = "db/faces_db.pkl"

# Allowed file types
ALLOWED = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic")

# Similarity threshold
SIM_THRESHOLD = 0.58  # lower = more recall, higher = more strict

# Ensure results folders exist
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(RESULT_CROPS, exist_ok=True)

def clear_results():
    """Delete all old results before saving new ones"""
    if os.path.exists(RESULTS_DIR):
        for f in os.listdir(RESULTS_DIR):
            path = os.path.join(RESULTS_DIR, f)
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    os.makedirs(RESULT_CROPS, exist_ok=True)
    print("[CLEANUP] Cleared old results")

def read_bgr(path: str) -> Optional[np.ndarray]:
    """Reads image in BGR format, handles HEIC"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".heic":
        try:
            img = Image.open(path).convert("RGB")
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"[HEIC] Failed to load {path}: {e}")
            return None
    return cv2.imread(path)

def _latest_file(folder: str) -> Optional[str]:
    """Get latest uploaded file"""
    files = [os.path.join(folder, f) for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in ALLOWED]
    return max(files, key=os.path.getmtime) if files else None

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity since embeddings are L2-normalized"""
    return float(np.dot(a, b))

def search_latest_selfie() -> List[Dict[str, Any]]:
    # Clear old results first
    clear_results()

    # Load database
    if not os.path.exists(DB_FILE):
        raise FileNotFoundError(f"{DB_FILE} not found. Run build_database.py first.")

    with open(DB_FILE, "rb") as fp:
        db = pickle.load(fp)

    if not db:
        print("[INFO] Database is empty.")
        return []

    # Get latest selfie
    selfie_path = _latest_file(UPLOADS_DIR)
    if not selfie_path:
        print("[ERROR] No selfie in uploads.")
        return []

    print(f"[INFO] Selfie: {selfie_path}")

    # Init engine
    engine = FaceEngine(det_size=(960, 960), use_gpu=True, tta_flip=False)
    print(f"[DEVICE] Search using {engine.device}")

    # Read selfie
    img = read_bgr(selfie_path)
    if img is None:
        print("[ERROR] Failed to read selfie.")
        return []

    faces = engine.detect_and_embed(img)
    if not faces:
        print("[ERROR] No face found in selfie.")
        return []

    # Pick main face
    s_face = engine.pick_primary_face(faces)
    if s_face is None:
        print("[ERROR] Could not pick a primary face from selfie.")
        return []
    s_emb = s_face["embedding"]

    # Compare with DB
    matches = []
    for row in db:
        sim = _cosine_sim(s_emb, row["embedding"])
        if sim >= SIM_THRESHOLD:
            matches.append((sim, row))

    # Sort by similarity
    matches.sort(key=lambda x: x[0], reverse=True)

    # Copy results
    seen_originals = set()
    results = []
    for sim, row in matches:
        orig = row["original_path"]
        crop = row["crop_path"]

        # Copy original once
        if orig not in seen_originals:
            shutil.copy2(orig, RESULTS_DIR)
            seen_originals.add(orig)

        # Copy crop
        shutil.copy2(crop, RESULT_CROPS)

        results.append({
            "original_path": orig,
            "crop_path": crop,
            "similarity": round(sim, 4),
        })

    print(f"[INFO] Matches: {len(results)} (threshold={SIM_THRESHOLD})")
    return results

if __name__ == "__main__":
    search_latest_selfie()
