# face_engine.py
import cv2
import numpy as np
from typing import List, Dict, Any
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.utils import face_align

def _providers_summary():
    prov = ort.get_available_providers()
    return f"[DEVICE] ONNXRuntime providers available: {prov}"

class FaceEngine:
    """
    Wraps InsightFace (antelopev2) for:
    - Face detection
    - Alignment
    - Embedding extraction
    Logs GPU/CPU status.
    """

    def __init__(self, det_size=(960, 960), use_gpu=True, tta_flip=False):
        print(_providers_summary())

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self.device = "GPU:0" if use_gpu else "CPU"
        self.tta_flip = tta_flip  # currently not used (disabled below)

        # Load full pipeline
        self.app = FaceAnalysis(name="antelopev2", providers=providers)
        self.app.prepare(ctx_id=(0 if use_gpu else -1), det_size=det_size)

        # recognition model handle (for embeddings)
        self.rec = self.app.models.get("recognition", None)

        print(f"[DEVICE] FaceEngine running on {self.device}, det_size={det_size}, tta_flip={self.tta_flip}")

    @staticmethod
    def _align(img_bgr: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
        """Align crop using 5-point landmarks"""
        return face_align.norm_crop(img_bgr, landmark=kps, image_size=size)

    def detect_and_embed(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces and extract embeddings"""
        faces = self.app.get(img_bgr)
        results = []
        for f in faces:
            kps = f.kps
            bbox = f.bbox.astype(int).tolist()
            aligned = self._align(img_bgr, kps, 112)

            # ArcFace normed embedding (already L2-normalized)
            emb = f.normed_embedding.astype("float32")

            # ⚠️ Disabled TTA flip (not compatible with current InsightFace API)
            # Future: implement using (img, face) signature.

            results.append({
                "bbox": bbox,
                "det_score": float(f.det_score),
                "aligned": aligned,
                "embedding": emb,
            })
        return results

    @staticmethod
    def pick_primary_face(faces: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        """Choose largest/highest-confidence face"""
        if not faces:
            return None

        def _area(b):
            x1, y1, x2, y2 = b
            return max(0, x2 - x1) * max(0, y2 - y1)

        return sorted(faces, key=lambda d: (_area(d["bbox"]), d["det_score"]), reverse=True)[0]
