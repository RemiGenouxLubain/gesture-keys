"""Détection des 21 points de la main avec MediaPipe Hand Landmarker."""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def ensure_model(path: str) -> str:
    """Télécharge le modèle MediaPipe au premier lancement s'il est absent."""
    dest = Path(path)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Téléchargement du modèle de main vers {dest}…", flush=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(dest)
    return str(dest)


class HandDetector:
    def __init__(self, model_path: str, min_confidence: float = 0.6):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def detect(self, frame_bgr):
        """Retourne (points (21, 3), "Right"/"Left") ou (None, None).

        x est multiplié par largeur/hauteur pour que les distances soient
        isotropes : toutes les mesures sont en « hauteurs d'image ».
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)  # doit être strictement croissant
        self._last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None, None
        pts = np.array([[p.x * w / h, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        # MediaPipe suppose une image en miroir (selfie) pour déterminer la main
        handedness = result.handedness[0][0].category_name if result.handedness else None
        return pts, handedness

    def close(self):
        self.landmarker.close()
