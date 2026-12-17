"""Lecture de la webcam dans un thread séparé : on garde toujours la dernière image."""

import threading
import time

import cv2


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30, mirror: bool = True):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la caméra /dev/video{index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.mirror = mirror
        self._frame = None
        self._seq = 0
        self._cond = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq: int, timeout: float = 1.0):
        """Attend une image plus récente que last_seq. Retourne (seq, frame) ou (last_seq, None)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > last_seq or not self._running, timeout)
            if self._seq > last_seq:
                return self._seq, self._frame
            return last_seq, None

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()
