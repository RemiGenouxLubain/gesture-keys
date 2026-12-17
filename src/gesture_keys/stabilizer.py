"""Filtrage temporel : poses stables et transitions rapides entre deux poses."""

from dataclasses import dataclass

import numpy as np

from .gestures import fingertip_offset, matches


@dataclass
class PoseEvent:
    gesture: str
    kind: str  # "start" (première validation) ou "repeat"


class PoseStabilizer:
    """Valide un geste seulement s'il est identique sur N images consécutives."""

    def __init__(self, frames: int = 5):
        self.frames = frames
        self._candidate = None
        self._count = 0
        self.stable = None
        self.stable_since = 0.0
        self._last_repeat = 0.0

    def update(self, gesture, now, repeat_interval=None, repeat_delay=0.5) -> PoseEvent | None:
        """repeat_delay : attente avant la première répétition ; repeat_interval : rythme ensuite."""
        if gesture == self._candidate:
            self._count += 1
        else:
            self._candidate = gesture
            self._count = 1

        # Un changement (y compris vers « aucun geste ») doit durer N images pour être pris en compte
        if self._count >= self.frames and gesture != self.stable:
            self.stable = gesture
            self.stable_since = now
            self._last_repeat = now
            if gesture is not None:
                return PoseEvent(gesture, "start")

        if (
            repeat_interval
            and self.stable is not None
            and gesture == self.stable
            and now - self.stable_since >= repeat_delay
            and now - self._last_repeat >= repeat_interval
        ):
            self._last_repeat = now
            return PoseEvent(self.stable, "repeat")
        return None

    def held_for(self, now) -> float:
        return now - self.stable_since if self.stable is not None else 0.0


class TransitionDetector:
    """Détecte un passage rapide d'une pose à une autre (ex. « V » → poing = défiler vers le bas).

    La pose de départ doit être vue `from_frames` images d'affilée, puis la pose
    d'arrivée `to_frames` images d'affilée, au plus `max_s` secondes après la
    dernière image de la pose de départ. On mesure alors la vitesse des bouts des
    doigts de la règle (en tailles de main par seconde) pendant ce passage.
    """

    def __init__(self, rules: list[dict], max_s: float = 0.5, from_frames: int = 3, to_frames: int = 2):
        self.rules = rules
        self.max_s = max_s
        self.from_frames = from_frames
        self.to_frames = to_frames
        self._state = [self._empty() for _ in rules]

    @staticmethod
    def _empty():
        return {"from_count": 0, "ready": False, "last_from": 0.0, "from_tips": None, "to_count": 0}

    def reset(self):
        self._state = [self._empty() for _ in self.rules]

    def update(self, gesture, now, pts=None) -> list[tuple[dict, float]]:
        """Retourne la liste des (règle, vitesse des doigts) déclenchées à cette image."""
        fired = []
        for rule, st in zip(self.rules, self._state):
            fingers = rule.get("fingers", ["index"])
            if matches(gesture, rule["from"]):
                st["from_count"] += 1
                st["to_count"] = 0
                if st["from_count"] >= self.from_frames:
                    st["ready"] = True
                    st["last_from"] = now
                    st["from_tips"] = fingertip_offset(pts, fingers) if pts is not None else None
                continue
            st["from_count"] = 0
            if not st["ready"]:
                continue
            if matches(gesture, rule["to"]):
                st["to_count"] += 1
                if st["to_count"] >= self.to_frames:
                    dt = now - st["last_from"]
                    if dt <= self.max_s:
                        speed = 0.0
                        if pts is not None and st["from_tips"] is not None:
                            dist = float(np.linalg.norm(fingertip_offset(pts, fingers) - st["from_tips"]))
                            speed = dist / max(dt, 1 / 60)
                        fired.append((rule, speed))
                    st.update(ready=False, to_count=0)
            else:
                st["to_count"] = 0  # images intermédiaires floues pendant le mouvement : tolérées
                if now - st["last_from"] > self.max_s:
                    st["ready"] = False
        return fired
