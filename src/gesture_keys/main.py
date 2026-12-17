"""Boucle principale : caméra → main → geste → touches / molette virtuelles."""

import argparse
import os

# Réduit les logs verbeux de MediaPipe / LiteRT (à définir avant leur import)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import signal
import sys
import time
from pathlib import Path

import cv2
import yaml

from .capture import Camera
from .detector import HandDetector
from . import gestures as gesture_rules
from .gestures import classify
from .stabilizer import PoseStabilizer, TransitionDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


class DryRunDevices:
    """Affiche les actions au lieu de les envoyer (pas besoin d'accès à /dev/uinput)."""

    def press(self, combo):
        pass

    def key_down(self, combo):
        pass

    def key_up(self, combo):
        pass

    def scroll(self, hires):
        pass

    def close(self):
        pass


def load_config(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    model = Path(cfg.get("model", "models/hand_landmarker.task"))
    if not model.is_absolute():
        model = (path.parent / model).resolve()
    cfg["model"] = str(model)
    return cfg


def all_combos(cfg) -> list[str]:
    combos = [g["keys"] for g in cfg.get("gestures", {}).values()]
    combos += [g["hold"] for g in cfg.get("gestures", {}).values() if g.get("hold")]
    combos += [t["keys"] for t in cfg.get("transitions", []) if t.get("keys")]
    return combos


def scroll_notches(speed: float, cfg: dict) -> float:
    """Nombre de crans proportionnel à la vitesse des doigts (tailles de main / seconde)."""
    notches = speed * cfg.get("gain", 0.6)
    return min(max(notches, cfg.get("min_notches", 1)), cfg.get("max_notches", 15))


def draw(frame, pts, label, armed, fps):
    h = frame.shape[0]
    if pts is not None:
        xy = [(int(p[0] * h), int(p[1] * h)) for p in pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (0, 200, 0), 2)
        for p in xy:
            cv2.circle(frame, p, 3, (0, 0, 255), -1)
    color = (0, 200, 0) if armed else (0, 0, 220)
    cv2.putText(frame, "ACTIF" if armed else "EN PAUSE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, label or "-", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"{fps:.0f} fps", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if gesture_rules.THUMB_DEBUG:
        cv2.putText(frame, gesture_rules.THUMB_DEBUG, (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Contrôle clavier/molette par gestes de la main")
    parser.add_argument("-c", "--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("-p", "--preview", action="store_true", help="affiche la caméra et le geste reconnu")
    parser.add_argument("-n", "--dry-run", action="store_true", help="n'envoie aucune touche, affiche seulement")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    gestures_cfg = cfg.get("gestures", {})
    toggle_gesture = cfg.get("toggle_gesture", "open_palm")
    scroll_cfg = cfg.get("scroll", {})

    # Seuils de reconnaissance surchargés depuis config.yaml (section « thresholds »)
    for name, value in (cfg.get("thresholds") or {}).items():
        if not hasattr(gesture_rules, name.upper()):
            sys.exit(f"Seuil inconnu dans config.yaml : {name}")
        setattr(gesture_rules, name.upper(), value if isinstance(value, str) else float(value))
    toggle_hold = cfg.get("toggle_hold_s", 1.2)

    if args.dry_run:
        devices = DryRunDevices()
    else:
        from evdev.uinput import UInputError

        from .device import VirtualDevices

        try:
            devices = VirtualDevices(all_combos(cfg))
        except (PermissionError, UInputError):
            sys.exit(
                "Accès refusé à /dev/uinput. Installe la règle udev (voir README, section Installation)\n"
                "ou lance avec --dry-run pour tester la détection."
            )

    cam_cfg = cfg.get("camera", {})
    camera = Camera(
        cam_cfg.get("index", 0), cam_cfg.get("width", 640), cam_cfg.get("height", 480),
        cam_cfg.get("fps", 30), cam_cfg.get("mirror", True),
    )
    detector = HandDetector(cfg["model"], cfg.get("min_confidence", 0.6))
    stab = PoseStabilizer(cfg.get("stability_frames", 5))
    transitions = TransitionDetector(cfg.get("transitions", []), cfg.get("transitions_max_s", 0.5))

    state = {"armed": cfg.get("start_armed", True), "running": True}

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def toggle(*_):
        state["armed"] = not state["armed"]
        log("ACTIF" if state["armed"] else "EN PAUSE")

    def stop(*_):
        state["running"] = False

    signal.signal(signal.SIGUSR1, toggle)  # pkill -USR1 -f gesture-keys
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def act(combo, why):
        log(f"{why} → {combo}" + (" (dry-run)" if args.dry_run else ""))
        if state["armed"]:
            devices.press(combo)

    log(f"Démarré ({'ACTIF' if state['armed'] else 'EN PAUSE'}). "
        f"Maintiens « {toggle_gesture} » {toggle_hold}s pour basculer. Ctrl+C pour quitter.")

    # Touche maintenue pendant un geste (ex. Alt pour Alt+Tab) : (geste, touche)
    held = {"gesture": None, "key": None}

    def release_held():
        if held["key"]:
            devices.key_up(held["key"])
            log(f"{held['gesture']} terminé → relâche {held['key']}")
        held.update(gesture=None, key=None)

    seq = 0
    toggled_this_hold = False
    fps, t_prev = 0.0, time.monotonic()
    try:
        while state["running"]:
            seq, frame = camera.read(seq)
            if frame is None:
                continue
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now

            pts, handedness = detector.detect(frame)
            gesture = classify(pts, handedness)

            if pts is None:
                transitions.reset()
            fired = transitions.update(gesture, now, pts)

            g_cfg = gestures_cfg.get(stab.stable, {}) if stab.stable else {}
            event = stab.update(gesture, now, g_cfg.get("repeat"), g_cfg.get("repeat_delay", 0.5))

            # Bascule actif / pause (toujours disponible, même en pause)
            if stab.stable == toggle_gesture:
                if not toggled_this_hold and stab.held_for(now) >= toggle_hold:
                    toggled_this_hold = True
                    toggle()
            else:
                toggled_this_hold = False

            # Fin du geste (ou pause) : on relâche la touche maintenue, ce qui valide le choix
            if held["key"] and (stab.stable != held["gesture"] or not state["armed"]):
                release_held()

            if state["armed"]:
                if event and event.gesture in gestures_cfg:
                    g = gestures_cfg[event.gesture]
                    if event.kind == "start" and g.get("hold"):
                        devices.key_down(g["hold"])
                        held.update(gesture=event.gesture, key=g["hold"])
                    act(g["keys"], event.gesture + (f" (+{g['hold']} maintenu)" if g.get("hold") else ""))

                for rule, speed in fired:
                    why = f"{rule['from']} → {rule['to']}"
                    if rule.get("scroll") in ("up", "down"):
                        if speed < scroll_cfg.get("min_speed", 1.5):
                            continue  # doigts quasi immobiles : bruit de détection, pas un vrai geste
                        notches = scroll_notches(speed, scroll_cfg)
                        sign = 1 if rule["scroll"] == "up" else -1
                        log(f"{why} : vitesse {speed:.1f} → défilement {sign * notches:+.1f} crans"
                            + (" (dry-run)" if args.dry_run else ""))
                        devices.scroll(int(round(sign * notches * 120)))
                    if rule.get("keys"):
                        act(rule["keys"], why)

            if args.preview:
                label = f"{handedness or ''} {gesture or ''}"
                if stab.stable:
                    label += f"  [{stab.stable}]"
                draw(frame, pts, label, state["armed"], fps)
                cv2.imshow("gesture-keys", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        release_held()
        camera.close()
        detector.close()
        devices.close()
        if args.preview:
            cv2.destroyAllWindows()
        log("Arrêté.")


if __name__ == "__main__":
    main()
