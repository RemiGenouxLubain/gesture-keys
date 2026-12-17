"""Tests de la classification sur des mains synthétiques (main droite, paume face caméra)."""

import numpy as np

from gesture_keys.gestures import classify
from gesture_keys.stabilizer import PoseStabilizer, TransitionDetector

# Bases des doigts (MCP) et directions ; y vers le bas
BASES = {"index": (0.45, 0.55), "middle": (0.50, 0.53), "ring": (0.55, 0.55), "pinky": (0.60, 0.58)}
IDX = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def hand(extended=(), thumb="out"):
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = (0.52, 0.80, 0)
    for name, (bx, by) in BASES.items():
        mcp, pip, dip, tip = IDX[name]
        pts[mcp] = (bx, by, 0)
        if name in extended:
            pts[pip], pts[dip], pts[tip] = (bx, by - 0.08, 0), (bx, by - 0.13, 0), (bx, by - 0.17, 0)
        else:  # replié vers la paume
            pts[pip], pts[dip], pts[tip] = (bx, by - 0.05, 0), (bx, by - 0.01, 0), (bx, by + 0.04, 0)
    pts[1], pts[2] = (0.45, 0.74, 0), (0.40, 0.68, 0)
    if thumb == "out":
        pts[3], pts[4] = (0.34, 0.62, 0), (0.29, 0.57, 0)
    elif thumb == "up":
        pts[3], pts[4] = (0.39, 0.55, 0), (0.39, 0.42, 0)
    elif thumb == "down":
        pts[2], pts[3], pts[4] = (0.40, 0.66, 0), (0.39, 0.76, 0), (0.39, 0.86, 0)
    elif thumb == "in":
        pts[3], pts[4] = (0.44, 0.62, 0), (0.48, 0.60, 0)
    return pts


ALL = ("index", "middle", "ring", "pinky")


def test_open_palm():
    assert classify(hand(ALL, "out")) == "open_palm"


def test_fist():
    assert classify(hand((), "in")) == "fist"


def thumbs_up_right():
    """Main droite, image en miroir : poing fermé, pouce vertical, doigts repliés à gauche du pouce."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = (0.52, 0.80, 0)
    pts[1], pts[2], pts[3], pts[4] = (0.52, 0.70, 0), (0.53, 0.60, 0), (0.53, 0.48, 0), (0.53, 0.40, 0)
    for k, y in enumerate((0.55, 0.60, 0.65, 0.70)):
        mcp = 5 + 4 * k
        pts[mcp], pts[mcp + 1], pts[mcp + 2], pts[mcp + 3] = (0.45, y, 0), (0.40, y, 0), (0.42, y + 0.01, 0), (0.46, y + 0.01, 0)
    return pts


def rotate(pts, deg, center=(0.5, 0.6)):
    a = np.radians(deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    out = pts.copy()
    out[:, :2] = (pts[:, :2] - center) @ r.T + center
    return out


def mirror(pts):
    out = pts.copy()
    out[:, 0] = 1.0 - out[:, 0]
    return out


def test_thumbs_up_down_whole_hand():
    assert classify(thumbs_up_right(), "Right") == "thumbs_up"
    assert classify(rotate(thumbs_up_right(), 180), "Right") == "thumbs_down"


def test_left_hand_is_mirrored():
    assert classify(mirror(thumbs_up_right()), "Left") == "thumbs_up"
    assert classify(rotate(mirror(thumbs_up_right()), 180), "Left") == "thumbs_down"


def test_fingers_on_wrong_side():
    # Pouce levé : côté non vérifié par défaut (thumb_up_side_fraction = 0)
    assert classify(mirror(thumbs_up_right()), "Right") == "thumbs_up"
    # Pouce baissé : côté toujours vérifié
    assert classify(rotate(thumbs_up_right(), 180), "Left") != "thumbs_down"


def test_thumb_not_above_whole_hand():
    pts = thumbs_up_right()
    pts[3], pts[4] = (0.60, 0.62, 0), (0.62, 0.60, 0)  # pouce sorti mais pas au-dessus des doigts
    assert classify(pts, "Right") != "thumbs_up"


def test_v_sign():
    assert classify(hand(("index", "middle"), "in")) == "v_sign"


def test_pinch_index():
    pts = hand(("middle", "ring", "pinky"), "out")
    pts[8] = (0.30, 0.58, 0)
    pts[4] = (0.31, 0.57, 0)
    assert classify(pts) == "pinch_index"


def test_pinch_middle():
    pts = hand(("index", "ring", "pinky"), "out")
    pts[12] = (0.30, 0.58, 0)
    pts[4] = (0.31, 0.57, 0)
    assert classify(pts) == "pinch_middle"


def test_stabilizer_fires_once_then_repeats():
    s = PoseStabilizer(frames=3)
    events = [s.update("thumbs_up", t / 30, repeat_interval=0.2) for t in range(60)]
    kinds = [ev.kind for ev in events if ev]
    assert kinds[0] == "start" and kinds.count("start") == 1 and "repeat" in kinds


def test_finger_poses():
    assert classify(hand(("index",), "in")) == "index_up"
    assert classify(hand(("pinky",), "in")) == "pinky_up"
    assert classify(hand(("index", "pinky"), "out")) == "index_pinky_up"


def half_open():
    """Doigts levés mais pliés aux phalanges (main à demi ouverte)."""
    pts = hand(ALL, "out")
    for name, (bx, by) in BASES.items():
        mcp, pip, dip, tip = IDX[name]
        pts[pip], pts[dip], pts[tip] = (bx, by - 0.08, 0), (bx + 0.03, by - 0.12, 0), (bx + 0.07, by - 0.13, 0)
    return pts


def test_half_open_is_not_open_palm():
    assert classify(half_open()) != "open_palm"


def test_tilted_thumb_is_not_thumbs_up():
    assert classify(rotate(thumbs_up_right(), 50), "Right") != "thumbs_up"


def test_repeat_delay_then_rhythm():
    s = PoseStabilizer(frames=1)
    times = [ev and t for t in [i / 100 for i in range(200)] if (ev := s.update("pinky_up", t, 0.3, 0.7))]
    assert times[0] == 0.0 and abs(times[1] - 0.7) < 0.02 and abs(times[2] - 1.0) < 0.02


RULES = [
    {"from": "v_sign", "to": "closed", "scroll": "down", "fingers": ["index", "middle"]},
    {"from": "closed", "to": "index_up", "scroll": "up", "fingers": ["index"]},
]


def run(seq, fps=30):
    det = TransitionDetector(RULES, max_s=0.5)
    fired = []
    for i, g in enumerate(seq):
        fired += [r["scroll"] for r, _ in det.update(g, i / fps)]
    return fired


def test_two_fingers_down_scrolls_down():
    assert run(["v_sign"] * 5 + [None, None] + ["fist"] * 3) == ["down"]


def test_thumb_out_still_counts_as_closed():
    assert run(["v_sign"] * 5 + ["thumbs_up"] * 3) == ["down"]


def test_index_up_scrolls_up_once():
    seq = ["fist"] * 5 + ["index_up"] * 10 + ["fist"] * 5 + ["index_up"] * 3
    assert run(seq) == ["up", "up"]


def test_slow_transition_ignored():
    assert run(["v_sign"] * 5 + [None] * 30 + ["fist"] * 3) == []


def test_raising_two_fingers_does_nothing():
    assert run(["fist"] * 5 + ["v_sign"] * 10) == []


def speed_of(gap_frames):
    det = TransitionDetector(RULES[:1], max_s=0.5)
    v, f = hand(("index", "middle"), "in"), hand((), "in")
    for i in range(5):
        det.update("v_sign", i / 30, v)
    out = []
    for j in range(gap_frames):
        out += det.update(None, (5 + j) / 30, None)
    for k in range(3):
        out += det.update("fist", (5 + gap_frames + k) / 30, f)
    return out[0][1]


def test_faster_fold_scrolls_more():
    from gesture_keys.main import scroll_notches
    fast, slow = speed_of(1), speed_of(9)
    assert fast > slow > 0
    assert scroll_notches(fast, {}) > scroll_notches(slow, {})


def test_four_thumb_folded():
    assert classify(hand(ALL, "in")) == "four"


def test_four_needs_thumb_near_palm():
    pts = hand(ALL, "in")
    pts[3], pts[4] = (0.40, 0.66, 0), (0.36, 0.66, 0)  # pouce à moitié sorti, ni replié ni tendu
    assert classify(pts) != "four"
