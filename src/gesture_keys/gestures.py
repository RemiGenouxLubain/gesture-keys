"""Classification des poses statiques de la main par règles géométriques.

Indices MediaPipe : 0 poignet, 1-4 pouce, 5-8 index, 9-12 majeur,
13-16 annulaire, 17-20 auriculaire (MCP, PIP, DIP, TIP).
"""

import numpy as np

WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
PINKY_MCP = 17
FINGERS = {  # nom: (PIP, TIP)
    "index": (6, 8),
    "middle": (10, 12),
    "ring": (14, 16),
    "pinky": (18, 20),
}
FINGER_JOINTS = {  # nom: (MCP, PIP, DIP, TIP)
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# Seuils (relatifs à la taille de la main = distance poignet → base du majeur)
FINGER_EXTENDED_RATIO = 1.12   # bout du doigt plus loin du poignet que la PIP
THUMB_EXTENDED_RATIO = 0.55    # bout du pouce loin du centre de la paume
THUMB_STRAIGHT_RATIO = 1.10    # bout du pouce plus loin de la paume que l'articulation IP
PINCH_RATIO = 0.28             # bout du pouce proche du bout d'un doigt
THUMB_VERTICAL = 0.65          # composante verticale min. pour pouce baissé
THUMB_UP_VERTICAL = 0.70       # pour pouce levé (1 = parfaitement vertical)

# Pouce levé / baissé jugé sur toute la main (poing fermé + pouce au-dessus/en dessous de tout)
THUMB_CLEARANCE = 0.10         # pouce baissé : le bout dépasse tous les autres points d'au moins ça (tailles de main)
THUMB_SIDE_FRACTION = 0.80     # pouce baissé : part min. des points des autres doigts du bon côté du pouce
THUMB_UP_CLEARANCE = -0.05     # pouce levé : plus souple (négatif = un point du poing peut être un peu plus haut)
THUMB_UP_SIDE_FRACTION = 0.0   # pouce levé : 0 = côté des doigts non vérifié

# Main ouverte pouce replié (« 4 ») : bout du pouce proche du centre de la paume
THUMB_FOLDED_RATIO = 0.50      # distance max bout du pouce → centre de la paume (tailles de main)

# Dernier diagnostic du pouce, affiché en --preview pour comprendre un refus
THUMB_DEBUG = ""
# Côté (dans l'image affichée, en miroir) où se trouvent les autres doigts pour un pouce levé
# de la main droite ; inversé pour la main gauche et pour le pouce baissé.
THUMBS_UP_FINGERS_SIDE = "left"

# Main ouverte (marche/arrêt) : critères stricts pour refuser une main à demi ouverte
OPEN_PALM_EXTENDED_RATIO = 1.22  # bout du doigt nettement plus loin du poignet que la PIP
OPEN_PALM_STRAIGHTNESS = 0.92    # longueur MCP→bout / somme des phalanges (1 = doigt parfaitement droit)


def _d(a, b):
    return float(np.linalg.norm(a[:2] - b[:2]))


def hand_size(pts) -> float:
    return max(_d(pts[WRIST], pts[MIDDLE_MCP]), 1e-6)


def finger_states(pts) -> dict:
    size = hand_size(pts)
    states = {}
    for name, (pip, tip) in FINGERS.items():
        states[name] = _d(pts[tip], pts[WRIST]) > _d(pts[pip], pts[WRIST]) * FINGER_EXTENDED_RATIO
    palm = palm_center(pts)
    tip_d = float(np.linalg.norm(pts[THUMB_TIP][:2] - palm))
    ip_d = float(np.linalg.norm(pts[THUMB_IP][:2] - palm))
    states["thumb"] = tip_d > size * THUMB_EXTENDED_RATIO and tip_d > ip_d * THUMB_STRAIGHT_RATIO
    return states


def finger_straightness(pts, name) -> float:
    mcp, pip, dip, tip = FINGER_JOINTS[name]
    path = _d(pts[mcp], pts[pip]) + _d(pts[pip], pts[dip]) + _d(pts[dip], pts[tip])
    return _d(pts[mcp], pts[tip]) / max(path, 1e-6)


def is_fully_open(pts) -> bool:
    """Chaque doigt doit être droit et bien tendu, pas seulement « plutôt levé »."""
    for name, (pip, tip) in FINGERS.items():
        if _d(pts[tip], pts[WRIST]) < _d(pts[pip], pts[WRIST]) * OPEN_PALM_EXTENDED_RATIO:
            return False
        if finger_straightness(pts, name) < OPEN_PALM_STRAIGHTNESS:
            return False
    return True


def thumb_pose(pts, handedness: str | None = "Right") -> str | None:
    """Pouce levé / baissé, poing fermé supposé. Retourne thumbs_up, thumbs_down, "unsure" ou None.

    Trois conditions, à l'échelle de toute la main :
    1. le pouce est vertical (direction MCP → bout) ;
    2. son bout est plus haut (ou plus bas) que tous les points des autres doigts ;
    3. les autres doigts sont regroupés d'un même côté du pouce : à gauche pour un
       pouce levé de la main droite, à droite pour un pouce baissé (inversé pour la main gauche).
    """
    size = hand_size(pts)
    v = pts[THUMB_TIP][:2] - pts[THUMB_MCP][:2]
    vy = v[1] / (float(np.linalg.norm(v)) or 1e-6)  # y vers le bas dans l'image
    others = pts[5:21, :2]
    thumb_x = float(pts[[THUMB_IP, THUMB_TIP], 0].mean())
    frac_left = float(np.mean(others[:, 0] < thumb_x))
    frac_right = float(np.mean(others[:, 0] > thumb_x))
    up_left = (THUMBS_UP_FINGERS_SIDE == "left") != (handedness == "Left")
    up_side, down_side = (frac_left, frac_right) if up_left else (frac_right, frac_left)
    tip_y = float(pts[THUMB_TIP][1])

    global THUMB_DEBUG
    if vy < -min(THUMB_VERTICAL, THUMB_UP_VERTICAL):
        clearance = (others[:, 1].min() - tip_y) / size
        checks = {
            "vertical": (-vy, THUMB_UP_VERTICAL),
            "au-dessus": (clearance, THUMB_UP_CLEARANCE),
            "cote": (up_side, THUMB_UP_SIDE_FRACTION),
        }
        THUMB_DEBUG = "pouce: " + " ".join(
            f"{k} {v:.2f}{'>=' if v >= t else '<'}{t:.2f}" for k, (v, t) in checks.items()
        )
        if all(v >= t for v, t in checks.values()):
            return "thumbs_up"
        return "unsure"
    if vy > THUMB_VERTICAL:
        if tip_y > others[:, 1].max() + THUMB_CLEARANCE * size and down_side >= THUMB_SIDE_FRACTION:
            return "thumbs_down"
        return "unsure"
    return None


def classify(pts, handedness: str | None = "Right") -> str | None:
    """Retourne le nom du geste reconnu, ou None. handedness : "Right" / "Left" (MediaPipe)."""
    global THUMB_DEBUG
    THUMB_DEBUG = ""
    if pts is None:
        return None
    size = hand_size(pts)
    f = finger_states(pts)
    pinch_index = _d(pts[THUMB_TIP], pts[INDEX_TIP]) < size * PINCH_RATIO
    pinch_middle = _d(pts[THUMB_TIP], pts[MIDDLE_TIP]) < size * PINCH_RATIO

    # Pincements : on exige d'autres doigts tendus, sinon un pouce replié contre
    # un doigt replié (ex. index levé seul) serait pris pour un pincement
    if pinch_index and not pinch_middle and f["middle"]:
        return "pinch_index"
    if pinch_middle and not pinch_index and f["index"] and (f["ring"] or f["pinky"]):
        return "pinch_middle"

    idx, mid, ring, pinky = f["index"], f["middle"], f["ring"], f["pinky"]

    if idx and mid and ring and pinky:
        if f["thumb"]:
            return "open_palm" if is_fully_open(pts) else None
        thumb_to_palm = float(np.linalg.norm(pts[THUMB_TIP][:2] - palm_center(pts))) / size
        return "four" if thumb_to_palm < THUMB_FOLDED_RATIO else None

    # Le pouce est ignoré pour les poses suivantes
    if idx and mid and not ring and not pinky:
        return "v_sign"
    if idx and not mid and not ring and not pinky:
        return "index_up"
    if pinky and not idx and not mid and not ring:
        return "pinky_up"
    if idx and pinky and not mid and not ring:
        return "index_pinky_up"

    if not (idx or mid or ring or pinky):
        if not f["thumb"]:
            THUMB_DEBUG = "pouce: pas assez tendu"
        else:
            pose = thumb_pose(pts, handedness)
            if pose == "unsure":
                return None  # pouce vertical mais main mal orientée : on ne décide pas
            if pose:
                return pose
        return "fist"

    return None


# Groupes de poses utilisables dans les transitions de config.yaml
GROUPS = {
    "closed": {"fist", "thumbs_up", "thumbs_down"},  # les quatre doigts repliés
}


def matches(gesture: str | None, name: str) -> bool:
    return gesture is not None and (gesture == name or gesture in GROUPS.get(name, ()))


def fingertip_offset(pts, fingers) -> np.ndarray:
    """Position moyenne des bouts des doigts donnés, relative au poignet, en tailles de main."""
    tips = [FINGER_JOINTS[f][3] for f in fingers]
    return (pts[tips, :2].mean(axis=0) - pts[WRIST, :2]) / hand_size(pts)


def palm_center(pts):
    return pts[[WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP], :2].mean(axis=0)
