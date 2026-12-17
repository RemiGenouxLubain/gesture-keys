"""Périphériques virtuels uinput : un clavier et une molette, vus par le noyau comme du vrai matériel."""

import time

from evdev import UInput
from evdev import ecodes as e

ALIASES = {
    "ctrl": "KEY_LEFTCTRL",
    "control": "KEY_LEFTCTRL",
    "shift": "KEY_LEFTSHIFT",
    "alt": "KEY_LEFTALT",
    "altgr": "KEY_RIGHTALT",
    "super": "KEY_LEFTMETA",
    "meta": "KEY_LEFTMETA",
    "win": "KEY_LEFTMETA",
    "enter": "KEY_ENTER",
    "esc": "KEY_ESC",
    "pageup": "KEY_PAGEUP",
    "pagedown": "KEY_PAGEDOWN",
    "playpause": "KEY_PLAYPAUSE",
    "mute": "KEY_MUTE",
}


def parse_combo(combo: str) -> list[int]:
    """'ctrl+shift+tab' → [KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_TAB].

    Les noms désignent des touches physiques (disposition QWERTY du noyau) :
    sur un clavier AZERTY, « ctrl+c » est bien Ctrl+C car C est au même endroit,
    mais « ctrl+q » enverrait la touche marquée A.
    """
    codes = []
    for part in combo.lower().replace(" ", "").split("+"):
        name = ALIASES.get(part, "KEY_" + part.upper())
        code = getattr(e, name, None)
        if code is None:
            raise ValueError(f"Touche inconnue : {part!r} dans {combo!r}")
        codes.append(code)
    return codes


class VirtualDevices:
    def __init__(self, combos: list[str]):
        keys = {e.KEY_LEFTCTRL, e.KEY_LEFTSHIFT, e.KEY_LEFTALT, e.KEY_LEFTMETA}
        for combo in combos:
            keys.update(parse_combo(combo))
        self.keyboard = UInput({e.EV_KEY: sorted(keys)}, name="Gesture Keyboard")
        # libinput ne considère un périphérique comme pointeur que s'il a REL_X/REL_Y + BTN_LEFT
        self.wheel = UInput(
            {
                e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
                e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL, e.REL_WHEEL_HI_RES],
            },
            name="Gesture Wheel",
        )
        self._wheel_acc = 0
        time.sleep(0.3)  # laisse le compositeur détecter les nouveaux périphériques

    def press(self, combo: str):
        codes = parse_combo(combo)
        for c in codes:
            self.keyboard.write(e.EV_KEY, c, 1)
        self.keyboard.syn()
        time.sleep(0.02)
        for c in reversed(codes):
            self.keyboard.write(e.EV_KEY, c, 0)
        self.keyboard.syn()

    def key_down(self, combo: str):
        for c in parse_combo(combo):
            self.keyboard.write(e.EV_KEY, c, 1)
        self.keyboard.syn()

    def key_up(self, combo: str):
        for c in reversed(parse_combo(combo)):
            self.keyboard.write(e.EV_KEY, c, 0)
        self.keyboard.syn()

    def scroll(self, hires: int):
        """Défilement en unités haute résolution (120 = un cran de molette, positif = vers le haut)."""
        if hires == 0:
            return
        self.wheel.write(e.EV_REL, e.REL_WHEEL_HI_RES, hires)
        self._wheel_acc += hires
        notches = int(self._wheel_acc / 120)
        if notches:
            self.wheel.write(e.EV_REL, e.REL_WHEEL, notches)
            self._wheel_acc -= notches * 120
        self.wheel.syn()

    def close(self):
        self.keyboard.close()
        self.wheel.close()
