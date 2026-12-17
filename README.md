# gesture-keys

Contrôle du PC par gestes de la main devant la webcam. Le programme crée deux
**périphériques virtuels** (`Gesture Keyboard` et `Gesture Wheel`) via `/dev/uinput` :
le système les voit comme un vrai clavier et une vraie molette, donc les gestes
fonctionnent dans n'importe quelle application (Wayland compris), même quand tu
travailles dans une autre fenêtre.

## Gestes par défaut

| Geste | Action |
|---|---|
| Poing fermé, pouce levé au-dessus de toute la main, doigts à gauche du pouce (maintenu = répété) | Volume + |
| Poing fermé, pouce baissé sous toute la main, doigts à droite du pouce (maintenu = répété) | Volume − |
| Pincement pouce + index | Ctrl+C |
| Pincement pouce + majeur | Ctrl+V |
| Auriculaire seul levé (maintenu = défilement auto après 0,7 s) | Onglet suivant |
| Index + auriculaire levés (idem) | Onglet précédent |
| Main ouverte, pouce replié au centre (« 4 ») | Alt+Tab : Alt reste enfoncé, une fenêtre de plus toutes les 0,6 s après 0,8 s ; baisser la main valide |
| Index + majeur levés, rabattus dans le poing | Défilement vers le bas |
| Poing, puis index seul levé | Défilement vers le haut |
| Main grande ouverte maintenue 1,2 s | Activer / mettre en pause |

Le défilement est proportionnel à la vitesse des bouts des doigts pendant le geste
(1 à 15 crans, réglable dans `scroll`). Le passage d'une pose à l'autre doit durer
moins de 0,5 s. Relever les deux doigts ou rabaisser l'index ne déclenche rien.

La main ouverte n'est reconnue que si les quatre doigts sont droits et bien tendus
(`thresholds` dans `config.yaml`) : une main à demi ouverte ne met pas en pause.

Tout se règle dans `config.yaml` (touches, crans, délais, seuils).
Dans un terminal, copier/coller se fait avec `ctrl+shift+c` / `ctrl+shift+v`.

## Installation

```sh
uv sync   # le modèle de main (~7 Mo) se télécharge au premier lancement
# Accès à /dev/uinput pour l'utilisateur connecté (une seule fois)
sudo cp packaging/60-gesture-keys-uinput.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger --action=add --sysname-match=uinput
```

## Utilisation

```sh
uv run gesture-keys --preview    # avec fenêtre de contrôle (q pour quitter)
uv run gesture-keys --dry-run    # détecte et affiche, sans envoyer de touches
uv run gesture-keys              # en fond, sans fenêtre
pkill -USR1 -f gesture-keys      # bascule actif/pause (à mettre sur un raccourci clavier)
```

## Lancement automatique

```sh
mkdir -p ~/.config/systemd/user
cp packaging/gesture-keys.service ~/.config/systemd/user/
systemctl --user enable --now gesture-keys
```

## Tests

```sh
uv run pytest
```
