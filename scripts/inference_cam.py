import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/TTF")  # polices système pour le Qt embarqué

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.CNN import CNN
from utils.MLP import MLP

MODELS_DIR = ROOT / "models"
MNIST_NORM = ([0.1307], [0.3081])
CLASSES = [str(i) for i in range(10)]
PANEL_W = 340
PANEL_H = 300
CAM_WIN = "Camera - inference"
LAYER_WIN = "Activations par couche"

def find_models() -> list[Path]:
    if not MODELS_DIR.is_dir():
        return []
    runs = [d for d in MODELS_DIR.iterdir()
            if d.is_dir() and ((d / "best_epoch.pt").exists() or (d / "last_epoch.pt").exists())]
    return sorted(runs, key=lambda d: d.name)

def resolve_model(arg: str) -> Path:
    p = Path(arg)
    for cand in (p, MODELS_DIR / arg):
        if cand.is_dir():
            return cand
    matches = [d for d in find_models() if arg in d.name]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"Modèle introuvable : {arg}")
    raise SystemExit("Plusieurs modèles correspondent :\n  " + "\n  ".join(m.name for m in matches))

def read_norm(run: Path, cfg: dict) -> tuple[list[float], list[float]]:
    txt = run / "best_epoch.txt"
    if not txt.exists():
        txt = run / "last_epoch.txt"
    if txt.exists():
        first = txt.open().readline().split()
        if first and first[0] == "norm":
            n = int(first[1])
            vals = [float(v) for v in first[2:2 + 2 * n]]
            return vals[:n], vals[n:]
    if str(cfg.get("DATASET", "mnist")).lower() != "mnist":
        print(f"[!] {run.name}: stats de normalisation inconnues, valeurs MNIST utilisées")
    return MNIST_NORM

class Loaded:
    def __init__(self, run: Path, which: str):
        cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
        kind = cfg.get("MODEL_TYPE") or run.name.split("_")[0]
        self.model: nn.Module = {"MLP": MLP, "CNN": CNN}[kind]()
        ckpt = run / f"{which}_epoch.pt"
        if not ckpt.exists():
            ckpt = run / ("last_epoch.pt" if which == "best" else "best_epoch.pt")
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.model.eval()
        self.name, self.kind, self.ckpt = run.name, kind, ckpt.name
        mean, std = read_norm(run, cfg)
        self.mean, self.std = float(mean[0]), float(std[0])
        self.layers = self._layers()

    def _layers(self) -> list[tuple[str, nn.Module]]:
        """Liste ordonnée (nom, opération) couvrant tout le forward."""
        m = self.model
        if isinstance(m, MLP):
            return [("flatten", nn.Flatten()), ("fc1", m.fc1), ("relu1", nn.ReLU()),
                    ("fc2", m.fc2), ("relu2", nn.ReLU()), ("fc3", m.fc3)]
        out, counts = [], {}
        for seq in (m.features, m.classifier):
            for layer in seq:
                k = type(layer).__name__.lower()
                counts[k] = counts.get(k, 0) + 1
                out.append((f"{k}{counts[k]}", layer))
        return out

    @torch.no_grad()
    def trace(self, img28: np.ndarray) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:
        """img28 : float [0,1] (28,28). Retourne (activations par couche, probabilités)."""
        x = torch.from_numpy((img28 - self.mean) / self.std).float()[None, None]
        acts = [("input", x[0].numpy())]
        for name, layer in self.layers:
            x = layer(x)
            if not isinstance(layer, nn.Flatten):
                acts.append((name, x[0].numpy()))
        probs = torch.softmax(x, dim=1)[0].numpy()
        return acts, probs

def preprocess(roi_bgr: np.ndarray, invert: bool | None) -> tuple[np.ndarray | None, np.ndarray]:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    k = (max(min(gray.shape), 31) // 2) | 1
    bg = cv2.GaussianBlur(gray, (k, k), 0).astype(np.float32)
    flat = np.clip(gray.astype(np.float32) / (bg + 1.0) * 200.0, 0, 255).astype(np.uint8)
    flat = cv2.GaussianBlur(flat, (3, 3), 0)
    if invert is None:  # auto : le chiffre est la classe minoritaire (moins de pixels)
        _, m = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        invert = m.mean() > 127
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(flat, 0, 255, mode | cv2.THRESH_OTSU)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean = np.zeros_like(mask)
    min_area = 0.004 * mask.size
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches = x == 0 or y == 0 or x + w >= mask.shape[1] or y + h >= mask.shape[0]
        if area >= min_area and not touches:
            clean[labels == i] = 255
    ys, xs = np.nonzero(clean)
    if len(xs) == 0:
        return None, clean

    digit = clean[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape
    if max(h, w) < 0.25 * min(mask.shape):  # trop petit : du bruit agrandi à 20 px, pas un chiffre
        return None, clean
    cnts, _ = cv2.findContours(digit, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in cnts)
    stroke = 2.0 * cv2.countNonZero(digit) / max(perim, 1.0)
    extra = round(0.11 * max(h, w) - stroke)
    if extra >= 1:
        e = min(extra, 12)
        digit = cv2.dilate(digit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e | 1, e | 1)))
        h, w = digit.shape
    scale = 20.0 / max(h, w)
    digit = cv2.resize(digit, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), np.uint8)
    dh, dw = digit.shape
    canvas[(28 - dh) // 2:(28 - dh) // 2 + dh, (28 - dw) // 2:(28 - dw) // 2 + dw] = digit

    # recentrage par centre de masse, comme MNIST
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        canvas = cv2.warpAffine(canvas, np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]]), (28, 28))
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)  # bords adoucis comme MNIST
    return canvas.astype(np.float32) / 255.0, clean



def _text(img, s, org, scale=0.45, color=(230, 230, 230), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _heat(a: np.ndarray, lo=None, hi=None) -> np.ndarray:
    lo = a.min() if lo is None else lo
    hi = a.max() if hi is None else hi
    u8 = np.clip((a - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)


def _heat_grid(a: np.ndarray, cols: int, size: int) -> np.ndarray:
    """Cartes (C,H,W) normalisées chacune sur son min/max, en une seule grille colorisée."""
    c, h, w = a.shape
    lo = a.min(axis=(1, 2), keepdims=True)
    hi = a.max(axis=(1, 2), keepdims=True)
    u8 = np.clip((a - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)
    rows = math.ceil(c / cols)
    canvas = np.zeros((rows * (h + 1), cols * (w + 1)), np.uint8)
    for i in range(c):
        r, k = divmod(i, cols)
        canvas[r * (h + 1):r * (h + 1) + h, k * (w + 1):k * (w + 1) + w] = u8[i]
    canvas = cv2.applyColorMap(canvas, cv2.COLORMAP_VIRIDIS)
    return cv2.resize(canvas, None, fx=size / canvas.shape[1], fy=size / canvas.shape[1],
                      interpolation=cv2.INTER_NEAREST)


def _grid(cells: list[np.ndarray], cols: int, size: int) -> np.ndarray:
    """Assemble des cellules BGR de même taille dans une grille de `cols` colonnes."""
    rows = math.ceil(len(cells) / cols)
    h, w = cells[0].shape[:2]
    canvas = np.zeros((rows * (h + 1), cols * (w + 1), 3), np.uint8)
    for i, c in enumerate(cells):
        r, k = divmod(i, cols)
        canvas[r * (h + 1):r * (h + 1) + h, k * (w + 1):k * (w + 1) + w] = c
    return cv2.resize(canvas, None, fx=size / canvas.shape[1], fy=size / canvas.shape[1],
                      interpolation=cv2.INTER_NEAREST)


def _bars(probs: np.ndarray, title_h=0) -> np.ndarray:
    h, w = PANEL_H - 70, PANEL_W - 20
    img = np.zeros((h, w, 3), np.uint8)
    best = int(np.argmax(probs))
    bh = h // len(probs)
    for i, p in enumerate(probs):
        y = i * bh
        color = (80, 200, 80) if i == best else (160, 120, 60)
        cv2.rectangle(img, (22, y + 2), (22 + int(p * (w - 80)), y + bh - 3), color, -1)
        _text(img, CLASSES[i] if i < len(CLASSES) else str(i), (4, y + bh - 5), 0.45)
        _text(img, f"{p * 100:5.1f}%", (w - 56, y + bh - 5), 0.4)
    return img


def render_layers(acts, probs, cols=4) -> np.ndarray:
    panels = []
    for name, a in acts:
        panel = np.full((PANEL_H, PANEL_W, 3), 28, np.uint8)
        is_last = name == acts[-1][0]
        if a.ndim == 3:  # (C,H,W) -> grille de cartes de caractéristiques
            c = a.shape[0]
            body = _heat_grid(a, math.ceil(math.sqrt(c)) if c > 1 else 1, min(PANEL_W - 20, PANEL_H - 70))
            info = f"{c}x{a.shape[1]}x{a.shape[2]}"
        else:  # vecteur de neurones
            n = a.shape[0]
            if is_last:
                body, info = _bars(probs), f"{n} sorties (softmax)"
            else:
                cols_n = math.ceil(math.sqrt(n))
                pad = np.full(cols_n * math.ceil(n / cols_n), a.min(), np.float32)
                pad[:n] = a
                body = _grid([_heat(pad.reshape(-1, cols_n), a.min(), a.max())], 1,
                             min(PANEL_W - 20, PANEL_H - 70))
                info = f"{n} neurones"
        bh, bw = body.shape[:2]
        panel[44:44 + bh, 10:10 + bw] = body
        _text(panel, name, (10, 18), 0.55, (255, 255, 255), 1)
        _text(panel, info, (10, 36), 0.4, (170, 170, 170))
        if not is_last:
            _text(panel, f"min {a.min():.2f}  max {a.max():.2f}", (10, PANEL_H - 8), 0.4, (170, 170, 170))
        panels.append(panel)
    cols = min(cols, len(panels))
    rows = math.ceil(len(panels) / cols)
    canvas = np.zeros((rows * PANEL_H, cols * PANEL_W, 3), np.uint8)
    for i, p in enumerate(panels):
        r, k = divmod(i, cols)
        canvas[r * PANEL_H:(r + 1) * PANEL_H, k * PANEL_W:(k + 1) * PANEL_W] = p
        cv2.rectangle(canvas, (k * PANEL_W, r * PANEL_H), ((k + 1) * PANEL_W - 1, (r + 1) * PANEL_H - 1),
                      (70, 70, 70), 1)
    return canvas


# --------------------------------------------------------------------------- boucle principale

def choose_model_interactive(runs: list[Path]) -> Path:
    print("Modèles disponibles :")
    for i, r in enumerate(runs):
        print(f"  [{i}] {r.name}")
    while True:
        s = input(f"Choix [0-{len(runs) - 1}] : ").strip()
        if s.isdigit() and int(s) < len(runs):
            return runs[int(s)]


def draw_camera_view(frame, box, state, loaded, img28, mask, probs):
    # affichage seul : niveaux de gris (le modèle reçoit toujours l'image couleur)
    view = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = box
    ok = img28 is not None
    cv2.rectangle(view, (x0, y0), (x1, y1), (0, 220, 0) if ok else (0, 0, 220), 2)
    pred = int(np.argmax(probs)) if ok else None
    label = f"{CLASSES[pred]}  ({probs[pred] * 100:.0f}%)" if ok else "aucun chiffre"
    cv2.rectangle(view, (0, 0), (view.shape[1], 34), (0, 0, 0), -1)
    _text(view, f"{loaded.name} [{loaded.ckpt}]", (8, 22), 0.5)
    cv2.putText(view, label, (x0, max(y0 - 10, 56)), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0, 255, 0) if ok else (0, 0, 255), 2, cv2.LINE_AA)
    # aperçu de l'entrée réelle du réseau (28x28 agrandi) et du masque
    thumb = cv2.resize((img28 * 255).astype(np.uint8) if ok else np.zeros((28, 28), np.uint8),
                       (112, 112), interpolation=cv2.INTER_NEAREST)
    view[40:152, view.shape[1] - 120:view.shape[1] - 8] = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
    _text(view, "entree 28x28", (view.shape[1] - 118, 168), 0.4)
    help_ = f"[ ] modele  w best/last  i polarite({ {None: 'auto', True: 'sombre', False: 'clair'}[state['invert']] })  +/- zone  espace fige  s capture  q quitter"
    _text(view, help_, (8, view.shape[0] - 10), 0.42, (255, 255, 0))
    return view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", help="dossier du run, nom ou fragment de nom (défaut : menu)")
    ap.add_argument("--last", action="store_true", help="utiliser last_epoch au lieu de best_epoch")
    ap.add_argument("--camera", type=int, default=0, help="index de la caméra (défaut 0)")
    ap.add_argument("--image", help="tester sur une image fixe au lieu de la caméra")
    ap.add_argument("--polarity", choices=["auto", "dark", "light"], default="auto",
                    help="dark = chiffre sombre sur fond clair, light = l'inverse (défaut : auto)")
    ap.add_argument("--save", help="(sans fenêtre) écrit les deux rendus dans ce préfixe et quitte")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    runs = find_models()
    if args.list:
        print("\n".join(r.name for r in runs) or "aucun modèle")
        return
    if not runs:
        raise SystemExit(f"Aucun modèle dans {MODELS_DIR}")
    run = resolve_model(args.model) if args.model else choose_model_interactive(runs)
    idx = runs.index(run) if run in runs else 0
    which = "last" if args.last else "best"
    loaded = Loaded(run, which)

    state = {"invert": {"auto": None, "dark": True, "light": False}[args.polarity], "roi": 0.6}
    static = cv2.imread(args.image) if args.image else None
    if args.image and static is None:
        raise SystemExit(f"Image illisible : {args.image}")
    cap = None
    if static is None:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit(f"Caméra {args.camera} inaccessible")

    if not args.save:
        cv2.namedWindow(CAM_WIN, cv2.WINDOW_NORMAL)
        cv2.namedWindow(LAYER_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CAM_WIN, 640, 480)
        cv2.moveWindow(CAM_WIN, 20, 20)
        cv2.resizeWindow(LAYER_WIN, 1000, 670)
        cv2.moveWindow(LAYER_WIN, 680, 20)

    frozen = None
    while True:
        if static is not None:
            frame = static.copy()
        elif frozen is not None:
            frame = frozen.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                print("Lecture caméra impossible")
                break

        fh, fw = frame.shape[:2]
        side = int(min(fh, fw) * state["roi"])
        x0, y0 = (fw - side) // 2, (fh - side) // 2
        box = (x0, y0, x0 + side, y0 + side)
        img28, mask = preprocess(frame[y0:y0 + side, x0:x0 + side], state["invert"])

        if img28 is not None:
            acts, probs = loaded.trace(img28)
        else:
            acts, probs = loaded.trace(np.zeros((28, 28), np.float32))
            acts = [(n, a * 0) for n, a in acts]
            probs = np.zeros(10, np.float32)

        cam_view = draw_camera_view(frame, box, state, loaded, img28, mask, probs)
        layers_view = render_layers(acts, probs)

        if args.save:
            cv2.imwrite(f"{args.save}_camera.png", cam_view)
            cv2.imwrite(f"{args.save}_layers.png", layers_view)
            print(f"{loaded.name}: prédiction = {int(np.argmax(probs)) if img28 is not None else 'aucune'}")
            return

        cv2.imshow(CAM_WIN, cam_view)
        cv2.imshow(LAYER_WIN, layers_view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("["), ord("]")):
            idx = (idx + (1 if key == ord("]") else -1)) % len(runs)
            loaded = Loaded(runs[idx], which)
        elif key == ord("w"):
            which = "last" if which == "best" else "best"
            loaded = Loaded(runs[idx], which)
        elif key == ord("i"):
            state["invert"] = {None: True, True: False, False: None}[state["invert"]]
        elif key in (ord("+"), ord("=")):
            state["roi"] = min(1.0, state["roi"] + 0.05)
        elif key in (ord("-"), ord("_")):
            state["roi"] = max(0.2, state["roi"] - 0.05)
        elif key == ord(" ") and static is None:
            frozen = None if frozen is not None else frame
        elif key == ord("s"):
            cv2.imwrite("capture_camera.png", cam_view)
            cv2.imwrite("capture_layers.png", layers_view)
            print("Captures : capture_camera.png, capture_layers.png")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
