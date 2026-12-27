#!/usr/bin/env python3
"""GamePigeon Word Hunt autoplayer for macOS + iPhone Mirroring.

Right Option (⌥) = start / pause / resume        Esc = stop
"""
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- settings
TOGGLE_KEY = 61          # macOS key code: Right Option.  (60 = Right Shift, 97 = F6)
STOP_KEY = 53            # Esc
ROUND_SECONDS = 80
STEPS_PER_TILE = 6       # mouse-drag events between two neighbouring tiles
HOLD = 0.025             # pause after pressing / before releasing the button
GAP = 0.025              # pause between words

HERE = Path(__file__).resolve().parent
WORDS_FILE = HERE / "words.txt"     # put your own list here if you like
WORDS_URL = "https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt"
LEARNED_FILE = HERE / "learned_letters.npz"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

SCORES = {3: 100, 4: 400, 5: 800, 6: 1400, 7: 1800, 8: 2200}


def score(word):
    n = len(word)
    return SCORES[n] if n <= 8 else 2200 + 400 * (n - 8)


# ---------------------------------------------------------------- solver
def load_trie(max_len=25):
    if not WORDS_FILE.exists():
        print("Downloading word list...")
        subprocess.run(["curl", "-fsSL", WORDS_URL, "-o", str(WORDS_FILE) + ".part"], check=True)
        os.replace(str(WORDS_FILE) + ".part", WORDS_FILE)
    trie = {}
    for line in WORDS_FILE.read_text(errors="ignore").split():
        word = line.upper()
        if 3 <= len(word) <= max_len and all(c in LETTERS for c in word):
            node = trie
            for c in word:
                node = node.setdefault(c, {})
            node["$"] = word
    return trie


def solve(grid, size, trie, step_time=0.05):
    """grid: list of size*size letters ('' = no tile).
    Returns [(word, path)], best points-per-second first."""
    nbrs = []
    for i in range(size * size):
        r, c = divmod(i, size)
        nbrs.append([y * size + x
                     for y in range(max(r - 1, 0), min(r + 2, size))
                     for x in range(max(c - 1, 0), min(c + 2, size))
                     if (y, x) != (r, c) and grid[y * size + x]])
    found = {}
    path = []

    def dfs(i, node, used, dist):
        node = node.get(grid[i])
        if node is None:          # no word starts like this: prune
            return
        path.append(i)
        word = node.get("$")
        if word and (word not in found or dist < found[word][0]):
            found[word] = (dist, tuple(path))
        for j in nbrs[i]:
            if not used >> j & 1:
                diagonal = abs(i - j) not in (1, size)
                dfs(j, node, used | 1 << j, dist + (1.414 if diagonal else 1.0))
        path.pop()

    for start in range(size * size):
        if grid[start]:
            dfs(start, trie, 1 << start, 0.0)

    def rate(item):
        word, (dist, _) = item
        return score(word) / (2 * HOLD + GAP + dist * step_time)

    return [(w, p) for w, (_, p) in sorted(found.items(), key=rate, reverse=True)]


# ---------------------------------------------------------------- board reading
def _cluster(values, tol):
    """Group 1-D coordinates; return the mean of each group, ascending."""
    groups = []
    for v in sorted(values):
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _squares(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    total = mask.shape[0] * mask.shape[1]
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if (w >= 20 and h >= 20 and w * h < total * 0.12 and 0.82 < w / h < 1.22
                and cv2.contourArea(c) > 0.78 * w * h):
            out.append((x, y, w, h))
    return out


def find_tiles(img, size):
    """img: BGR array. Returns {cell_index: (x, y, w, h)} or None."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    masks = [cv2.inRange(hsv, (8, 30, 150), (38, 200, 255))]
    masks.append(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1])
    masks += [cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)[1] for t in (130, 160, 190, 215)]
    masks += [cv2.erode(m, np.ones((5, 5), np.uint8)) for m in masks[:2]]

    need = size * size if size == 4 else 16     # 5x5 shapes have holes
    best, best_key = None, (0, 0)
    for mask in masks:
        squares = _squares(mask)
        for ref in squares:
            s = ref[2]
            group = []
            for q in squares:
                if abs(q[2] - s) <= 0.12 * s and abs(q[3] - s) <= 0.15 * s:
                    cx, cy = q[0] + q[2] / 2, q[1] + q[3] / 2
                    if all(abs(cx - g[0] - g[2] / 2) > s / 2 or abs(cy - g[1] - g[3] / 2) > s / 2
                           for g in group):
                        group.append(q)
            if not need <= len(group) <= size * size:
                continue
            xs = _cluster([q[0] + q[2] / 2 for q in group], s * 0.4)
            ys = _cluster([q[1] + q[3] / 2 for q in group], s * 0.4)
            if len(xs) != size or len(ys) != size:
                continue
            dx, dy = np.diff(xs), np.diff(ys)
            pitch = np.concatenate([dx, dy])
            if pitch.max() > 1.15 * pitch.min() or pitch.mean() > 1.7 * s:
                continue
            key = (len(group), s)
            if key > best_key:
                best_key = key
                best = {}
                for q in group:
                    col = int(np.argmin([abs(q[0] + q[2] / 2 - v) for v in xs]))
                    row = int(np.argmin([abs(q[1] + q[3] / 2 - v) for v in ys]))
                    best[row * size + col] = q
    return best


def even_grid(img, size):
    """Fallback when the selection is just the (square) letter board."""
    h, w = img.shape[:2]
    if not 0.9 < w / h < 1.1:
        return None
    cw, ch = w / size, h / size
    return {r * size + c: (int(c * cw + cw * .06), int(r * ch + ch * .06),
                           int(cw * .88), int(ch * .88))
            for r in range(size) for c in range(size)}


def glyph(tile):
    """Grey tile image -> normalised 32x32 letter shape (or None if blank)."""
    h, w = tile.shape
    tile = tile[int(h * .1):int(h * .9), int(w * .1):int(w * .9)]
    if tile.size == 0 or int(tile.max()) - int(tile.min()) < 60:
        return None
    _, ink = cv2.threshold(tile, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    th, tw = tile.shape
    ids = [i for i in range(1, n)
           if stats[i, 0] > 0 and stats[i, 1] > 0
           and stats[i, 0] + stats[i, 2] < tw and stats[i, 1] + stats[i, 3] < th
           and stats[i, 4] > 0.01 * tile.size]
    if not ids:
        return None
    biggest = max(stats[i, 4] for i in ids)
    keep = np.isin(labels, [i for i in ids if stats[i, 4] > 0.15 * biggest])
    ys, xs = np.nonzero(keep)
    crop = (keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8)
    k = 28 / max(crop.shape)
    nw, nh = max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))
    canvas = np.zeros((32, 32), np.float32)
    ox, oy = (32 - nw) // 2, (32 - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0).ravel()
    canvas -= canvas.mean()
    return canvas / (np.linalg.norm(canvas) + 1e-9)


class Reader:
    """Template matching against system fonts, plus letters you've corrected."""
    FONTS = [
        ("/System/Library/Fonts/Helvetica.ttc", 1),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Arial Black.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Verdana Bold.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
    ]

    def __init__(self):
        self.vecs, self.labels = [], []
        self.learned = []
        for path, index in self.FONTS:
            if not os.path.exists(path):
                continue
            font = ImageFont.truetype(path, 90, index=index)
            for ch in LETTERS:
                im = Image.new("L", (140, 140), 230)
                ImageDraw.Draw(im).text((70, 70), ch, font=font, fill=20, anchor="mm")
                self.vecs.append(glyph(np.array(im)))
                self.labels.append(ch)
        if LEARNED_FILE.exists():
            data = np.load(LEARNED_FILE)
            self.learned = list(zip(data["vecs"], data["labels"].tolist()))

    def read(self, vec):
        """-> (letter, confident?)"""
        if vec is None:
            return "", False
        # Your corrections win when they match closely.
        if self.learned:
            sims = [float(v @ vec) for v, _ in self.learned]
            i = int(np.argmax(sims))
            if sims[i] > 0.93:
                return self.learned[i][1], True
        if not self.vecs:
            return "", False
        sims = np.stack(self.vecs) @ vec
        best = {}
        for s, ch in zip(sims, self.labels):
            best[ch] = max(best.get(ch, -1), float(s))
        first, second = sorted(best, key=best.get, reverse=True)[:2]
        return first, best[first] > 0.8 and best[first] - best[second] > 0.04

    def learn(self, vec, letter):
        if vec is None:
            return
        self.learned = [(v, l) for v, l in self.learned if float(v @ vec) < 0.97]
        self.learned.append((vec, letter))
        np.savez(LEARNED_FILE, vecs=np.stack([v for v, _ in self.learned]),
                 labels=np.array([l for _, l in self.learned]))


# ---------------------------------------------------------------- macOS input/capture
def grab(region):
    """region = (x, y, w, h) in screen points -> (BGR image, pixels per point)."""
    import mss
    x, y, w, h = region
    with mss.mss() as sct:
        shot = sct.grab({"left": x, "top": y, "width": w, "height": h})
    return np.ascontiguousarray(np.array(shot)[:, :, :3]), shot.width / w


def mouse(kind, point):
    import Quartz
    kinds = {"move": Quartz.kCGEventMouseMoved, "down": Quartz.kCGEventLeftMouseDown,
             "drag": Quartz.kCGEventLeftMouseDragged, "up": Quartz.kCGEventLeftMouseUp}
    event = Quartz.CGEventCreateMouseEvent(None, kinds[kind], point, Quartz.kCGMouseButtonLeft)
    Quartz.CGEventSetFlags(event, 0)     # don't inherit the held Option key
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def key_down(code):
    import Quartz
    return Quartz.CGEventSourceKeyState(Quartz.kCGEventSourceStateCombinedSessionState, code)


def request_permissions():
    import Quartz
    for name in ("ScreenCapture", "PostEvent", "ListenEvent"):
        check = getattr(Quartz, f"CGPreflight{name}Access", None)
        if check and not check():
            getattr(Quartz, f"CGRequest{name}Access")()
            print(f"Grant {name} permission in System Settings > Privacy & Security, "
                  "then quit and reopen Terminal.")


def swipe(points, delay, interrupted):
    """Drag through the points. Returns False if interrupted."""
    pos = points[0]
    mouse("move", pos)
    mouse("down", pos)
    try:
        time.sleep(HOLD)
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            for k in range(1, STEPS_PER_TILE + 1):
                if interrupted():
                    return False
                t = k / STEPS_PER_TILE
                pos = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
                mouse("drag", pos)
                time.sleep(delay)
        time.sleep(HOLD)
        return True
    finally:
        mouse("up", pos)      # never leave the button stuck down


# ---------------------------------------------------------------- app
class App:
    def __init__(self):
        import tkinter as tk
        self.tk = tk
        self.trie = load_trie()
        self.reader = Reader()
        self.region = None
        self.centres = {}          # cell -> screen point
        self.vecs = {}             # cell -> letter image, for learning
        self.shown = []            # letters as last scanned
        self.done = {}             # board -> words already played
        self.worker = None
        self.paused = threading.Event()
        self.stop = threading.Event()
        self.message = ""
        self.deadline = 0
        self.keys = {TOGGLE_KEY: False, STOP_KEY: False}

        self.root = root = tk.Tk()
        root.title("Word Hunt")
        root.attributes("-topmost", True)
        root.geometry("+20+60")
        bar = tk.Frame(root)
        bar.pack(padx=10, pady=8)
        tk.Button(bar, text="Select area", command=self.select).pack(side="left")
        tk.Button(bar, text="Scan", command=self.scan).pack(side="left")
        self.toggle_btn = tk.Button(bar, text="Start (right ⌥)", width=15, command=self.toggle)
        self.toggle_btn.pack(side="left")
        tk.Button(bar, text="Stop (Esc)", command=self.halt).pack(side="left")

        opts = tk.Frame(root)
        opts.pack()
        tk.Label(opts, text="Board").pack(side="left")
        self.size_var = tk.IntVar(value=4)
        for n in (4, 5):
            tk.Radiobutton(opts, text=f"{n}×{n}", variable=self.size_var, value=n,
                           command=self.build_grid).pack(side="left")
        self.delay_var = tk.IntVar(value=8)
        tk.Scale(root, label="ms per mouse step (raise if letters get skipped)",
                 from_=3, to=30, orient="horizontal", length=320,
                 variable=self.delay_var).pack()
        self.grid_frame = tk.Frame(root)
        self.grid_frame.pack(pady=6)
        self.status = tk.Label(root, text="Select the iPhone Mirroring window.", wraplength=340)
        self.status.pack(pady=(0, 8))
        self.build_grid()

    # -- UI helpers
    def build_grid(self):
        self.halt()
        for w in self.grid_frame.winfo_children():
            w.destroy()
        n = self.size_var.get()
        self.cells = []
        for i in range(n * n):
            e = self.tk.Entry(self.grid_frame, width=2, justify="center",
                              font=("Helvetica", 22, "bold"))
            e.grid(row=i // n, column=i % n, padx=2, pady=2)
            self.cells.append(e)
        self.shown, self.centres, self.vecs = [], {}, {}

    def letters(self):
        return [(e.get().strip().upper()[-1:] if e.get().strip() else "") for e in self.cells]

    def say(self, text):
        self.message = text

    def select(self):
        self.halt()
        self.root.withdraw()
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.geometry(f"{top.winfo_screenwidth()}x{top.winfo_screenheight()}+0+0")
        top.attributes("-alpha", 0.35)
        top.attributes("-topmost", True)
        canvas = tk.Canvas(top, bg="black", cursor="crosshair", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        canvas.create_text(top.winfo_screenwidth() // 2, 80, fill="white", font=("Helvetica", 24),
                           text="Drag around the iPhone Mirroring window  (right-click cancels)")
        start = []

        def press(e):
            start[:] = [e.x_root, e.y_root, e.x, e.y]
            canvas.delete("box")

        def move(e):
            if start:
                canvas.delete("box")
                canvas.create_rectangle(start[2], start[3], e.x, e.y,
                                        outline="red", width=3, tags="box")

        def close():
            top.destroy()
            self.root.deiconify()

        def release(e):
            if not start:
                return
            x, y = min(start[0], e.x_root), min(start[1], e.y_root)
            w, h = abs(e.x_root - start[0]), abs(e.y_root - start[1])
            close()
            if w > 100 and h > 100:
                self.region = (x, y, w, h)
                self.say("Area set. Start a round, then press right ⌥.")
                self.root.after(300, self.scan)

        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<ButtonRelease-1>", release)
        canvas.bind("<ButtonPress-2>", lambda e: close())
        canvas.bind("<ButtonPress-3>", lambda e: close())
        top.lift()
        top.focus_force()

    def scan(self):
        if self.region is None:
            self.say("Select the area first.")
            return False
        n = self.size_var.get()
        img, scale = grab(self.region)
        boxes = find_tiles(img, n) or even_grid(img, n)
        self.centres = {}
        if not boxes:
            self.say("No board found. Is the round on screen, and the board size right?")
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        unsure = 0
        for i, e in enumerate(self.cells):
            e.delete(0, "end")
            e.config(bg="white", fg="black")
            if i not in boxes:
                continue
            x, y, w, h = boxes[i]
            self.centres[i] = (self.region[0] + (x + w / 2) / scale,
                               self.region[1] + (y + h / 2) / scale)
            self.vecs[i] = glyph(gray[y:y + h, x:x + w])
            letter, sure = self.reader.read(self.vecs[i])
            e.insert(0, letter)
            if not sure:
                e.config(bg="yellow")
                unsure += 1
        self.shown = self.letters()
        self.say(f"Board read. {unsure} letter(s) to check (yellow)." if unsure else "Board read.")
        return True

    # -- playing
    def toggle(self):
        if self.worker and self.worker.is_alive():
            if self.paused.is_set():
                self.paused.clear()
                self.say("Resumed.")
            else:
                self.paused.set()
                self.say("Paused. Right ⌥ to resume.")
            return
        # Idle: rescan unless the user has hand-corrected the grid.
        edited = bool(self.centres) and self.letters() != self.shown
        if not edited and not self.scan():
            return
        grid = self.letters()
        if edited:
            for i, (new, old) in enumerate(zip(grid, self.shown)):
                if new != old and new in LETTERS and new:
                    self.reader.learn(self.vecs.get(i), new)
            self.shown = grid
        if any(not grid[i] for i in self.centres):
            self.say("Type the missing letter(s), then press right ⌥ again.")
            return
        size = self.size_var.get()
        words = solve(grid, size, self.trie, STEPS_PER_TILE * self.delay_var.get() / 1000)
        done = self.done.setdefault(tuple(grid), set())
        if not done:
            self.deadline = time.time() + ROUND_SECONDS
        todo = [(w, p) for w, p in words if w not in done]
        if not todo or time.time() > self.deadline:
            done.clear()
            self.deadline = time.time() + ROUND_SECONDS
            todo = words
        self.stop.clear()
        self.paused.clear()
        self.delay = self.delay_var.get() / 1000
        self.worker = threading.Thread(target=self.play, args=(todo, done, dict(self.centres)),
                                       daemon=True)
        self.worker.start()

    def play(self, words, done, centres):
        interrupted = lambda: (self.stop.is_set() or self.paused.is_set()
                               or time.time() > self.deadline)
        # a single click so iPhone Mirroring has focus
        first = next(iter(centres.values()))
        swipe([first], 0, self.stop.is_set)
        time.sleep(0.2)
        total = i = 0
        while i < len(words) and not self.stop.is_set() and time.time() <= self.deadline:
            if self.paused.is_set():
                time.sleep(0.05)
                continue
            word, path = words[i]
            if swipe([centres[c] for c in path], self.delay, interrupted):
                done.add(word)
                total += score(word)
                i += 1
                self.say(f"{word}   {i}/{len(words)} words, {total} pts")
                time.sleep(GAP)
        self.say(f"Finished: {i} words, {total} pts (if all accepted).")

    def halt(self):
        self.stop.set()
        self.paused.clear()

    def poll(self):
        for code, action in ((TOGGLE_KEY, self.toggle), (STOP_KEY, self.halt)):
            down = bool(key_down(code))
            was, self.keys[code] = self.keys[code], down
            if down and not was:
                action()
        if self.worker and self.worker.is_alive():
            self.delay = self.delay_var.get() / 1000
            label = "Resume (right ⌥)" if self.paused.is_set() else "Pause (right ⌥)"
        else:
            label = "Start (right ⌥)"
        self.toggle_btn.config(text=label)
        if self.message:
            self.status.config(text=self.message)
        self.root.after(30, self.poll)

    def run(self):
        self.root.after(30, self.poll)
        self.root.after(400, self.select)
        self.root.mainloop()
        self.halt()
        if self.worker:
            self.worker.join(timeout=1)


if __name__ == "__main__":
    request_permissions()
    App().run()
