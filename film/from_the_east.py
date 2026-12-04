#!/usr/bin/env python3
"""
GOD'S COMING FROM THE EAST
A film computed from the lesson EA Step 5-10.

Every picture and every sound is calculated by this one program. There is no camera,
no footage, no image generator and no recorded audio. The only things it reads are an
open-license typeface (EB Garamond) and a public-domain coastline mask (Natural Earth).

All wording on screen comes from the lesson text and the verses as the lesson prints them.

    python3 from_the_east.py                       full film -> out/gods_coming_from_the_east.mp4
    python3 from_the_east.py --still 31.5          one frame at 31.5 s -> out/still_031.50.png
    python3 from_the_east.py --sheet 0:26:2        contact sheet of frames every 2 s
    python3 from_the_east.py --scale 0.25 --fps 10 quick small preview of the whole film

Needs Python 3 with numpy and Pillow, and ffmpeg for the full film.
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_ROMAN = os.path.join(HERE, "assets", "fonts", "EBGaramond-Roman.ttf")
FONT_ITALIC = os.path.join(HERE, "assets", "fonts", "EBGaramond-Italic.ttf")
LAND_PNG = os.path.join(HERE, "assets", "map", "land_8192.png")
OUT = os.path.join(HERE, "out")

FPS = 30
FILM = 194.0   # length of the film, seconds
DUR = 166.0    # length of the lesson's own story inside it (see story() below)

# Scene boundaries in seconds. The score has a 2 s pickup and then 4 s bars,
# so every boundary below falls on a bar line.
T_WINDS, T_QUESTION, T_REV7, T_SIGN, T_EAGLE, T_WATER, T_KOREA, T_END, T_CARD = (
    0.0, 10.0, 26.0, 46.0, 70.0, 86.0, 106.0, 130.0, 158.0)

CARD_T = 182.0   # film time at which the closing card begins


def story(t):
    """Film time -> story time.

    The picture follows the lesson. Three passages from the truth books are let in beside it:
    Eze 43:2 with the Greek of Rev 7:2, Mt 24:27, and a closing line. While each one is on
    screen the story slows to a stop and then picks up again, so nothing jumps.
    """
    return (t - 12.0 * ss(31.5, 49.5, t) - 12.0 * ss(75.9, 93.9, t) - 4.0 * ss(184.0, 190.0, t))


def fwd(ts):
    """Story time -> film time."""
    return float(np.interp(ts, _TS, _TT))


PLACES = {  # latitude, longitude
    "bethlehem": (31.70, 35.20),
    "patmos": (37.31, 26.55),
    "israel": (31.78, 35.22),
    "korea": (36.6, 127.9),
}


# ----------------------------------------------------------------------------- helpers

def clamp(x, a=0.0, b=1.0):
    return np.minimum(np.maximum(x, a), b)


def ss(a, b, x):
    """Smoothstep from a to b (works when a > b too)."""
    t = clamp((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def unit_ll(lat_deg, lon_deg):
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


def box_blur(a, r):
    r = int(r)
    if r < 1:
        return a
    for ax in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax, dtype=np.float64)
        n = a.shape[ax]
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax)
        lo = np.take(c, np.arange(0, n), axis=ax)
        a = ((hi - lo) / (2 * r + 1)).astype(np.float32)
    return a


def gblur(a, sigma):
    """Gaussian blur approximated by three box blurs."""
    r = int(round((math.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0))
    if r < 1:
        return a
    for _ in range(3):
        a = box_blur(a, r)
    return a


def fblur(a, sigma):
    """Fast blur for full-frame layers: small blurs by a 3-tap kernel, wide ones at reduced size."""
    if sigma < 1.7:
        for _ in range(max(1, int(round(2.0 * sigma * sigma)))):
            b = a.copy()
            b[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
            a = b.copy()
            a[:, 1:-1] = 0.25 * b[:, :-2] + 0.5 * b[:, 1:-1] + 0.25 * b[:, 2:]
        return a
    q = 4 if sigma >= 6.0 else 2
    H, W = a.shape[:2]
    if H % q or W % q or a.ndim != 2:
        return gblur(a, sigma)
    small = a.reshape(H // q, q, W // q, q).mean(axis=(1, 3))
    return resize(gblur(small, sigma / q), W, H)


def resize(a, w, h):
    """Bilinear resize of a float array (H, W) or (H, W, C)."""
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((w, h), Image.BILINEAR))
    return np.stack([resize(a[..., k], w, h) for k in range(a.shape[2])], axis=-1)


_TT = np.linspace(0.0, FILM, 19401)
_TS = story(_TT)


class Noise:
    """Tileable value noise in 2D and 3D."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.n2 = 256
        self.t2 = rng.random((256, 256), dtype=np.float32)
        self.n3 = 64
        self.t3 = rng.random((64, 64, 64), dtype=np.float32)

    def v2(self, x, y):
        n = self.n2
        xi = np.floor(x).astype(np.int64)
        yi = np.floor(y).astype(np.int64)
        fx = (x - xi).astype(np.float32)
        fy = (y - yi).astype(np.float32)
        fx = fx * fx * (3 - 2 * fx)
        fy = fy * fy * (3 - 2 * fy)
        x0, x1, y0, y1 = xi % n, (xi + 1) % n, yi % n, (yi + 1) % n
        t = self.t2
        a, b, c, d = t[y0, x0], t[y0, x1], t[y1, x0], t[y1, x1]
        return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy

    def fbm2(self, x, y, octaves=5, gain=0.5):
        s, amp, tot = 0.0, 1.0, 0.0
        for _ in range(octaves):
            s = s + amp * self.v2(x, y)
            tot += amp
            x = x * 2.0 + 17.3
            y = y * 2.0 + 9.1
            amp *= gain
        return s / tot

    def v3(self, x, y, z):
        n = self.n3
        xi = np.floor(x).astype(np.int64)
        yi = np.floor(y).astype(np.int64)
        zi = np.floor(z).astype(np.int64)
        fx = (x - xi).astype(np.float32)
        fy = (y - yi).astype(np.float32)
        fz = (z - zi).astype(np.float32)
        fx = fx * fx * (3 - 2 * fx)
        fy = fy * fy * (3 - 2 * fy)
        fz = fz * fz * (3 - 2 * fz)
        x0, x1, y0, y1, z0, z1 = xi % n, (xi + 1) % n, yi % n, (yi + 1) % n, zi % n, (zi + 1) % n
        t = self.t3
        c00 = lerp(t[z0, y0, x0], t[z0, y0, x1], fx)
        c10 = lerp(t[z0, y1, x0], t[z0, y1, x1], fx)
        c01 = lerp(t[z1, y0, x0], t[z1, y0, x1], fx)
        c11 = lerp(t[z1, y1, x0], t[z1, y1, x1], fx)
        return lerp(lerp(c00, c10, fy), lerp(c01, c11, fy), fz)

    def fbm3(self, x, y, z, octaves=5, gain=0.5):
        s, amp, tot = 0.0, 1.0, 0.0
        for _ in range(octaves):
            s = s + amp * self.v3(x, y, z)
            tot += amp
            x, y, z = x * 2.0 + 11.7, y * 2.0 + 5.3, z * 2.0 + 23.1
            amp *= gain
        return s / tot


class Cfg:
    def __init__(self, scale=1.0, fps=FPS):
        self.s = scale
        self.W = int(round(1920 * scale / 2)) * 2
        self.H = int(round(1080 * scale / 2)) * 2
        self.fps = fps


# ----------------------------------------------------------------------------- picture finishing

def aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


class Finish:
    """Bloom, vignette, film tone curve and grain."""

    def __init__(self, cfg):
        self.cfg = cfg
        W, H = cfg.W, cfg.H
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2
        self.vig = (1.0 - 0.22 * r2)[..., None].astype(np.float32)
        rng = np.random.default_rng(5)
        self.grain = rng.normal(0, 1, (H, W)).astype(np.float32)

    def __call__(self, hdr, frame_no, exposure=1.0, bloom=0.55):
        cfg = self.cfg
        W, H = cfg.W, cfg.H
        q = 4
        small = hdr[: H // q * q, : W // q * q].reshape(H // q, q, W // q, q, 3).mean(axis=(1, 3))
        bright = np.maximum(small - 0.9, 0.0)
        bright = bright / (1.0 + 0.02 * bright)
        g1 = gblur(bright, 2.5 * cfg.s * 4 / q)
        g2 = gblur(bright, 11.0 * cfg.s * 4 / q)
        g3 = gblur(bright, 36.0 * cfg.s * 4 / q)
        glow = resize(g1 * 0.5 + g2 * 0.35 + g3 * 0.25, W, H)
        x = (hdr + bloom * glow) * self.vig * exposure
        x = aces(x) ** (1.0 / 2.2)
        k = (frame_no * 7919) % (W * H)
        g = np.roll(self.grain.ravel(), k).reshape(H, W)
        x += (g * 0.008)[..., None]
        return x


# ----------------------------------------------------------------------------- typography

IVORY = np.array([0.97, 0.94, 0.88], np.float32)
GOLD = np.array([1.0, 0.80, 0.44], np.float32)
DIMGOLD = np.array([0.86, 0.70, 0.42], np.float32)


def parse_line(s):
    """'from the *east*,' -> pieces [text, gold, word_index] plus the plain text."""
    pieces, plain, cur, gold, word = [], "", "", False, 0
    start = 0
    for ch in s:
        if ch == "*":
            if cur:
                pieces.append([cur, gold, word, start])
                cur = ""
            gold = not gold
            start = len(plain)
            continue
        if ch == " ":
            if cur:
                pieces.append([cur, gold, word, start])
                cur = ""
            plain += " "
            word += 1
            start = len(plain)
            continue
        if not cur:
            start = len(plain)
        cur += ch
        plain += ch
    if cur:
        pieces.append([cur, gold, word, start])
    return pieces, plain, word + 1


class Type:
    def __init__(self, cfg):
        self.cfg = cfg
        self.fonts = {}
        self.masks = {}
        self.layouts = {}

    def font(self, italic, size, weight):
        key = (italic, int(round(size)), int(weight))
        f = self.fonts.get(key)
        if f is None:
            f = ImageFont.truetype(FONT_ITALIC if italic else FONT_ROMAN, key[1],
                                   layout_engine=ImageFont.Layout.BASIC)
            try:
                f.set_variation_by_axes([key[2]])
            except Exception:
                pass
            self.fonts[key] = f
        return f

    def mask(self, text, italic, size, weight, tracking=0.0):
        """Alpha mask of a piece of text. Returns (alpha, pad, baseline_y, advance)."""
        key = (text, italic, int(round(size)), int(weight), round(tracking, 3))
        m = self.masks.get(key)
        if m is None:
            f = self.font(italic, size, weight)
            pad = int(size * 0.45) + 3
            asc, desc = f.getmetrics()
            if tracking:
                widths = [f.getlength(ch) for ch in text]
                total = sum(widths) + tracking * size * (len(text) - 1)
            else:
                total = f.getlength(text)
            img = Image.new("L", (int(total + 2 * pad + 2), asc + desc + 2 * pad), 0)
            d = ImageDraw.Draw(img)
            if tracking:
                x = float(pad)
                for ch, cw in zip(text, widths):
                    d.text((x, pad), ch, font=f, fill=255)
                    x += cw + tracking * size
            else:
                d.text((pad, pad), text, font=f, fill=255)
            a = np.asarray(img, np.float32) / 255.0
            glow = gblur(a, max(1.0, size * 0.11))
            shadow = gblur(a, max(1.5, size * 0.16))
            m = (a, glow, shadow, pad, pad + asc, total)
            self.masks[key] = m
        return m

    @staticmethod
    def put(frame, alpha, x, y, color, opacity, mode="over"):
        """Composite an alpha mask with its top-left at (x, y)."""
        H, W = frame.shape[:2]
        h, w = alpha.shape
        x, y = int(round(x)), int(round(y))
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 <= x0 or y1 <= y0 or opacity <= 0.002:
            return
        a = alpha[y0 - y:y1 - y, x0 - x:x1 - x, None] * opacity
        region = frame[y0:y1, x0:x1]
        if mode == "add":
            region += a * color
        else:
            region *= (1.0 - a)
            region += a * color

    def width(self, text, size, italic=False, weight=500, tracking=0.0):
        size = size * self.cfg.s
        _, plain, _ = parse_line(text)
        f = self.font(italic, size, weight)
        if tracking:
            return sum(f.getlength(ch) for ch in plain) + tracking * size * (len(plain) - 1)
        return f.getlength(plain)

    def line(self, frame, text, cx, base_y, size, opacity, italic=False, weight=500, tracking=0.0,
             color=IVORY, t=None, t0=0.0, dt=0.07, align="center", glow=0.0):
        """Draw one line with *gold* markup, revealed word by word after t0."""
        size = size * self.cfg.s
        key = (text, italic, int(round(size)), weight, round(tracking, 3))
        lay = self.layouts.get(key)
        if lay is None:
            pieces, plain, nwords = parse_line(text)
            f = self.font(italic, size, weight)
            if tracking:
                def adv(sub):
                    return sum(f.getlength(ch) for ch in sub) + tracking * size * len(sub)
                total = adv(plain) - tracking * size
            else:
                adv = f.getlength
                total = adv(plain)
            items = [(p[0], p[1], p[2], adv(plain[:p[3]])) for p in pieces]
            lay = (items, total, nwords)
            self.layouts[key] = lay
        items, total, _ = lay
        x_left = cx - total / 2.0 if align == "center" else (cx if align == "left" else cx - total)
        for txt, is_gold, widx, x_off in items:
            o = opacity
            if t is not None:
                o = o * float(ss(0.0, 0.42, t - (t0 + widx * dt)))
            if o <= 0.002:
                continue
            a, g, sh, pad, base, _ = self.mask(txt, italic, size, weight, tracking)
            px, py = x_left + x_off - pad, base_y - base
            self.put(frame, sh, px, py + 2 * self.cfg.s, np.zeros(3, np.float32), 0.85 * o)
            col = GOLD if is_gold else color
            if is_gold or glow > 0:
                self.put(frame, g, px, py, col, (0.55 if is_gold else glow) * o, mode="add")
            self.put(frame, a, px, py, col, o)
        return total


# ----------------------------------------------------------------------------- the on-screen words
# kind: v = verse (italic), s = the lesson's own explanation (roman), b = large statement

CUES = [
    (2.8, 9.5, "v", ["After this I saw four angels standing at the four corners of the earth,",
                     "holding back the four winds of the earth . . ."], "Rev 7:1"),
    (10.4, 14.0, "s", ["The Bible prophesies the location",
                       "where the Savior will appear."], None),
    (14.3, 19.0, "s", ["According to the prophecy in Micah, Jesus was born",
                       "in *Bethlehem* when He came the first time."], "Mic 5:2"),
    (19.3, 22.6, "s", ["But what does the Bible prophesy",
                       "about the place where Jesus comes again?"], None),
    (26.6, 32.6, "v", ["Then I saw another angel coming up from the *east*,",
                       "having the seal of the living God."], "Rev 7:2"),
    # from the truth books: The Mystery of God and the Spring of the Water of Life, ch. 33, p. 212
    (33.0, 37.6, "v", ["and I saw the glory of the God of Israel coming from the *east*."], "Eze 43:2"),
    # The Last Plagues and the Seal of God, ch. 15, p. 68
    (38.0, 44.6, "s", ["In the original Greek text written by the Apostle John, it is written:",
                       "\u201c... ascending from the *rising of the sun*.\u201d"],
     "The Last Plagues and the Seal of God, ch. 15"),
    (45.0, 52.0, "v", ["\u201cDo not harm the land or the sea or the trees",
                       "until we put a seal on the foreheads",
                       "of the servants of our God.\u201d"], "Rev 7:3"),
    (52.4, 57.6, "s", ["Before the final disaster, God seals His people.",
                       "This final work of salvation begins from the *east*."], None),
    (58.4, 61.4, "s", ["Before the sealing work starts, there is a clear sign."], None),
    (61.8, 69.0, "v", ["The *sun* turned black like sackcloth made of goat hair,",
                       "the whole *moon* turned blood red,",
                       "and the *stars* in the sky fell to earth . . ."], "Rev 6:12-13"),
    (69.4, 75.2, "v", ["\u2018the *sun* will be darkened, and the *moon* will not give its light;",
                       "the *stars* will fall from the sky . . .\u2019"], "Mt 24:29"),
    (75.6, 78.6, "s", ["Who comes when this sign appears?",
                       "The Son of Man, Jesus, at His second coming."], "Mt 24:30"),
    # The Mystery of God and the Spring of the Water of Life, ch. 16, pp. 115-117
    (79.0, 85.4, "v", ["For as lightning that comes from the *east* is visible even in the west,",
                       "so will be the coming of the Son of Man."], "Mt 24:27"),
    (85.8, 90.4, "s", ["\u201cThis verse testifies that the truth is to come",
                       "from the *east* in the last days.\u201d"],
     "The Mystery of God and the Spring of the Water of Life, ch. 16"),
    (90.9, 93.7, "s", ["The sealing work is carried out",
                       "by the *Second Coming Jesus*."], None),
    (94.6, 101.6, "v", ["From the *east* I summon a bird of prey [an eagle, NET];",
                        "from a far-off land, *a man* to fulfill my purpose."], "Isa 46:11"),
    (102.0, 104.8, "s", ["This man is represented as a bird of prey."], None),
    (105.2, 109.7, "s", ["And the Bible describes God as an eagle",
                         "who is with His people and saves them."], "Ex 19:4; Dt 32:11-12"),
    (110.4, 114.4, "v", ["Who has stirred up one from the *east*,",
                         "calling him in righteousness to his service?"], "Isa 41:2"),
    (114.8, 122.2, "v", ["I will make rivers flow on barren heights,",
                         "and springs within the valleys.",
                         "I will turn the desert into pools of water,",
                         "and the parched ground into springs."], "Isa 41:18"),
    (122.6, 126.5, "s", ["Such miracles occur only when God,",
                         "the source of the water of life, comes to this earth."], None),
    (126.8, 129.7, "s", ["God will come as *a man from a far-off land* in the east."], None),
    (130.4, 134.4, "s", ["At His first coming, Jesus came from Israel,",
                         "not from a far-off land in the east."], None),
    (134.8, 139.2, "s", ["John saw his revelation on the island of Patmos.",
                         "Isaiah saw his revelation in the land of Israel."], None),
    (139.6, 143.2, "s", ["The Republic of *Korea* lies to the east of both."], None),
    (143.6, 148.4, "s", ["The east must be the place where God\u2019s sealing work begins.",
                         "The seal of God is the *Passover of the new covenant*."], None),
    (148.8, 153.5, "s", ["The truth of the Passover was revealed again from *Korea*.",
                         "It did not come from India, China, or Japan."], None),
    (154.6, 159.2, "s", ["Jesus has come again from the Republic of Korea,",
                         "the land in the east."], None),
    (159.6, 165.0, "s", ["He places the seal of God upon us",
                         "and offers us the eternal water of life."], None),
    (165.4, 171.0, "b", ["*Christ Ahnsahnghong* is the Second Coming Jesus",
                         "who has appeared from the east."], None),
    (171.4, 175.0, "s", ["Let us receive Christ Ahnsahnghong and be saved."], None),
    (175.4, 181.4, "s", ["Let us boldly proclaim to all people",
                         "that God has come from the east as the Savior."], None),
]

# The chain of the lesson: each section settles one thing. Times are film time.
LEDGER = [
    (56.0, "THE EAST"),
    (92.0, "THE SECOND COMING JESUS"),
    (127.6, "A MAN FROM A FAR-OFF LAND"),
    (150.0, "KOREA"),
    (166.4, "CHRIST AHNSAHNGHONG"),
]

TITLE = "GOD’S COMING FROM THE *EAST*"


def draw_words(ty, frame, t):
    cfg = ty.cfg
    W, H, S = cfg.W, cfg.H, cfg.s
    cx = W / 2.0
    for t0, t1, kind, lines, ref in CUES:
        if t < t0 - 0.05 or t > t1 + 0.05:
            continue
        fade = float(ss(t1, t1 - 0.5, t))
        size = {"v": 48, "s": 46, "b": 60}[kind]
        lh = size * 1.30 * S
        n = len(lines)
        nwords = sum(len(l.replace("*", "").split()) for l in lines)
        dt = min(0.085, (t1 - t0) * 0.30 / max(nwords, 1))
        base_last = 0.882 * H if ref else 0.905 * H
        foot(frame, base_last - n * lh - 40 * S, SCRIM[0] * fade * float(ss(t0 - 0.1, t0 + 0.7, t)))
        widx = 0
        for i, text in enumerate(lines):
            by = base_last - (n - 1 - i) * lh
            ty.line(frame, text, cx, by, size, fade, italic=(kind == "v"),
                    weight=600 if kind == "b" else 500, t=t, t0=t0 + widx * dt, dt=dt)
            widx += len(text.replace("*", "").split())
        if ref:
            o = fade * float(ss(0.25, 0.9, t - t0))
            ty.line(frame, ref.upper(), cx, 0.928 * H, 23, o, weight=600, tracking=0.16, color=DIMGOLD)

    # title card
    if 22.7 < t < 26.2:
        o = float(ss(22.9, 23.9, t) * ss(26.0, 25.4, t))
        ty.line(frame, TITLE, cx, 0.535 * H, 66, o, weight=500, tracking=0.19, t=t, t0=22.9, dt=0.16, glow=0.25)
        rule = float(ss(23.3, 24.9, t))
        draw_rule(frame, cx, 0.585 * H, 620 * S * rule, o, S)

    # the chain along the bottom
    if t > LEDGER[0][0] - 0.1 and t < CARD_T + 0.5:
        size, track = 21, 0.20
        f = ty.font(False, size * S, 600)
        gap = 58 * S
        widths = []
        for _, label in LEDGER:
            widths.append(sum(f.getlength(ch) for ch in label) + track * size * S * (len(label) - 1))
        total = sum(widths) + gap * (len(LEDGER) - 1)
        x = cx - total / 2.0
        out = float(ss(CARD_T + 0.4, CARD_T - 0.4, t))
        for (ta, label), w in zip(LEDGER, widths):
            a = float(ss(ta, ta + 0.8, t))
            if a > 0:
                fresh = float(ss(ta + 5.0, ta + 0.6, t))
                final = float(ss(LEDGER[-1][0] + 0.8, LEDGER[-1][0] + 2.4, t))
                hot = max(fresh, final)
                col = lerp(IVORY * 0.62, GOLD, hot)
                ty.line(frame, label, x, 0.969 * H, size, a * out * lerp(0.75, 1.0, hot), weight=600,
                        tracking=track, color=col, align="left", glow=0.35 * hot)
                if label != LEDGER[-1][1]:
                    nxt = LEDGER[[l for _, l in LEDGER].index(label) + 1][0]
                    b = float(ss(nxt, nxt + 0.8, t))
                    if b > 0:
                        dot = np.ones((max(2, int(3 * S)), max(2, int(3 * S))), np.float32)
                        Type.put(frame, dot, x + w + gap / 2 - 1.5 * S, 0.969 * H - 8 * S, DIMGOLD, 0.7 * b * out)
            x += w + gap


SCRIM = [0.45]


def foot(frame, y_top, opacity):
    """Darken the foot of the frame with a long soft gradient so words stay readable."""
    if opacity <= 0.002:
        return
    H = frame.shape[0]
    ya = int(max(y_top - 0.26 * H, 0))
    ys = np.arange(ya, H, dtype=np.float32)
    k = ss(y_top - 0.26 * H, y_top + 0.10 * H, ys) * opacity
    frame[ya:] *= (1.0 - k)[:, None, None]


def draw_rule(frame, cx, y, half_w, opacity, S):
    """A thin gold rule that grows from the right, the east side of the frame."""
    if half_w < 1 or opacity <= 0:
        return
    full = 620 * S
    x1 = int(cx + full)
    x0 = int(cx + full - 2 * half_w)
    yy = int(y)
    h = max(1, int(round(1.6 * S)))
    seg = frame[yy:yy + h, max(x0, 0):x1]
    if seg.size == 0:
        return
    w = seg.shape[1]
    ramp = np.linspace(0.0, 1.0, w, dtype=np.float32) ** 0.6
    a = (ramp * opacity)[None, :, None]
    seg *= (1 - a)
    seg += a * GOLD


# ----------------------------------------------------------------------------- the Earth

class Globe:
    """A lit Earth seen from space: land from a coastline mask, the rest is arithmetic."""

    def __init__(self, cfg):
        self.cfg = cfg
        land = np.asarray(Image.open(LAND_PNG).convert("L"))
        self.land = [land]
        im = Image.fromarray(land)
        for k in range(1, 4):
            self.land.append(np.asarray(im.resize((land.shape[1] >> k, land.shape[0] >> k), Image.BOX)))
        l2 = self.land[2].astype(np.float32) / 255.0
        bl = gblur(l2, 2.2)
        self.coast = np.exp(-((bl - 0.5) / 0.2) ** 2).astype(np.float32)
        # clouds and land texture: noise evaluated on the sphere, so there is no seam and no pinching
        nz = Noise(11)
        TH, TW = 1024, 2048
        la = (0.5 - (np.arange(TH) + 0.5) / TH) * math.pi
        lo = ((np.arange(TW) + 0.5) / TW) * 2 * math.pi - math.pi
        cl, sl = np.cos(la)[:, None], np.sin(la)[:, None]
        px, py, pz = cl * np.cos(lo)[None, :], cl * np.sin(lo)[None, :], sl * np.ones((1, TW))
        w = nz.fbm3(px * 2.1 + 3.0, py * 2.1 + 7.0, pz * 2.1 + 1.0, 3)
        f = nz.fbm3(px * 3.4 + 2.2 * w + 20.0, py * 3.4 + 2.2 * w + 20.0, pz * 5.2 + 20.0, 6, 0.56)
        self.clouds = ss(0.50, 0.74, f).astype(np.float32)
        self.detail = nz.fbm3(px * 9.0 + 40.0, py * 9.0 + 40.0, pz * 9.0 + 40.0, 5).astype(np.float32)
        rng = np.random.default_rng(3)
        self.stars = self._stars(rng)
        self.view = None

    def _stars(self, rng):
        cfg = self.cfg
        W, H = cfg.W, cfg.H
        n = int(1500)
        img = np.zeros((H, W, 3), np.float32)
        x = rng.random(n) * (W - 2)
        y = rng.random(n) * (H - 2)
        mag = rng.random(n) ** 5.0 * 1.5 + 0.03
        tint = np.stack([1.0 + 0.25 * rng.normal(0, 1, n) * 0, np.ones(n), np.ones(n)], 1)
        warm = rng.random(n)
        tint = np.stack([0.85 + 0.3 * warm, 0.9 + 0.1 * warm, 1.15 - 0.3 * warm], 1)
        xi, yi = x.astype(int), y.astype(int)
        fx, fy = x - xi, y - yi
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            np.add.at(img, (yi + dy, xi + dx), (mag * wgt)[:, None] * tint)
        soft = gblur(img, 0.9 * max(cfg.s, 0.6))
        return (img * 0.55 + soft * 1.6).astype(np.float32)

    @staticmethod
    def _sample(tex, lon, lat):
        TH, TW = tex.shape
        u = (lon + math.pi) / (2 * math.pi) * TW - 0.5
        v = (math.pi / 2 - lat) / math.pi * TH - 0.5
        u0 = np.floor(u).astype(np.int32)
        v0 = np.floor(v).astype(np.int32)
        fu = (u - u0).astype(np.float32)
        fv = (v - v0).astype(np.float32)
        u1 = (u0 + 1) % TW
        u0 = u0 % TW
        v1 = np.clip(v0 + 1, 0, TH - 1)
        v0 = np.clip(v0, 0, TH - 1)
        a = tex[v0, u0].astype(np.float32)
        b = tex[v0, u1].astype(np.float32)
        c = tex[v1, u0].astype(np.float32)
        d = tex[v1, u1].astype(np.float32)
        top = a + (b - a) * fu
        return top + ((c + (d - c) * fu) - top) * fv

    def render(self, cam, sun_ll, t=0.0, cloud_amt=1.0, night_gain=1.0, star_gain=1.0, sun_gain=1.0):
        """cam: dict(lon, lat, R [screen radius at 1080p], fov, cx, cy). Returns an HDR frame."""
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        tf = math.tan(math.radians(cam.get("fov", 12.0)) / 2.0)
        K = (H / 2.0) / tf
        R_px = cam["R"] * S
        dist = math.sqrt((K / R_px) ** 2 + 1.0)
        c = unit_ll(cam["lat"], cam["lon"])
        C = c * dist
        fwd = -c
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        cx, cy = cam.get("cx", 0.5) * W, cam.get("cy", 0.5) * H
        s = np.asarray(sun_ll, float) if len(sun_ll) == 3 else unit_ll(*sun_ll)
        self.view = dict(C=C, fwd=fwd, right=right, up=up, K=K, cx=cx, cy=cy, dist=dist, R_px=R_px, s=s)

        xs = ((np.arange(W, dtype=np.float32) + 0.5 - cx) / K)[None, :]
        ys = ((cy - (np.arange(H, dtype=np.float32) + 0.5)) / K)[:, None]
        dx = (fwd[0] + xs * right[0] + ys * up[0]).astype(np.float32)
        dy = (fwd[1] + xs * right[1] + ys * up[1]).astype(np.float32)
        dz = (fwd[2] + xs * right[2] + ys * up[2]).astype(np.float32)
        inv = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
        dx *= inv
        dy *= inv
        dz *= inv
        b = (C[0] * dx + C[1] * dy + C[2] * dz).astype(np.float32)
        m2 = np.float32(dist * dist) - b * b
        m = np.sqrt(np.maximum(m2, 0.0))
        pw = math.sqrt(dist * dist - 1.0) / K
        cover = np.clip((1.0 - m) / pw + 0.5, 0.0, 1.0)

        # sky: stars, drifting slowly
        shift = int(t * 1.2 * S)
        frame = np.roll(self.stars, -shift, axis=1) * star_gain

        # the thin shell of air around the limb
        near = (m < 1.35) & (b < 0)
        hh = np.maximum(m[near] - 1.0, 0.0)
        qx = C[0] - b[near] * dx[near]
        qy = C[1] - b[near] * dy[near]
        qz = C[2] - b[near] * dz[near]
        mq = np.maximum(m[near], 1e-4)
        muq = (qx * s[0] + qy * s[1] + qz * s[2]) / mq
        dayq = ss(0.03, 0.34, muq)
        twq = np.exp(-((muq - 0.085) / 0.045) ** 2)
        shell = np.exp(-hh / 0.011) * 1.0 + np.exp(-hh / 0.05) * 0.16
        halo = np.empty((hh.size, 3), np.float32)
        halo[:, 0] = shell * (0.16 * dayq + 1.30 * twq + 0.012)
        halo[:, 1] = shell * (0.42 * dayq + 0.50 * twq + 0.022)
        halo[:, 2] = shell * (1.00 * dayq + 0.16 * twq + 0.050)

        frame = frame * (1.0 - cover)[..., None]
        frame[near] += halo * (1.0 - cover[near])[:, None]

        # the surface
        hit = (m2 < 1.0) & (b < 0)
        bh = b[hit]
        th = -bh - np.sqrt(np.maximum(1.0 - m2[hit], 0.0))
        nx = C[0] + th * dx[hit]
        ny = C[1] + th * dy[hit]
        nzv = C[2] + th * dz[hit]
        lat = np.arcsin(np.clip(nzv, -1, 1))
        lon = np.arctan2(ny, nx)
        texels_per_px = (8192 / (2 * math.pi)) / R_px
        level = int(np.clip(math.floor(math.log2(max(texels_per_px, 1.0)) + 0.5), 0, 3))
        land = self._sample(self.land[level], lon, lat) / 255.0
        coast = self._sample(self.coast, lon, lat)
        det = self._sample(self.detail, lon, lat)
        cl = self._sample(self.clouds, lon + t * 0.004, lat) * cloud_amt

        mu = nx * s[0] + ny * s[1] + nzv * s[2]
        nv = -(nx * dx[hit] + ny * dy[hit] + nzv * dz[hit])
        day = ss(0.0, 0.36, mu)
        tw = np.exp(-((mu - 0.085) / 0.05) ** 2)
        warm = ss(0.0, 0.55, mu)
        sun_r, sun_g, sun_b = lerp(1.0, 1.0, warm), lerp(0.52, 0.96, warm), lerp(0.24, 0.90, warm)

        alat = np.abs(lat)
        dry = np.exp(-((alat - 0.42) / 0.20) ** 2)            # desert belts
        snow = ss(1.08, 1.25, alat + 0.25 * (det - 0.5))
        lr = lerp(0.13, 0.42, dry) * (0.7 + 0.6 * det)
        lg = lerp(0.19, 0.33, dry) * (0.7 + 0.6 * det)
        lb = lerp(0.08, 0.19, dry) * (0.7 + 0.6 * det)
        lr, lg, lb = lerp(lr, 0.85, snow), lerp(lg, 0.88, snow), lerp(lb, 0.92, snow)
        orr, og, ob = 0.012 + 0.01 * det, 0.055 + 0.02 * det, 0.150 + 0.04 * det
        ar, ag, ab = lerp(orr, lr, land), lerp(og, lg, land), lerp(ob, lb, land)
        k = day * 1.35
        r, g, bl_ = ar * k * sun_r, ag * k * sun_g, ab * k * sun_b

        night = (1.0 - day) * night_gain
        nl = land * (0.78 + 0.44 * det)
        r += night * (lerp(0.0030, 0.0150, nl) + coast * 0.016)
        g += night * (lerp(0.0055, 0.0180, nl) + coast * 0.026)
        bl_ += night * (lerp(0.0130, 0.0250, nl) + coast * 0.042)

        ca = np.clip(cl * 0.9, 0, 1)
        cr = day * 1.15 * sun_r + tw * 0.34 + (1 - day) * 0.010 * night_gain
        cg = day * 1.15 * sun_g + tw * 0.14 + (1 - day) * 0.012 * night_gain
        cb = day * 1.15 * sun_b + tw * 0.07 + (1 - day) * 0.018 * night_gain
        r, g, bl_ = lerp(r, cr, ca), lerp(g, cg, ca), lerp(bl_, cb, ca)

        # sun glint on the sea
        hx, hy, hz = s[0] - dx[hit], s[1] - dy[hit], s[2] - dz[hit]
        hn = 1.0 / np.sqrt(hx * hx + hy * hy + hz * hz)
        ndh = np.maximum((nx * hx + ny * hy + nzv * hz) * hn, 0.0)
        spec = ndh ** 260.0 * (1.0 - land) * (1.0 - ca) * day * 0.9
        r += spec * 1.0
        g += spec * 0.82
        bl_ += spec * 0.55

        rim = (1.0 - np.clip(nv, 0, 1)) ** 2.6
        r += rim * (0.16 * day + 1.05 * tw + 0.010)
        g += rim * (0.40 * day + 0.42 * tw + 0.020)
        bl_ += rim * (0.95 * day + 0.14 * tw + 0.050)

        cv = cover[hit]
        surf = np.stack([r, g, bl_], axis=1).astype(np.float32)
        frame[hit] = frame[hit] * (1.0 - cv)[:, None] + surf * cv[:, None]

        self._sun(frame, cover, sun_gain)
        return frame

    def _sun(self, frame, cover, gain):
        v = self.view
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        s, C, dist = v["s"], v["C"], v["dist"]
        sz = float(s @ v["fwd"])
        if sz <= 0.05 or gain <= 0:
            return
        sx = v["cx"] + float(s @ v["right"]) / sz * v["K"]
        sy = v["cy"] - float(s @ v["up"]) / sz * v["K"]
        if sx < -900 * S or sx > W + 900 * S:
            return
        bs = float(C @ s)
        ms = math.sqrt(max(dist * dist - bs * bs, 0.0))
        vis = float(ss(1.0, 1.045, ms)) if bs < 0 else 1.0
        if vis <= 0:
            return
        low = float(ss(1.0, 1.12, ms))
        col = np.array([1.0, lerp(0.50, 0.86, low), lerp(0.20, 0.62, low)], np.float32)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        ddx, ddy = (x - sx) / S, (y - sy) / S
        r2 = ddx * ddx + ddy * ddy
        I = 70.0 * np.exp(-r2 / (8.0 ** 2))
        I += 2.6 / (1.0 + r2 / (26.0 ** 2)) ** 1.5
        I += 0.17 / (1.0 + r2 / (170.0 ** 2))
        I += 0.9 * np.exp(-(ddy / 2.6) ** 2) / (1.0 + (ddx / 150.0) ** 2) ** 1.5
        I *= vis * gain * (1.0 - 0.82 * cover)
        frame += I[..., None] * col

    def dir_from_screen(self, cam, x, y):
        """Direction in space seen at a 1080p screen position, for a given camera."""
        cfg = self.cfg
        tf = math.tan(math.radians(cam.get("fov", 12.0)) / 2.0)
        K = 540.0 / tf
        c = unit_ll(cam["lat"], cam["lon"])
        fwd = -c
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        d = fwd + (x - cam.get("cx", 0.5) * 1920.0) / K * right + (cam.get("cy", 0.5) * 1080.0 - y) / K * up
        return d / np.linalg.norm(d)

    def project(self, lat, lon):
        """Project places on the globe to the screen. Returns x, y, visible."""
        v = self.view
        la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
        p = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
        rel = p - v["C"]
        z = rel @ v["fwd"]
        x = v["cx"] + (rel @ v["right"]) / z * v["K"]
        y = v["cy"] - (rel @ v["up"]) / z * v["K"]
        vis = (p @ v["C"]) > 1.0
        return x, y, vis


# ----------------------------------------------------------------------------- the four winds

class Winds:
    """Four storms, one at each corner of the frame, pressing on an unseen wall around the Earth."""

    def __init__(self, cfg, n_per=3400, seed=7):
        rng = np.random.default_rng(seed)
        N = 4 * n_per
        self.cfg = cfg
        self.corner = np.repeat(np.arange(4), n_per)
        arm = rng.integers(0, 3, N)
        self.th0 = (arm * (2 * math.pi / 3) + rng.normal(0, 0.80, N)).astype(np.float32)
        self.tau = rng.random(N).astype(np.float32)
        self.rate = rng.uniform(0.6, 1.4, N).astype(np.float32)
        self.ph = (rng.random((N, 2)) * 2 * math.pi).astype(np.float32)
        self.bright = (rng.uniform(0.2, 1.0, N) ** 3).astype(np.float32)
        self.spin = np.where((self.corner == 0) | (self.corner == 3), 1.0, -1.0).astype(np.float32)

    def draw(self, frame, t, center, R_hold, gain=1.0):
        """t = seconds since the winds began. They are stopped at t = 2."""
        if gain <= 0:
            return
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        gx, gy = center
        Rv = 0.56 * H
        corners = np.array([[0.0, 0.0], [W, 0.0], [0.0, H], [W, H]], np.float32)
        dirs = corners - np.array([gx, gy], np.float32)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        reach = R_hold + 0.96 * Rv
        if t < 2.0:
            u = t / 2.0
            reach += 640.0 * S * (1.0 - u) ** 1.8
        else:
            reach += 22.0 * S * math.exp(-(t - 2.0) * 2.6) * math.cos((t - 2.0) * 13.0)
        V = np.array([gx, gy], np.float32) + dirs * reach
        vx, vy = V[self.corner, 0], V[self.corner, 1]
        held = float(ss(1.9, 2.3, t))
        K = 22
        acc = np.zeros(H * W, np.float32)
        for j in range(K):
            tj = t - j * 0.015
            q = (self.tau + tj * 0.055 * self.rate) % 1.0
            r = Rv * (1.0 - 0.93 * q) ** 0.85
            r = r * (1.0 + 0.07 * np.sin(3.0 * self.th0 + 1.3 * tj + self.ph[:, 0]))
            om = 0.42 * (Rv / (r + 0.22 * Rv)) ** 0.9
            th = self.th0 + self.spin * (1.15 * np.log(Rv / r) + om * tj + 0.45 * tj)
            shake = held * 1.5 * S
            x = vx + r * np.cos(th) + shake * np.sin(2 * math.pi * 5.3 * tj + self.ph[:, 0])
            y = vy + r * np.sin(th) * 0.92 + shake * np.sin(2 * math.pi * 4.7 * tj + self.ph[:, 1])
            # nothing passes the wall: what would cross it is pressed back along it
            rx, ry = x - gx, y - gy
            rr = np.sqrt(rx * rx + ry * ry) + 1e-6
            push = np.where(rr < R_hold, (R_hold + (R_hold - rr) * 0.22) / rr, 1.0)
            x, y = gx + rx * push, gy + ry * push
            a = self.bright * (np.sin(math.pi * q) ** 0.6) * (0.30 + 0.70 * (1.0 - r / Rv)) * (1.0 - j / K) ** 1.3
            ok = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
            x, y, a = x[ok], y[ok], a[ok]
            xi, yi = x.astype(np.int64), y.astype(np.int64)
            fx, fy = x - xi, y - yi
            base = yi * W + xi
            acc += np.bincount(base, a * (1 - fx) * (1 - fy), H * W).astype(np.float32)
            acc += np.bincount(base + 1, a * fx * (1 - fy), H * W).astype(np.float32)
            acc += np.bincount(base + W, a * (1 - fx) * fy, H * W).astype(np.float32)
            acc += np.bincount(base + W + 1, a * fx * fy, H * W).astype(np.float32)
        acc = acc.reshape(H, W)
        soft = fblur(acc, 1.0 * S) * 0.85 + fblur(acc, 18.0 * S) * 1.1
        col = np.array([0.50, 0.62, 0.86], np.float32) * (3.4 * gain)
        frame += soft[..., None] * col
        if 2.0 <= t < 4.5:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
            age = t - 2.0
            ring = np.exp(-((d - R_hold - 14.0 * S * age) / (2.2 * S * (1.0 + 1.2 * age))) ** 2)
            frame += (ring * (0.75 * math.exp(-age * 2.4) * gain))[..., None] * np.array([0.55, 0.72, 1.0], np.float32)


# ----------------------------------------------------------------------------- scenes

def splat(acc, x, y, a, W, H):
    """Add weighted points into a flat accumulation buffer with bilinear weights."""
    ok = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
    x, y, a = x[ok], y[ok], a[ok]
    xi, yi = x.astype(np.int64), y.astype(np.int64)
    fx, fy = x - xi, y - yi
    base = yi * W + xi
    acc += np.bincount(base, a * (1 - fx) * (1 - fy), H * W).astype(np.float32)
    acc += np.bincount(base + 1, a * fx * (1 - fy), H * W).astype(np.float32)
    acc += np.bincount(base + W, a * (1 - fx) * fy, H * W).astype(np.float32)
    acc += np.bincount(base + W + 1, a * fx * fy, H * W).astype(np.float32)


class Sign:
    """Rev 6:12-13 and Mt 24:29: the sun, the moon and the stars."""

    def __init__(self, cfg):
        self.cfg = cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        rng = np.random.default_rng(41)
        n = 170
        self.x = (rng.random(n) * W).astype(np.float32)
        self.y = (rng.random(n) * H * 0.78).astype(np.float32)
        self.b = rng.uniform(0.5, 1.8, n).astype(np.float32)
        self.ts = (54.5 + rng.random(n) ** 0.8 * 3.4).astype(np.float32)
        self.vx = (rng.uniform(-90, -15, n) * S).astype(np.float32)
        self.nz = Noise(31)
        self.bolts = [self.bolt(seed) for seed in (3, 11, 21)]

    BOLTS = ((79.4, 1.0), (81.0, 0.8), (83.2, 0.55))   # film time, strength

    def bolt(self, seed):
        """One stroke of lightning running from the east edge of the frame to the west."""
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        rng = np.random.default_rng(seed)

        def crack(p0, p1, rough, rounds):
            pts = [p0, p1]
            for _ in range(rounds):
                out = [pts[0]]
                for a, b in zip(pts[:-1], pts[1:]):
                    out.append(((a[0] + b[0]) / 2 + rng.normal(0, rough * 0.25), (a[1] + b[1]) / 2 + rng.normal(0, rough)))
                    out.append(b)
                pts = out
                rough *= 0.55
            return np.array(pts)

        main = crack((1.05 * W, rng.uniform(0.16, 0.30) * H), (-0.05 * W, rng.uniform(0.34, 0.50) * H), 0.085 * H, 7)
        strokes = [(main, 1.0, 0.0, 1.0)]
        for _ in range(5):
            i = int(rng.integers(12, len(main) - 20))
            end = (main[i, 0] - rng.uniform(0.08, 0.22) * W, main[i, 1] + rng.uniform(0.08, 0.30) * H)
            s0 = i / (len(main) - 1)
            strokes.append((crack(tuple(main[i]), end, 0.035 * H, 5), 0.45, s0, s0 + 0.25))
        xs, ys, ws, ss_ = [], [], [], []
        for pts, wgt, s0, s1 in strokes:
            seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
            n = max(int(seg.sum() / max(1.2 * S, 0.6)), 2)
            u = np.linspace(0.0, 1.0, n)
            cum = np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum()
            xs.append(np.interp(u, cum, pts[:, 0]))
            ys.append(np.interp(u, cum, pts[:, 1]))
            ws.append(np.full(n, wgt) * (1.0 - 0.6 * u * (wgt < 1.0)))
            ss_.append(s0 + (s1 - s0) * u)
        return (np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32),
                np.concatenate(ws).astype(np.float32), np.concatenate(ss_).astype(np.float32))

    def draw(self, frame, t, tc):
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        nz = self.nz
        # ---- sun
        cx, cy, R = 0.31 * W, 0.37 * H, 150.0 * S
        x0, x1 = int(max(cx - 3.4 * R, 0)), int(min(cx + 3.4 * R, W))
        y0, y1 = int(max(cy - 3.4 * R, 0)), int(min(cy + 3.4 * R, H))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = (xx - cx) / R, (yy - cy) / R
        d = np.sqrt(dx * dx + dy * dy)
        kg = float(ss(50.2, 52.8, t))
        kl = ss(0.0, 1.0, kg * 2.2 - 0.6 - 0.3 * (dx + dy))
        inside = ss(1.0 + 1.5 / R, 1.0 - 1.5 / R, d)
        ld = 0.55 + 0.45 * np.sqrt(np.maximum(1.0 - d * d, 0.0))
        u = (xx * 0.819 - yy * 0.574) / S
        v = (xx * 0.574 + yy * 0.819) / S
        wob = 2.2 * (nz.fbm2(u * 0.02, v * 0.02, 3) - 0.5) * 6.0
        w1 = np.abs(np.sin((u + wob) * math.pi / 4.6)) * (0.55 + 0.45 * np.sin(v * math.pi / 9.2))
        w2 = np.abs(np.sin((v - wob) * math.pi / 4.6)) * (0.55 - 0.45 * np.sin(u * math.pi / 9.2))
        weave = 0.45 + 0.55 * np.maximum(w1, w2)
        fib = nz.fbm2(u * 0.06, v * 0.31, 4)
        cloth = weave * (0.45 + 1.1 * fib) * (0.50 + 0.50 * ld)
        ang = np.arctan2(dy, dx)
        rays = 0.7 + 0.6 * nz.fbm2(ang * 2.6 + 9.0, np.full_like(ang, 0.12 * tc), 3)
        cor = np.where(d > 1.0, 1.9 / (1.0 + ((d - 1.0) / 0.20) ** 2) ** 1.1 * rays + 0.28 / (1.0 + ((d - 1.0) / 0.9) ** 2), 0.0)
        cor = cor * (1.0 - 0.94 * kg) * ss(3.3, 2.2, d)
        ring = np.exp(-((d - 1.015) / 0.02) ** 2) * 0.30 * kg
        reg = frame[y0:y1, x0:x1]
        reg *= (1.0 - inside)[..., None]
        for k, (cb, cd, cc) in enumerate(((9.0, 0.110, 1.00), (6.6, 0.090, 0.74), (3.4, 0.074, 0.40))):
            disc = lerp(cb * ld, cd * cloth, kl)
            reg[..., k] += inside * disc + (1.0 - inside) * (cor * cc + ring * (1.0, 0.45, 0.2)[k])
        # ---- moon
        cx, cy, R = 0.69 * W, 0.37 * H, 128.0 * S
        x0, x1 = int(max(cx - 2.6 * R, 0)), int(min(cx + 2.6 * R, W))
        y0, y1 = int(max(cy - 2.6 * R, 0)), int(min(cy + 2.6 * R, H))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = (xx - cx) / R, (yy - cy) / R
        d = np.sqrt(dx * dx + dy * dy)
        inside = ss(1.0 + 1.5 / R, 1.0 - 1.5 / R, d)
        maria = nz.fbm2(dx * 1.7 + 4.0, dy * 1.7 + 8.0, 5)
        fine = nz.fbm2(dx * 9.0 + 1.0, dy * 9.0 + 2.0, 4)
        alb = (0.50 + 0.50 * ss(0.40, 0.62, maria)) * (0.82 + 0.36 * fine)
        ld = np.maximum(1.0 - d * d, 0.0) ** 0.22
        k2 = float(ss(52.8, 55.0, t))
        halo = np.where(d > 1.0, 1.0 / (1.0 + ((d - 1.0) / 0.30) ** 2), 0.0) * ss(2.5, 1.7, d)
        reg = frame[y0:y1, x0:x1]
        reg *= (1.0 - inside)[..., None]
        grey, red = (0.74, 0.75, 0.80), (0.95, 0.085, 0.040)
        hg, hr = (0.035, 0.038, 0.050), (0.30, 0.018, 0.008)
        for k in range(3):
            reg[..., k] += inside * alb * ld * lerp(grey[k], red[k], k2) + (1.0 - inside) * halo * lerp(hg[k], hr[k], k2)
        # ---- the stars fall
        tau = np.maximum(t - self.ts, 0.0)
        g = 950.0 * S
        acc = np.zeros(H * W, np.float32)
        K = 12
        for j in range(K):
            tj = np.maximum(tau - j * 0.006, 0.0)
            shake = 7.0 * S * np.sin(tj * 26.0) * np.exp(-tj * 5.0)
            x = self.x + self.vx * tj + shake
            y = self.y + 0.5 * g * tj * tj
            a = self.b * (1.0 - j / K) * ss(1.02 * H, 0.80 * H, y) * np.where(tau > 0, 0.55, 1.0 / K * 3.0)
            splat(acc, x, y, a.astype(np.float32), W, H)
        acc = acc.reshape(H, W)
        st = fblur(acc, 1.0 * S) * 3.0 + fblur(acc, 4.5 * S) * 2.2
        frame += st[..., None] * np.array([1.0, 0.93, 0.80], np.float32)
        # ---- then light from the east
        gl = float(ss(63.2, 68.0, t))
        if gl > 0:
            hw, hh = W // 2, H // 2
            yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
            px, py = xx * 2 / S, yy * 2 / S
            ox, oy = px - 1.10 * 1920, py - 0.38 * 1080
            dd = np.sqrt(ox * ox + oy * oy) / 1080.0
            rays = 0.62 + 0.76 * nz.fbm2(np.arctan2(oy, -ox) * 5.5 + 3.0, np.full_like(dd, 0.10 * tc), 4)
            light = (2.3 / (1.0 + (dd / 0.36) ** 2) ** 2) * rays + 0.07 / (1.0 + (dd / 1.1) ** 2)
            c = nz.fbm2((px + 40.0 * (tc - 75.0)) * 0.0021 + 2.0, py * 0.0052 + 3.0, 5)
            cm = ss(0.50, 0.80, c)
            cl = cm * 1.25 / (1.0 + (dd / 0.80) ** 2) ** 1.4
            add = resize((light + cl) * gl, W, H)
            frame += add[..., None] * np.array([1.0, 0.80, 0.50], np.float32)
        # ---- Mt 24:27: lightning that comes from the east is visible even in the west
        for (tb, power), (bx, by, bw, bs) in zip(self.BOLTS, self.bolts):
            age = tc - tb
            if 0.0 <= age < 1.3:
                glow = (math.exp(-age / 0.20) + 0.30 * math.exp(-age / 0.55)) * power
                glow *= 0.75 + 0.25 * math.sin(age * 70.0)
                w = (bw * (bs <= age / 0.14)).astype(np.float32)
                acc = np.zeros(H * W, np.float32)
                splat(acc, bx, by, w, W, H)
                acc = acc.reshape(H, W)
                img = fblur(acc, 1.1 * S) * 5.0 + fblur(acc, 7.0 * S) * 3.0
                frame += (img * glow)[..., None] * np.array([0.86, 0.92, 1.0], np.float32)
                ramp = (0.25 + 0.75 * np.linspace(0.0, 1.0, W, dtype=np.float32) ** 1.5)[None, :, None]
                frame += ramp * (0.16 * glow) * np.array([0.80, 0.86, 1.0], np.float32)


class Eagle:
    """Isa 46:11: a bird of prey from the east. Outline points, flapped and turned in space."""
    WING = [(0.25, 0.10), (0.29, 0.45), (0.31, 0.80), (0.28, 1.10), (0.24, 1.30),
            (0.27, 1.66), (0.13, 1.36), (0.11, 1.76), (0.01, 1.37), (-0.05, 1.75), (-0.09, 1.34),
            (-0.19, 1.64), (-0.19, 1.26), (-0.31, 1.46), (-0.28, 1.12),
            (-0.31, 0.85), (-0.31, 0.50), (-0.28, 0.25), (-0.22, 0.10)]
    BODY = [(0.80, 0.0), (0.73, 0.022), (0.66, 0.070), (0.56, 0.095), (0.40, 0.105), (0.20, 0.13), (0.0, 0.14),
            (-0.26, 0.12), (-0.44, 0.10), (-0.84, 0.30), (-0.93, 0.17), (-0.96, 0.0)]

    @staticmethod
    def smooth(pts, rounds=2):
        """Chaikin corner cutting on a closed outline."""
        for _ in range(rounds):
            out = []
            n = len(pts)
            for i in range(n):
                (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
                out.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
                out.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
            pts = out
        return pts

    def __init__(self, cfg):
        self.cfg = cfg

    def draw(self, frame, x0, y0, unit, t, gain=1.0):
        H, W = frame.shape[:2]
        ph = 2 * math.pi * 0.62 * t
        th1 = 0.10 + 0.30 * math.sin(ph)
        th2 = -0.04 + 0.40 * math.sin(ph - 1.0)
        bank = 0.10 * math.sin(0.45 * t + 1.0)
        a, e = 0.13, 1.10
        SSA = 3
        half = int(unit * 2.3) + 6
        size = 2 * half * SSA

        def view(x, y, z):
            y2 = y * math.cos(bank) - z * math.sin(bank)
            z2 = y * math.sin(bank) + z * math.cos(bank)
            sx = -x * math.cos(a) - y2 * math.sin(a)
            su = z2 * math.cos(e) - (x * math.sin(a) - y2 * math.cos(a)) * math.sin(e)
            return ((half + sx * unit) * SSA, (half - su * unit) * SSA)

        def wing(sign):
            pts = []
            for x, y in self.WING:
                y = 0.10 + (y - 0.10) * 1.12
                if y <= 0.70:
                    Y = 0.10 + (y - 0.10) * math.cos(th1)
                    Z = (y - 0.10) * math.sin(th1)
                else:
                    Y = 0.10 + 0.60 * math.cos(th1) + (y - 0.70) * math.cos(th1 + th2)
                    Z = 0.60 * math.sin(th1) + (y - 0.70) * math.sin(th1 + th2)
                pts.append(view(x, sign * Y, Z))
            return self.smooth(pts, 1)

        body = self.smooth([view(x, y, 0.0) for x, y in self.BODY] + [view(x, -y, 0.0) for x, y in reversed(self.BODY)], 1)
        img = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(img)
        d.polygon(wing(-1.0), fill=215)
        d.polygon(wing(1.0), fill=215)
        d.polygon(body, fill=255)
        small = img.resize((2 * half, 2 * half), Image.LANCZOS)
        m = np.asarray(small, np.float32) / 255.0
        glow = gblur(m, max(1.0, unit * 0.09)) + 0.7 * gblur(m, max(2.0, unit * 0.35))
        xa, ya = int(round(x0)) - half, int(round(y0)) - half
        xs0, ys0 = max(xa, 0), max(ya, 0)
        xs1, ys1 = min(xa + 2 * half, W), min(ya + 2 * half, H)
        if xs1 <= xs0 or ys1 <= ys0:
            return
        mm = m[ys0 - ya:ys1 - ya, xs0 - xa:xs1 - xa]
        gg = glow[ys0 - ya:ys1 - ya, xs0 - xa:xs1 - xa]
        reg = frame[ys0:ys1, xs0:xs1]
        reg *= (1.0 - 0.9 * mm)[..., None]
        reg += (mm[..., None] * np.array([1.9, 1.42, 0.66], np.float32)
                + gg[..., None] * np.array([0.42, 0.27, 0.10], np.float32)) * gain


def voronoi(x, y, salt):
    """Cell pattern: distance to the nearest cell edge, and a random number per cell."""
    rng = np.random.default_rng(salt)
    tbl = rng.random((65536, 2)).astype(np.float32)
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - ix).astype(np.float32), (y - iy).astype(np.float32)
    big = np.float32(1e9)
    d1 = np.full(x.shape, big, np.float32)
    d2 = np.full(x.shape, big, np.float32)
    s1x, s1y, s2x, s2y = (np.zeros(x.shape, np.float32) for _ in range(4))
    cid = np.zeros(x.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            h = ((ix + dx) * 7919 + (iy + dy) * 104729) & 65535
            sx = dx + 0.12 + 0.76 * tbl[h, 0] - fx
            sy = dy + 0.12 + 0.76 * tbl[h, 1] - fy
            d = sx * sx + sy * sy
            is1 = d < d1
            is2 = (~is1) & (d < d2)
            d2 = np.where(is1, d1, np.where(is2, d, d2))
            s2x = np.where(is1, s1x, np.where(is2, sx, s2x))
            s2y = np.where(is1, s1y, np.where(is2, sy, s2y))
            d1 = np.where(is1, d, d1)
            s1x = np.where(is1, sx, s1x)
            s1y = np.where(is1, sy, s1y)
            cid = np.where(is1, tbl[(h * 31 + 7) & 65535, 0], cid)
    ex, ey = s2x - s1x, s2y - s1y
    en = 1.0 / np.sqrt(ex * ex + ey * ey + 1e-9)
    edge = (0.5 * (s1x + s2x) * ex + 0.5 * (s1y + s2y) * ey) * en
    return edge.astype(np.float32), cid


class Waters:
    """Isa 41:18: parched, cracked ground seen from above, and springs that fill it."""
    T0 = 91.0

    def __init__(self, cfg):
        self.cfg = cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        nz = Noise(23)
        self.nz = nz
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        px, py = X / S, Y / S
        wx = px + 60.0 * (nz.fbm2(px * 0.0035 + 3.0, py * 0.0035 + 7.0, 3) - 0.5)
        wy = py + 60.0 * (nz.fbm2(px * 0.0035 + 11.0, py * 0.0035 + 2.0, 3) - 0.5)
        e1, id1 = voronoi(wx / 176.0, wy / 176.0, 5)
        e2, id2 = voronoi(wx / 58.0 + 5.3, wy / 58.0 + 1.7, 9)
        fine = nz.fbm2(px * 0.020, py * 0.020, 5, 0.55)
        grit = nz.fbm2(px * 0.16 + 5.0, py * 0.16 + 2.0, 3, 0.6)
        broad = nz.fbm2(px * 0.0016 + 1.0, py * 0.0016 + 4.0, 3)
        gap1 = 0.020 + 0.022 * broad
        c1 = ss(gap1 * 0.35, gap1 + 0.035, e1)                     # 0 in the crack, 1 on the plate
        c2 = ss(0.0, 0.085, e2)
        curl = np.exp(-e1 / 0.085) * 0.20
        hm = c1 * (0.50 + 0.26 * id1 + curl + 0.10 * (fine - 0.5)) * (0.86 + 0.14 * c2) + 0.012 * grit
        self.hm = hm.astype(np.float32)
        gy, gx = np.gradient(hm)
        zs = 44.0 / S
        nx, ny = -gx * zs, -gy * zs
        nn = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        diff = np.clip((nx * 0.74 + ny * -0.26 + 0.62) * nn, 0.0, 1.0)
        # shadow thrown west by plate edges that stand higher to the east
        sh = np.zeros_like(hm)
        for off in (3, 7, 13):
            o = max(1, int(off * S))
            east = np.roll(hm, -o, axis=1)
            east[:, -o:] = hm[:, -o:]
            sh = np.maximum(sh, np.clip((east - hm - 0.012 * off) * 9.0, 0.0, 1.0))
        sh = gblur(sh, 1.2 * S)
        ao = 0.16 + 0.84 * c1 * (0.72 + 0.28 * c2)
        light = (0.30 + 0.86 * diff) * (1.0 - 0.55 * sh) * ao
        tone = np.clip(0.45 * id1 + 0.35 * fine + 0.2 * broad, 0, 1)
        base = np.empty((H, W, 3), np.float32)
        lo, hi = (0.58, 0.44, 0.31), (0.86, 0.71, 0.52)
        for k in range(3):
            base[..., k] = lerp(lo[k], hi[k], tone) * light * 0.95
        self.base = base
        # the springs
        rng = np.random.default_rng(12)
        pts = [(0.70, 0.36, 0.0), (0.30, 0.52, 0.7), (0.86, 0.74, 1.2), (0.52, 0.16, 1.5),
               (0.12, 0.20, 1.9), (0.48, 0.80, 2.2), (0.94, 0.14, 2.5)]
        self.springs = [(fx_ * W, fy_ * H, ts) for fx_, fy_, ts in pts]
        hw, hh = W // 2, H // 2
        Yh, Xh = np.mgrid[0:hh, 0:hw].astype(np.float32)
        self.dist = [np.sqrt((Xh * 2 - sx) ** 2 + (Yh * 2 - sy) ** 2) / S for sx, sy, _ in self.springs]
        arr = np.full((hh, hw), 1e3, np.float32)
        for dmap, (_, _, ts) in zip(self.dist, self.springs):
            arr = np.minimum(arr, ts + dmap / 250.0)
        self.arr = resize(arr, W, H)
        sky = ss(0.40, 1.02, X / W) ** 1.7
        self.sky = np.stack([lerp(0.030, 0.86, sky), lerp(0.150, 0.60, sky), lerp(0.290, 0.33, sky)], axis=-1).astype(np.float32)
        self.X, self.Y = px, py
        self.Xh, self.Yh = Xh * 2 / S, Yh * 2 / S

    def render(self, t):
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        tr = t - self.T0
        level = np.clip(0.155 * (tr - self.arr), 0.0, 0.74)
        depth = level - self.hm
        wet = ss(0.0, 0.025, depth)
        damp = ss(-0.16, 0.0, depth) * (1.0 - wet)
        frame = self.base * (1.0 - 0.34 * damp)[..., None]
        # ripples running out from every spring, and a slow shimmer
        rip = np.zeros(self.dist[0].shape, np.float32)
        for dmap, (_, _, ts) in zip(self.dist, self.springs):
            age = tr - ts
            if age > 0:
                front = age * 250.0
                rip += (np.sin(dmap * 0.11 - age * 7.0) * np.exp(-dmap / 520.0)
                        * ss(front, front - 220.0, dmap) * min(age, 1.0) * float(ss(9.0, 4.0, age)))
        shim = self.nz.fbm2(self.Xh * 0.018 + tr * 0.30, self.Yh * 0.018 - tr * 0.17, 3)
        mod = resize(0.72 + 0.62 * shim + 0.24 * rip, W, H)
        clear = ss(0.0, 0.26, depth)
        refl = (0.22 + 0.62 * clear)[..., None]
        bottom = frame * np.array([0.36, 0.60, 0.78], np.float32)
        water = bottom * (1.0 - refl) + self.sky * mod[..., None] * refl
        wk = wet[..., None]
        return frame * (1.0 - wk) + wk * water


class Lights:
    """The last scene: light spreading over the land, outward from the east."""

    def __init__(self, cfg, globe, t_start=131.2, span=20.5):
        rng = np.random.default_rng(77)
        n = 70000
        z = rng.uniform(-1, 1, n)
        lon = rng.uniform(-math.pi, math.pi, n)
        lat = np.arcsin(z)
        keep = (globe._sample(globe.land[3], lon, lat) > 128) & (np.abs(lat) < math.radians(70))
        lat, lon = lat[keep][:9000], lon[keep][:9000]
        k = unit_ll(*PLACES["korea"])
        p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
        ang = np.arccos(np.clip(p @ k, -1, 1))
        self.lat, self.lon = np.degrees(lat), np.degrees(lon)
        self.t_on = t_start + (ang / math.pi) ** 0.85 * span + rng.random(len(lat)) * 0.7
        self.b = rng.uniform(0.35, 1.0, len(lat)) ** 2
        self.cfg = cfg

    def draw(self, frame, globe, t, gain=1.0):
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        on = ss(self.t_on, self.t_on + 0.5, t)
        sel = on > 0
        if not sel.any():
            return
        x, y, vis = globe.project(self.lat[sel], self.lon[sel])
        age = t - self.t_on[sel]
        a = self.b[sel] * on[sel] * (1.0 + 2.6 * np.exp(-np.maximum(age, 0) * 1.5)) * vis
        acc = np.zeros(H * W, np.float32)
        splat(acc, x, y, a.astype(np.float32), W, H)
        acc = acc.reshape(H, W)
        scale = max(globe.view["R_px"] / (372.0 * S), 1.0) ** 0.5
        img = fblur(acc, 1.1 * S * scale) * 2.4 + fblur(acc, 6.0 * S * scale) * 1.5
        frame += img[..., None] * np.array([1.0, 0.76, 0.38], np.float32) * gain


class Film:
    def __init__(self, cfg):
        self.cfg = cfg
        self.type = Type(cfg)
        self.finish = Finish(cfg)
        self.globe = Globe(cfg)
        self.winds = Winds(cfg)
        self.sign = Sign(cfg)
        self.eagle = Eagle(cfg)
        self._waters = None
        self.lights = Lights(cfg, self.globe)
        self.labels = []
        self.tc = 0.0

    @property
    def waters(self):
        if self._waters is None:
            self._waters = Waters(self.cfg)
        return self._waters

    HOME = dict(lon=75.0, lat=22.0, R=372.0, cx=0.5, cy=0.43)

    @staticmethod
    def sun_at(t):
        """Sub-solar point (lat, lon). Here the Earth is held still and the sun moves west,
        which is the same sunrise seen from the ground."""
        keys = [(0.0, 251.6), (26.0, 251.2), (27.0, 250.9), (31.5, 250.05), (46.0, 249.75),
                (106.0, 222.0), (118.0, 202.0), (130.0, 196.0), (158.0, 120.0), (166.0, 116.0)]
        lon = np.interp(t, [k[0] for k in keys], [k[1] for k in keys])
        return (-20.0, float(lon))

    # 0 to 46 s -----------------------------------------------------------------
    def scene_globe_open(self, t):
        """The winds held back, the question, and the angel coming up from the east."""
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        home = self.HOME
        beth = dict(lon=PLACES["bethlehem"][1] + 4.0, lat=PLACES["bethlehem"][0] - 3.0, R=2300.0)
        z = float(ss(10.2, 14.6, t) * ss(22.6, 19.0, t))
        cam = dict(lon=lerp(home["lon"], beth["lon"], z), lat=lerp(home["lat"], beth["lat"], z),
                   R=math.exp(lerp(math.log(home["R"]), math.log(beth["R"]), z)), cx=0.5, cy=0.43)
        behind = float(np.interp(t, [0.0, 26.0, 27.0, 31.5, 46.0], [3.4, 3.8, 4.1, 4.95, 5.25]))
        sun = (-cam["lat"] + 2.0, cam["lon"] + 180.0 - behind)
        frame = self.globe.render(cam, sun, t=self.tc, cloud_amt=lerp(0.85, 0.35, z),
                                  night_gain=lerp(1.25, 2.6, z))
        wg = float(ss(12.4, 10.0, t) + ss(22.0, 26.0, t)) * float(lerp(1.0, 0.72, ss(26.0, 32.0, t)))
        self.winds.draw(frame, self.tc, (0.5 * W, 0.43 * H), 1.42 * home["R"] * S, gain=min(wg, 1.0))
        if 13.8 < t < 22.4:
            o = float(ss(14.3, 15.2, t) * ss(21.6, 20.4, t))
            x, y, vis = self.globe.project(*PLACES["bethlehem"])
            if vis:
                self.marker(frame, float(x), float(y), o, t - 14.3)
        return frame

    def marker(self, frame, x, y, o, age, size=1.0, ring=True):
        """A point of light with one slow ring."""
        cfg = self.cfg
        H, W, S = cfg.H, cfg.W, cfg.s
        r = int(120 * S * size)
        x0, y0, x1, y1 = int(x) - r, int(y) - r, int(x) + r, int(y) + r
        if x1 < 0 or y1 < 0 or x0 >= W or y0 >= H or o <= 0:
            return
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / (S * size)
        I = 9.0 * np.exp(-(d / 3.2) ** 2) + 0.9 / (1.0 + (d / 9.0) ** 2) ** 1.5
        if ring:
            ph = (max(age, 0.0) * 0.45) % 1.0
            I = I + 1.4 * np.exp(-((d - (8 + 70 * ph)) / 2.2) ** 2) * (1 - ph) ** 1.5
        frame[ya:yb, xa:xb] += (I * o)[..., None] * np.array([1.0, 0.82, 0.48], np.float32)

    # 46 to 70 s ----------------------------------------------------------------
    def scene_sign(self, t):
        cfg = self.cfg
        dim = float(lerp(0.9, 0.30, ss(54.5, 58.5, t)))
        frame = self.globe.stars * dim
        self.sign.draw(frame, t, self.tc)
        return frame

    # 70 to 86 s ----------------------------------------------------------------
    def scene_eagle(self, t):
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        u = (t - T_EAGLE) / (T_WATER - T_EAGLE)
        cam = dict(lon=112.0 - 3.0 * u, lat=27.0, R=980.0 + 30.0 * u, fov=38.0, cx=0.30, cy=1.02)
        sx, sy = lerp(1384.0, 1440.0, u), lerp(556.0, 470.0, u)
        sun = self.globe.dir_from_screen(cam, sx, sy)
        frame = self.globe.render(cam, sun, t=self.tc, cloud_amt=0.9, night_gain=1.5, star_gain=0.8)
        e = float(ss(0.0, 1.0, u))
        ex = lerp(1.10, 0.36, e ** 0.85) * W
        ey = (lerp(0.17, 0.30, e) + 0.018 * math.sin(self.tc * 0.9)) * H
        radiant = 1.0 + 0.8 * float(ss(81.0, 83.5, t))
        self.eagle.draw(frame, ex, ey, lerp(66.0, 104.0, e) * S, self.tc, gain=radiant)
        return frame

    # 86 to 106 s ---------------------------------------------------------------
    def scene_water(self, t):
        wt = self.waters
        frame = wt.render(t)
        for x, y, ts in wt.springs:
            age = t - (wt.T0 + ts)
            if -0.2 < age < 2.2:
                self.marker(frame, x, y, float(ss(-0.2, 0.2, age) * ss(2.2, 0.6, age)) * 0.6, age * 2.0, size=0.7)
        return frame

    # 106 to 130 s --------------------------------------------------------------
    def korea_cam(self, t):
        k = float(ss(119.5, 130.0, t))
        return dict(lon=lerp(72.0, 93.0, k), lat=lerp(37.0, 35.0, k), R=lerp(1150.0, 1330.0, k), cx=0.5, cy=0.42)

    def arc(self, frame, a, b, prog, gain=1.0):
        """A line of light on the globe from a to b (lat, lon), drawn as far as prog."""
        if prog <= 0:
            return None
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        n = 900
        u = np.linspace(0.0, 1.0, n)
        lat = lerp(a[0], b[0], u) + 2.2 * np.sin(u * math.pi)
        lon = lerp(a[1], b[1], u)
        x, y, vis = self.globe.project(lat, lon)
        w = ss(prog, prog - 0.004, u) * (0.35 + 0.65 * ss(prog - 0.25, prog, u)) * vis
        acc = np.zeros(H * W, np.float32)
        for ox in (0.0, 0.5):
            splat(acc, x + ox * S, y + ox * S, w.astype(np.float32), W, H)
        acc = acc.reshape(H, W)
        img = fblur(acc, 1.2 * S) * 1.6 + fblur(acc, 5.0 * S) * 1.0
        frame += img[..., None] * np.array([1.0, 0.80, 0.44], np.float32) * gain
        i = min(int(prog * (n - 1)), n - 1)
        return float(x[i]), float(y[i])

    def seal(self, frame, x, y, o, age):
        """The seal: two fine rings of light closing around one place."""
        if o <= 0:
            return
        cfg = self.cfg
        H, W, S = cfg.H, cfg.W, cfg.s
        r = int(150 * S)
        xa, ya, xb, yb = max(int(x) - r, 0), max(int(y) - r, 0), min(int(x) + r, W), min(int(y) + r, H)
        if xb <= xa or yb <= ya:
            return
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / S
        grow = float(ss(0.0, 1.6, age))
        r1, r2 = lerp(120.0, 46.0, grow), lerp(140.0, 58.0, grow)
        ang = np.arctan2(yy - y, xx - x)
        ticks = 0.55 + 0.45 * (np.cos(ang * 24.0 + age * 0.4) > 0.2)
        I = 1.7 * np.exp(-((d - r1) / 1.5) ** 2) + 1.1 * np.exp(-((d - r2) / 1.2) ** 2) * ticks
        I += 0.25 * np.exp(-(d / 60.0) ** 2) * grow
        frame[ya:yb, xa:xb] += (I * o)[..., None] * np.array([1.0, 0.80, 0.44], np.float32)

    def scene_korea(self, t):
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        cam = self.korea_cam(t)
        frame = self.globe.render(cam, self.sun_at(t), t=self.tc, cloud_amt=0.22, night_gain=2.5, star_gain=0.6)
        g = self.globe
        for name, key, ta, dxl, dyl, al in (("PATMOS", "patmos", 111.0, -20, -22, "right"),
                                            ("ISRAEL", "israel", 113.0, -4, 46, "center")):
            o = float(ss(ta, ta + 0.8, t) * ss(129.8, 128.4, t))
            x, y, vis = g.project(*PLACES[key])
            if vis and o > 0:
                self.marker(frame, float(x), float(y), o, self.tc, size=0.8)
                self.labels.append((name, float(x) + dxl * S, float(y) + dyl * S, o, al))
        p1 = float(ss(115.4, 118.2, t))
        p2 = float(ss(115.8, 118.4, t))
        going = float(ss(129.8, 128.4, t))
        self.arc(frame, PLACES["patmos"], PLACES["korea"], p1, gain=going)
        self.arc(frame, PLACES["israel"], PLACES["korea"], p2, gain=going)
        kx, ky, vis = g.project(*PLACES["korea"])
        ok = float(ss(117.9, 118.9, t))
        if ok > 0:
            blaze = 1.0 + 1.4 * float(ss(124.8, 126.2, t))
            self.marker(frame, float(kx), float(ky), ok, self.tc, size=1.0 * blaze ** 0.5)
            self.labels.append(("KOREA", float(kx) + 4 * S, float(ky) - 74 * S, ok * float(ss(129.9, 129.0, t)), "center"))
        self.seal(frame, float(kx), float(ky), float(ss(120.6, 121.4, t)), t - 120.6)
        return frame

    # 130 to 166 s --------------------------------------------------------------
    def scene_end(self, t):
        cfg = self.cfg
        W, H, S = cfg.W, cfg.H, cfg.s
        a, b = self.korea_cam(T_END), self.HOME
        k = float(ss(130.0, 138.0, t))
        cam = dict(lon=lerp(a["lon"], b["lon"], k), lat=lerp(a["lat"], b["lat"], k),
                   R=math.exp(lerp(math.log(a["R"]), math.log(b["R"]), k)),
                   cx=0.5, cy=lerp(a["cy"], b["cy"], k))
        frame = self.globe.render(cam, self.sun_at(t), t=self.tc, cloud_amt=lerp(0.22, 0.6, k),
                                  night_gain=lerp(2.5, 1.4, k), star_gain=lerp(0.6, 1.0, k))
        g = self.globe
        self.lights.draw(frame, g, t)
        kx, ky, vis = g.project(*PLACES["korea"])
        if vis:
            self.marker(frame, float(kx), float(ky), 1.0, self.tc, size=lerp(1.5, 0.9, k), ring=t < 150)
            self.seal(frame, float(kx), float(ky), float(ss(133.0, 130.0, t)), 10.0)
        wg = float(ss(133.5, 139.0, t))
        self.winds.draw(frame, self.tc, (0.5 * W, b["cy"] * H), 1.42 * b["R"] * S, gain=wg * 0.9)
        return frame

    # ---------------------------------------------------------------------------
    def frame(self, n, poster=False):
        cfg = self.cfg
        S = cfg.s
        tf = n / cfg.fps                 # film time: words, music and all drifting motion
        t = float(story(tf))             # story time: what happens in the picture
        self.tc = tf
        self.labels = []
        SCRIM[0] = 0.40
        if t < T_SIGN:
            hdr = self.scene_globe_open(t)
        elif t < T_EAGLE:
            hdr = self.scene_sign(t)
        elif t < T_WATER:
            hdr = self.scene_eagle(t)
        elif t < T_KOREA:
            hdr = self.scene_water(t)
            SCRIM[0] = 0.66
        elif t < T_END:
            hdr = self.scene_korea(t)
        else:
            hdr = self.scene_end(t)
        img = self.finish(hdr, n)
        dip = float(ss(-0.05, 0.3, tf) * ss(FILM, FILM - 1.4, tf))
        for tb in (T_SIGN, T_EAGLE, T_WATER, T_KOREA):
            dip *= float(ss(0.0, 0.45, abs(t - tb)))
        if tf > CARD_T:
            dip *= float(lerp(1.0, 0.24, ss(CARD_T, CARD_T + 1.6, tf)))
        img *= dip
        for text, x, y, o, al in self.labels:
            self.type.line(img, text, x, y, 21, o * dip, weight=600, tracking=0.22, color=GOLD, align=al, glow=0.3)
        if poster:
            self.type.line(img, TITLE, cfg.W / 2.0, 0.90 * cfg.H, 62, 1.0, weight=500, tracking=0.19, glow=0.25)
            draw_rule(img, cfg.W / 2.0 - 30 * S, 0.935 * cfg.H, 600 * S, 1.0, S)
        else:
            draw_words(self.type, img, tf)
            if tf > CARD_T:
                draw_card(self.type, img, tf)
        return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def draw_card(ty, frame, t):
    """The closing card. t is film time."""
    cfg = ty.cfg
    W, H, S = cfg.W, cfg.H, cfg.s
    cx = W / 2.0
    o = float(ss(CARD_T + 0.8, CARD_T + 2.0, t) * ss(FILM - 0.4, FILM - 1.6, t))
    ty.line(frame, TITLE, cx, 0.30 * H, 60, o, weight=500, tracking=0.19, glow=0.25)
    draw_rule(frame, cx - 30 * S, 0.345 * H, 590 * S * float(ss(CARD_T + 1.0, CARD_T + 2.6, t)), o, S)
    ty.line(frame, "FROM THE LESSON EA STEP 5-10", cx, 0.405 * H, 21, o, weight=600, tracking=0.22, color=DIMGOLD)
    # The Mystery of God and the Spring of the Water of Life, ch. 16, p. 116
    oe = o * float(ss(CARD_T + 2.6, CARD_T + 3.8, t))
    ty.line(frame, "\u201c. . . the gospel [lightning] the light of life will come from the *east*, Korea,",
            cx, 0.560 * H, 36, oe, italic=True, t=t, t0=CARD_T + 2.6, dt=0.06)
    ty.line(frame, "and be preached to the whole world like lightning in a flash.\u201d",
            cx, 0.605 * H, 36, oe, italic=True, t=t, t0=CARD_T + 3.5, dt=0.06)
    ty.line(frame, "THE MYSTERY OF GOD AND THE SPRING OF THE WATER OF LIFE, CH. 16", cx, 0.655 * H, 19, oe * 0.9,
            weight=600, tracking=0.18, color=DIMGOLD)
    o2 = o * float(ss(CARD_T + 5.4, CARD_T + 6.6, t)) * 0.80
    ty.line(frame, "Every picture and every sound in this film was computed by one program.", cx, 0.830 * H, 27, o2)
    ty.line(frame, "Written by Claude Fable 5.2. No camera, no footage, no image generator.", cx, 0.870 * H, 27, o2)
    ty.line(frame, "COASTLINES: NATURAL EARTH    TYPEFACE: EB GARAMOND", cx, 0.925 * H, 15, o2 * 0.8,
            weight=600, tracking=0.22, color=IVORY * 0.8)


# ----------------------------------------------------------------------------- the sound
# 60 beats a minute. A 2 s pickup, then 48 bars of four beats. Everything is added up from
# sine waves and shaped noise: there are no recordings and no sampled instruments.

SR = 48000
NOTE_IX = {"C": 0, "C#": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}


def hz(name):
    return 440.0 * 2.0 ** ((NOTE_IX[name[:-1]] - 9) / 12.0 + (int(name[-1]) - 4))


def bar(k, beat=0.0):
    return 2.0 + 4.0 * k + beat


CHORDS = {
    "Dm": ["D3", "A3", "D4", "F4"], "Dm9": ["D3", "A3", "E4", "F4"], "Bbmaj7": ["Bb2", "F3", "A3", "D4"],
    "Bb": ["Bb2", "F3", "Bb3", "D4"], "Gm7": ["G2", "F3", "Bb3", "D4"], "Gm": ["G2", "D3", "Bb3", "D4"],
    "Asus": ["A2", "E3", "A3", "D4"], "A": ["A2", "E3", "A3", "C#4"], "F": ["F2", "C3", "A3", "C4"],
    "C": ["C3", "G3", "C4", "E4"], "Eb": ["Eb2", "Bb2", "G3", "Bb3"], "Cm": ["C3", "G3", "C4", "Eb4"],
    "D": ["D3", "A3", "D4", "F#4"], "A/C#": ["C#3", "A3", "E4", "A4"], "Bm": ["B2", "F#3", "B3", "D4"],
    "G": ["G2", "D3", "B3", "D4"], "D/F#": ["F#2", "D3", "A3", "D4"], "Em7": ["E2", "D3", "G3", "B3"],
}
BASS = {"Dm": "D2", "Dm9": "D2", "Bbmaj7": "Bb1", "Bb": "Bb1", "Gm7": "G1", "Gm": "G1", "Asus": "A1", "A": "A1",
        "F": "F2", "C": "C2", "Eb": "Eb2", "Cm": "C2", "D": "D2", "A/C#": "C#2", "Bm": "B1", "G": "G1",
        "D/F#": "F#2", "Em7": "E2"}

# bar -> list of (chord, start beat, beats)
PROG = {
    2: [("Dm9", 0, 4)], 3: [("Bbmaj7", 0, 4)], 4: [("Gm7", 0, 4)], 5: [("Asus", 0, 2), ("A", 2, 2)],
    6: [("Dm", 0, 4)], 7: [("Bb", 0, 4)], 8: [("F", 0, 4)], 9: [("C", 0, 4)], 10: [("Dm", 0, 4)],
    11: [("Gm", 0, 4)], 12: [("Eb", 0, 4)], 13: [("Cm", 0, 4)], 14: [("D", 0, 4)],
    15: [("Gm", 0, 1), ("Bb", 1, 3)], 16: [("C", 0, 2), ("A", 2, 2)],
    17: [("D", 0, 4)], 18: [("A/C#", 0, 4)], 19: [("Bm", 0, 4)], 20: [("G", 0, 2), ("A", 2, 2)],
    21: [("Bm", 0, 4)], 22: [("G", 0, 4)], 23: [("D/F#", 0, 4)], 24: [("Em7", 0, 4)], 25: [("Asus", 0, 2), ("A", 2, 2)],
    26: [("Bm", 0, 4)], 27: [("G", 0, 4)], 28: [("D", 0, 4)], 29: [("A", 0, 4)], 30: [("Bm", 0, 2), ("G", 2, 2)],
    31: [("A", 0, 4)],
    32: [("D", 0, 4)], 33: [("G", 0, 4)], 34: [("Bm", 0, 2), ("A", 2, 2)], 35: [("D", 0, 4)],
    36: [("G", 0, 4)], 37: [("A", 0, 4)], 38: [("D", 0, 4)], 39: [("G", 0, 2), ("D", 2, 2)], 40: [("D", 0, 4)],
}
PAD_GAIN = {2: .045, 3: .05, 4: .05, 5: .055, 6: .06, 7: .075, 8: .08, 9: .085, 10: .075, 11: .06, 12: .06, 13: .055,
            14: .065, 15: .08, 16: .10, 17: .10, 18: .10, 19: .10, 20: .105, 21: .03, 22: .06, 23: .075, 24: .085,
            25: .095, 26: .075, 27: .08, 28: .09, 29: .10, 30: .10, 31: .11, 32: .125, 33: .125, 34: .13, 35: .14,
            36: .13, 37: .135, 38: .13, 39: .10, 40: .08}
CHOIR_GAIN = {7: .035, 8: .04, 9: .04, 15: .045, 16: .06, 17: .055, 18: .055, 19: .055, 20: .06, 24: .035, 25: .045,
              29: .06, 30: .055, 31: .065, 32: .08, 33: .08, 34: .085, 35: .10, 36: .09, 37: .095, 38: .095,
              39: .07, 40: .055}

# the melody. The same rising four notes come back each time, first in the minor, last in the major.
MEL_EAST = [(6, 0, "D4", 1), (6, 1, "E4", 1), (6, 2, "F4", 1), (6, 3, "A4", 1), (7, 0, "Bb4", 2), (7, 2, "A4", 1),
            (7, 3, "F4", 1), (8, 0, "F4", 1), (8, 1, "G4", 1), (8, 2, "A4", 1), (8, 3, "C5", 1), (9, 0, "C5", 2),
            (9, 2, "Bb4", 1), (9, 3, "G4", 1), (10, 0, "A4", 4)]
MEL_EAGLE = [(17, 0, "F#4", 2), (17, 2, "A4", 1), (17, 3, "D5", 1), (18, 0, "C#5", 2), (18, 2, "B4", 1),
             (18, 3, "A4", 1), (19, 0, "B4", 2), (19, 2, "D5", 1), (19, 3, "F#5", 1), (20, 0, "G5", 1),
             (20, 1, "F#5", 1), (20, 2, "E5", 2)]
MEL_END = [(32, 0, "D4", 1), (32, 1, "E4", 1), (32, 2, "F#4", 1), (32, 3, "A4", 1), (33, 0, "B4", 2), (33, 2, "A4", 1),
           (33, 3, "G4", 1), (34, 0, "F#4", 1), (34, 1, "G4", 1), (34, 2, "A4", 1), (34, 3, "C#5", 1), (35, 0, "D5", 4),
           (36, 0, "D5", 2), (36, 2, "B4", 1), (36, 3, "G4", 1), (37, 0, "A4", 1), (37, 1, "B4", 1), (37, 2, "C#5", 1),
           (37, 3, "E5", 1), (38, 0, "D5", 4), (39, 0, "B4", 2), (39, 2, "A4", 2), (40, 0, "D5", 4)]


class Score:
    def __init__(self, dur):
        self.n = int(dur * SR)
        self.dry = np.zeros((self.n, 2), np.float32)
        self.wet = np.zeros((self.n, 2), np.float32)
        self.rng = np.random.default_rng(2026)
        self.tables = {}

    def put(self, t0, sig, pan=0.0, gain=1.0, send=0.35, pan_to=None):
        i0 = int(round(t0 * SR))
        if i0 < 0:
            sig = sig[-i0:]
            i0 = 0
        n = min(len(sig), self.n - i0)
        if n <= 0:
            return
        sig = sig[:n] * gain
        if pan_to is None:
            th = (pan + 1.0) * math.pi / 4.0
            l, r = math.cos(th), math.sin(th)
        else:
            th = (np.linspace(pan, pan_to, n) + 1.0) * math.pi / 4.0
            l, r = np.cos(th), np.sin(th)
        self.dry[i0:i0 + n, 0] += sig * l
        self.dry[i0:i0 + n, 1] += sig * r
        self.wet[i0:i0 + n, 0] += sig * l * send
        self.wet[i0:i0 + n, 1] += sig * r * send

    def table(self, key, amps):
        tab = self.tables.get(key)
        if tab is None:
            n = 4096
            ph = np.arange(n) / n
            w = np.zeros(n)
            rr = np.random.default_rng(len(amps) * 7 + 1)
            for k, a in enumerate(amps, 1):
                w += a * np.sin(2 * math.pi * (k * ph + rr.random()))
            tab = (w / np.max(np.abs(w))).astype(np.float32)
            self.tables[key] = tab
        return tab

    def osc(self, tab, f, n, vib_rate=0.0, vib_depth=0.0):
        t = np.arange(n) / SR
        ph = f * t + self.rng.random()
        if vib_depth:
            ph = ph - (f * vib_depth / (2 * math.pi * vib_rate)) * np.cos(2 * math.pi * vib_rate * t + self.rng.random() * 6.28)
        x = (ph % 1.0) * len(tab)
        i = x.astype(np.int64)
        fr = (x - i).astype(np.float32)
        return tab[i % len(tab)] * (1 - fr) + tab[(i + 1) % len(tab)] * fr

    @staticmethod
    def env(n, attack, release):
        e = np.ones(n, np.float32)
        a, r = min(int(attack * SR), n // 2), min(int(release * SR), n // 2)
        if a > 0:
            e[:a] = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, a))
        if r > 0:
            e[-r:] = 0.5 + 0.5 * np.cos(np.linspace(0, math.pi, r))
        return e

    # instruments ---------------------------------------------------------------
    def pad(self, t0, note, dur, gain, pan=0.0, bright=1.0, attack=1.3, release=2.2, send=0.55):
        f = hz(note)
        n = int((dur + release) * SR)
        kmax = max(1, min(30, int(6200 * bright / f)))
        tab = self.table(("pad", kmax), [1.0 / k ** 1.12 for k in range(1, kmax + 1)])
        sig = sum(self.osc(tab, f * 2 ** (c / 1200.0), n, 4.6 + 0.4 * i, 0.0012) for i, c in enumerate((-7.5, 0.0, 7.5))) / 3.0
        self.put(t0, sig * self.env(n, attack, release), pan, gain, send)

    def choir(self, t0, note, dur, gain, pan=0.0, attack=1.6, release=2.6):
        f = hz(note)
        n = int((dur + release) * SR)
        kmax = max(2, min(30, int(5200 / f)))
        amps = []
        for k in range(1, kmax + 1):
            fk = k * f
            a = (1.0 * math.exp(-0.5 * ((fk - 700) / 130) ** 2) + 0.55 * math.exp(-0.5 * ((fk - 1150) / 150) ** 2)
                 + 0.22 * math.exp(-0.5 * ((fk - 2750) / 230) ** 2) + 0.05)
            amps.append(a / k ** 0.5)
        tab = self.table(("ah", note), amps)
        sig = sum(self.osc(tab, f * 2 ** (c / 1200.0), n, 4.9 + 0.35 * i, 0.0045) for i, c in enumerate((-11, -4, 3, 9))) / 4.0
        self.put(t0, sig * self.env(n, attack, release), pan, gain, 0.75)

    def horn(self, t0, note, dur, gain, pan=0.0, pan_to=None):
        f = hz(note)
        n = int((dur + 0.5) * SR)
        tab = self.table(("horn",), [1.0, 0.80, 0.62, 0.45, 0.32, 0.22, 0.15, 0.10, 0.07, 0.045, 0.03])
        sig = self.osc(tab, f, n, 5.1, 0.0028) * 0.7 + self.osc(tab, f * 1.003, n, 4.7, 0.0028) * 0.3
        self.put(t0, sig * self.env(n, 0.16, 0.5), pan, gain, 0.55, pan_to)

    def bell(self, t0, note, gain, pan=0.0, decay=2.6, send=0.6):
        f = hz(note)
        n = int(decay * 2.2 * SR)
        t = np.arange(n) / SR
        sig = np.zeros(n)
        for ratio, a, d in ((1.0, 1.0, 1.0), (2.0, 0.55, 0.7), (2.76, 0.30, 0.45), (4.07, 0.16, 0.3), (5.4, 0.08, 0.2)):
            if f * ratio < 9000:
                sig += a * np.exp(-t / (decay * d * 0.42)) * np.sin(2 * math.pi * f * ratio * t + self.rng.random() * 6.28)
        sig[:200] *= np.linspace(0, 1, 200)
        self.put(t0, sig.astype(np.float32), pan, gain, send)

    def harp(self, t0, note, gain, pan=0.0, decay=1.9, send=0.45):
        f = hz(note)
        n = int(decay * 2.4 * SR)
        t = np.arange(n) / SR
        sig = np.zeros(n)
        for k in range(1, 10):
            if f * k < 8000:
                sig += (1.0 / k ** 1.7) * np.exp(-t / (decay * 0.45 / k ** 0.75)) * np.sin(2 * math.pi * f * k * t)
        sig[:150] *= np.linspace(0, 1, 150)
        self.put(t0, sig.astype(np.float32), pan, gain, send)

    def sub(self, t0, note, dur, gain, attack=0.4, release=1.2):
        f = hz(note)
        n = int((dur + release) * SR)
        t = np.arange(n) / SR
        sig = (0.55 * np.sin(2 * math.pi * f * t) + 0.80 * np.sin(2 * math.pi * 2 * f * t + 0.6)
               + 0.42 * np.sin(2 * math.pi * 3 * f * t + 1.1) + 0.20 * np.sin(2 * math.pi * 4 * f * t + 0.3))
        self.put(t0, (sig * self.env(n, attack, release)).astype(np.float32), 0.0, gain * 0.55, 0.12)

    def drum(self, t0, gain, f0=96.0, f1=52.0, decay=1.1, send=0.4):
        n = int(decay * 3.0 * SR)
        t = np.arange(n) / SR
        f = f1 + (f0 - f1) * np.exp(-t / 0.09)
        sig = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t / (decay * 0.45))
        sig = sig + 0.45 * np.sin(2 * math.pi * np.cumsum(f * 2.0) / SR) * np.exp(-t / (decay * 0.22))
        thump = self.noise(int(0.25 * SR), 90, 900) * np.exp(-np.arange(int(0.25 * SR)) / SR / 0.04)
        sig[:len(thump)] += 0.7 * thump
        self.put(t0, sig.astype(np.float32), 0.0, gain, send)

    def noise(self, n, lo, hi, tilt=0.0):
        """White noise shaped to a band of frequencies."""
        x = self.rng.normal(0, 1, n)
        X = np.fft.rfft(x)
        fr = np.fft.rfftfreq(n, 1.0 / SR) + 1e-6
        g = 1.0 / (1.0 + (lo / fr) ** 4) / (1.0 + (fr / hi) ** 4) * (fr / 1000.0) ** tilt
        y = np.fft.irfft(X * g, n)
        return (y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)

    def swell(self, t_peak, rise, gain, lo=3500, hi=11000, fall=1.6, pan=0.0):
        """A breath of high noise that grows to t_peak, like a cymbal rolled with soft sticks."""
        n = int((rise + fall) * SR)
        t = np.arange(n) / SR
        e = np.where(t < rise, (t / rise) ** 2.4, np.exp(-(t - rise) / (fall * 0.35)))
        for ch, p in ((0, -0.6), (1, 0.6)):
            self.put(t_peak - rise, self.noise(n, lo, hi) * e, p + pan, gain * 0.7, 0.5)

    def thunder(self, t0, gain):
        """A crack and a long roll, travelling from the right (east) to the left (west)."""
        n = int(3.4 * SR)
        t = np.arange(n) / SR
        crack = self.noise(n, 500, 5200) * np.exp(-t / 0.06)
        roll = self.noise(n, 70, 420) * np.exp(-t / 0.95) * (0.62 + 0.38 * np.sin(2 * math.pi * 6.0 * t + 1.0))
        self.put(t0, (0.8 * crack + roll).astype(np.float32), 0.6, gain, 0.6, pan_to=-0.5)

    def wind(self, t0, t1, level):
        """The four winds: three bands of noise, each wandering on its own. level(t) sets loudness."""
        n = int((t1 - t0) * SR)
        t = np.arange(n) / SR + t0
        lev = level(t).astype(np.float32)
        for lo, hi, g, rate in ((90, 300, 0.50, 0.13), (300, 1100, 0.70, 0.21), (1300, 5200, 0.36, 0.34)):
            for pan in (-0.85, 0.85):
                ph = self.rng.random() * 6.28
                lfo = 0.62 + 0.38 * np.sin(2 * math.pi * rate * t + ph) * np.sin(2 * math.pi * rate * 0.37 * t + ph * 2)
                self.put(t0, self.noise(n, lo, hi) * lev * lfo.astype(np.float32), pan, g, 0.25)


def J(k):
    """Bar in the lesson's own score -> bar in the film, now that three passages are let in."""
    return k if k <= 7 else (k + 3 if k <= 15 else k + 6)


# the bars that carry the passages from the truth books: bar in the film -> chords
NEW_BARS = {8: [("Gm", 0, 4)], 9: [("Bb", 0, 4)], 10: [("C", 0, 4)],        # Eze 43:2 and the Greek of Rev 7:2
            19: [("Eb", 0, 4)], 20: [("Bb", 0, 4)], 21: [("F", 0, 4)],      # Mt 24:27, the lightning
            47: [("D", 0, 4)]}                                               # the closing line
NEW_GAIN = {8: (.065, .035, 7.5), 9: (.072, .040, 7.5), 10: (.080, .040, 7.5), 19: (.085, .050, 15.5),
            20: (.090, .055, 15.5), 21: (.100, .060, 15.5), 47: (.070, .050, 40.0)}   # pad, choir, place in the arc
MEL_GLORY = [(8, 0, "G4", 1), (8, 1, "A4", 1), (8, 2, "Bb4", 1), (8, 3, "D5", 1), (9, 0, "D5", 2), (9, 2, "C5", 1),
             (9, 3, "Bb4", 1), (10, 0, "C5", 1), (10, 1, "D5", 1), (10, 2, "E5", 1), (10, 3, "G5", 1)]


def compose():
    sc = Score(FILM)
    f = fwd                                                # story time -> film time, for everything tied to the picture
    trem = lambda t: 1.0 + 0.25 * np.sin(2 * math.pi * 5.3 * t)

    # ---- the winds
    def open_level(t):
        rush = np.where(t < 2.0, 0.06 + 1.9 * (np.clip(t, 0, 2) / 2.0) ** 2.2, 0.0)
        held = np.where(t >= 2.0, 0.34 * trem(t) * np.exp(-(t - 2.0) / 30.0), 0.0)
        return (rush + held) * ss(12.6, 10.0, t)
    sc.wind(0.0, 12.6, open_level)
    w1 = f(47.0)
    sc.wind(21.5, w1, lambda t: 0.13 * ss(21.5, 26.0, t) * ss(w1, w1 - 3.0, t) * trem(t))
    w2 = f(133.0)
    sc.wind(w2, FILM, lambda t: 0.085 * ss(w2, w2 + 6.0, t) * ss(FILM, FILM - 8.0, t) * trem(t))
    sc.swell(2.0, 1.9, 0.45, lo=2500, hi=10000, fall=0.5)
    sc.drum(2.0, 1.6, f0=92, f1=44, decay=2.4)          # the winds are stopped
    sc.sub(2.0, "D2", 7.5, 0.30, attack=0.02, release=3.0)

    # ---- drones under the first scenes
    sc.sub(2.2, "D2", 23.0, 0.10, attack=3.0, release=3.0)
    for note, g, p in (("A5", 0.012, -0.5), ("D6", 0.010, 0.5), ("E6", 0.006, 0.0)):
        sc.pad(3.0, note, 20.0, g, pan=p, bright=2.0, attack=4.0, release=4.0, send=0.9)

    # ---- harmony
    bars = [(J(k), k, items, PAD_GAIN[k], CHOIR_GAIN.get(k)) for k, items in PROG.items()]
    bars += [(j, NEW_GAIN[j][2], items, NEW_GAIN[j][0], NEW_GAIN[j][1]) for j, items in NEW_BARS.items()]
    for j, k, items, g, cg in bars:
        for chord, beat, beats in items:
            t0 = bar(j, beat)
            dur = beats * 1.0
            notes = CHORDS[chord]
            for i, note in enumerate(notes):
                sc.pad(t0, note, dur, g * (1.0 if i else 1.15), pan=(-0.5, 0.5, -0.25, 0.25)[i % 4],
                       bright=0.75 + 0.5 * min(k / 35.0, 1.0), attack=min(1.2, dur * 0.4), release=1.9)
            if k >= 6:
                sc.sub(t0, BASS[chord], dur, 0.115 + (0.04 if k >= 32 else 0.0) - (0.05 if k == 21 else 0.0),
                       attack=0.25, release=0.9)
            if cg:
                top = [n_[:-1] + str(int(n_[-1]) + 1) for n_ in notes[1:3]] + [notes[-1]]
                for i, note in enumerate(top):
                    sc.choir(t0, note, dur, cg, pan=(-0.4, 0.4, 0.0)[i], attack=min(1.5, dur * 0.45))

    # ---- the question: slow harp notes, left unanswered
    for (b_, beat, note) in ((2, 0, "D4"), (2, 2, "A4"), (3, 0, "D5"), (3, 2, "F4"), (4, 0, "Bb4"), (4, 2, "D5"), (5, 0, "E5")):
        sc.harp(bar(b_, beat), note, 0.10, pan=0.1, decay=2.6)
    sc.bell(22.9, "A5", 0.05, pan=0.3, decay=3.5)
    sc.bell(22.9, "E5", 0.04, pan=-0.2, decay=3.5)

    # ---- from the east: every new voice enters on the right and walks to the middle
    for (k, beat, note, beats) in MEL_EAST:
        t0 = bar(J(k), beat)
        sc.horn(t0, note, beats * 0.97, 0.14, pan=0.45, pan_to=0.0)
        sc.bell(t0, note[:-1] + str(int(note[-1]) + 1), 0.036, pan=0.5, decay=2.0)
    sc.swell(31.5, 3.6, 0.10, fall=2.5, pan=0.5)
    for (j, beat, note, beats) in MEL_GLORY:               # Eze 43:2 and "the rising of the sun"
        t0 = bar(j, beat)
        sc.horn(t0, note, beats * 0.97, 0.11, pan=0.4, pan_to=0.0)
        sc.bell(t0, note[:-1] + str(int(note[-1]) + 1), 0.030, pan=0.5, decay=2.2)
    sc.bell(f(44.0), "D6", 0.05, pan=0.5, decay=3.0)

    # ---- the sign: the sun, the moon, the stars
    sc.drum(f(50.2), 0.55, f0=84, f1=46, decay=1.8)
    sc.sub(f(50.2), "Eb2", 5.0, 0.12, attack=0.05, release=2.5)
    sc.drum(f(52.8), 0.45, f0=78, f1=44, decay=1.8)
    for note, g in (("D5", 0.014), ("Eb5", 0.014), ("A5", 0.009)):
        sc.pad(f(52.6), note, 5.0, g, pan=0.0, bright=1.6, attack=1.5, release=2.5, send=0.9)
    fall = ["G6", "Eb6", "D6", "C6", "Bb5", "G5", "F5", "Eb5", "D5", "C5", "Bb4", "G4", "Eb4", "C4"]
    for i, note in enumerate(fall):
        sc.bell(f(54.6) + 0.26 * i, note, 0.050 * (1.0 - 0.03 * i), pan=0.7 - 0.1 * i, decay=1.8, send=0.8)
    sc.swell(f(63.2), 2.0, 0.07, fall=3.0, pan=0.5)

    # ---- Mt 24:27: lightning from the east, heard crossing to the west
    for tb, power in Sign.BOLTS:
        sc.thunder(tb, 0.50 * power)
        sc.drum(tb + 0.05, 0.50 * power, f0=88, f1=44, decay=1.6)
        sc.bell(tb, "D6" if power > 0.9 else "Bb5", 0.03 * power, pan=0.7, decay=1.6, send=0.9)
    sc.swell(f(70.0), 4.5, 0.20, fall=2.2, pan=0.3)

    # ---- the eagle
    sc.drum(f(70.0), 0.55, decay=1.6)
    for (k, beat, note, beats) in MEL_EAGLE:
        t0 = bar(J(k), beat)
        sc.horn(t0, note, beats * 0.98, 0.18, pan=0.35, pan_to=-0.15)
        sc.pad(t0, note[:-1] + str(int(note[-1]) + 1), beats * 0.9, 0.022, pan=0.3, bright=1.4, attack=0.3, release=0.8)

    # ---- parched ground, then springs
    for i, t0 in enumerate((86.6, 87.9, 88.7, 89.8, 90.3)):
        sc.harp(f(t0), ("B2", "F#3", "B2", "D3", "F#3")[i], 0.05, pan=-0.3 + 0.15 * i, decay=0.5, send=0.2)
    spring = f(91.0)
    sc.bell(spring, "D6", 0.07, pan=0.6, decay=3.0)
    sc.bell(spring, "B5", 0.05, pan=0.3, decay=3.0)
    arps = {22: ["G3", "D4", "G4", "B4", "D5", "B4", "G4", "D4"], 23: ["F#3", "D4", "F#4", "A4", "D5", "A4", "F#4", "D4"],
            24: ["E3", "B3", "E4", "G4", "B4", "G4", "E4", "B3"], 25: ["A3", "E4", "A4", "D5", "E5", "C#5", "A4", "E4"]}
    for k, notes in arps.items():
        for i, note in enumerate(notes):
            t0 = bar(J(k), i * 0.5)
            if t0 < spring:
                continue
            sc.harp(t0, note, 0.075 + 0.006 * (k - 22), pan=0.30 - 0.12 * (k - 22) + 0.25 * math.sin(i * 1.7), decay=1.7)
            if k >= 23 and i % 2 == 0:
                sc.bell(t0 + 0.25, note[:-1] + str(int(note[-1]) + 2), 0.018, pan=-0.4 + 0.1 * i, decay=1.4, send=0.8)

    # ---- the map: a quiet pulse, then the line of light runs east
    for i in range(24):
        t0 = f(106.0) + i
        sc.drum(t0, 0.13 + 0.006 * i, f0=84, f1=56, decay=0.5, send=0.15)
        if i % 2 == 1:
            sc.drum(t0 + 0.28, 0.07 + 0.003 * i, f0=78, f1=56, decay=0.4, send=0.15)
    run = ["D3", "E3", "F#3", "A3", "B3", "D4", "E4", "F#4", "A4", "B4", "D5", "E5", "F#5", "A5", "B5", "D6"]
    for i, note in enumerate(run):
        sc.harp(f(115.5) + 2.55 * (i / (len(run) - 1)) ** 0.85, note, 0.07, pan=-0.75 + 1.5 * i / (len(run) - 1), decay=1.5)
    sc.bell(f(118.0), "A5", 0.085, pan=0.65, decay=3.4)
    sc.bell(f(118.0), "E6", 0.05, pan=0.65, decay=3.0)
    sc.bell(f(120.6), "A2", 0.16, pan=0.4, decay=6.0, send=0.9)       # the seal
    sc.bell(f(120.6), "E3", 0.08, pan=0.4, decay=5.0, send=0.9)
    sc.bell(f(126.0), "E6", 0.05, pan=0.5, decay=3.0)
    sc.swell(f(130.0), 4.0, 0.22, fall=2.4, pan=0.3)

    # ---- the conclusion: the four rising notes, now in the major
    sc.drum(f(130.0), 0.6, decay=1.8)
    for (k, beat, note, beats) in MEL_END:
        t0 = bar(J(k), beat)
        sc.horn(t0, note, beats * 0.98, 0.20, pan=0.2 if k < 34 else 0.0, pan_to=-0.1)
        sc.pad(t0, note[:-1] + str(int(note[-1]) + 1), beats * 0.92, 0.030, pan=-0.2, bright=1.5, attack=0.25, release=0.9)
        if beats >= 2:
            sc.bell(t0, note[:-1] + str(int(note[-1]) + 1), 0.035, pan=0.4, decay=2.6)
    glint = np.random.default_rng(99)                      # the lights coming on, one small bell each
    for i in range(70):
        t0 = f(132.0) + 20.0 * (i / 70.0) ** 0.8 + glint.random() * 0.3
        note = ("D6", "E6", "F#6", "A6", "B6", "D7")[int(glint.integers(0, 6))]
        sc.bell(t0, note, 0.007 + 0.006 * glint.random(), pan=float(lerp(0.7, glint.uniform(-0.8, 0.8), i / 70.0)),
                decay=1.3, send=0.9)
    sc.swell(f(142.0), 3.4, 0.26, fall=3.0)
    sc.drum(f(142.0), 0.75, f0=92, f1=46, decay=2.2)
    sc.bell(f(142.4), "D6", 0.07, pan=0.5, decay=4.0)
    sc.drum(CARD_T, 0.40, decay=2.0)
    for i, note in enumerate(("D5", "E5", "F#5", "A5")):
        sc.bell(CARD_T + 1.0 + 0.9 * i, note, 0.05, pan=0.7 - 0.3 * i, decay=3.5, send=0.85)
    sc.horn(bar(47), "D5", 3.6, 0.10, pan=0.0)             # the last bar, under the closing line
    sc.bell(bar(47), "D6", 0.045, pan=0.3, decay=4.0, send=0.9)

    # ---- the room: a large hall made from decaying noise
    n_ir = int(3.4 * SR)
    t = np.arange(n_ir) / SR
    out = sc.dry.astype(np.float64)
    nfft = 1 << int(math.ceil(math.log2(sc.n + n_ir)))
    for ch in range(2):
        ir = sc.noise(n_ir, 180, 5200, tilt=-0.25).astype(np.float64) * np.exp(-t * 6.91 / 2.9)
        ir[: int(0.012 * SR)] *= 0.0
        ir /= math.sqrt(np.sum(ir * ir))
        wet = np.fft.irfft(np.fft.rfft(sc.wet[:, ch].astype(np.float64), nfft) * np.fft.rfft(ir, nfft), nfft)[: sc.n]
        out[:, ch] += 0.95 * wet
    fade = ss(0.0, 0.05, np.arange(sc.n) / SR) * ss(FILM - 0.05, FILM - 3.5, np.arange(sc.n) / SR)
    out *= fade[:, None]
    # tone balance: clear the rumble, ease the lows, open the top
    fr = np.fft.rfftfreq(sc.n, 1.0 / SR) + 1e-6
    eq = (1.0 / np.sqrt(1.0 + (38.0 / fr) ** 4)) * 10 ** (-5.5 / 20 / (1.0 + (fr / 120.0) ** 2)) \
        * 10 ** (5.0 / 20 / (1.0 + (2400.0 / fr) ** 2))
    kw = (1.0 / (1.0 + (60.0 / fr) ** 4)) * 10 ** (4.0 / 10 / (1.0 + (1700.0 / fr) ** 2))   # K weighting, as power
    power = 0.0
    for ch in range(2):
        X = np.fft.rfft(out[:, ch]) * eq
        out[:, ch] = np.fft.irfft(X, sc.n)
        power += float(np.sum(np.abs(X) ** 2 * kw)) * 2.0 / sc.n / sc.n
    loud = -0.691 + 10.0 * math.log10(power + 1e-12)       # close to LUFS, without gating
    out *= 10 ** ((-16.0 - loud) / 20.0)
    over = np.abs(out) > 0.70                               # a soft ceiling instead of clipping
    out[over] = np.sign(out[over]) * (0.70 + 0.16 * np.tanh((np.abs(out[over]) - 0.70) / 0.16))
    return out.astype(np.float32)


def write_wav(path, audio):
    import wave
    pcm = (np.clip(audio, -1, 1) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ----------------------------------------------------------------------------- output

def parse_range(spec):
    a, b, c = (float(x) for x in spec.split(":"))
    return [a + i * c for i in range(int(round((b - a) / c)) + 1)]


def encode_range(cfg, n0, n1, path):
    """Render frames n0..n1-1 and encode them to one piece of video."""
    film = Film(cfg)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cfg.W}x{cfg.H}",
           "-r", str(cfg.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
           "-pix_fmt", "yuv420p", "-g", str(cfg.fps * 2), "-bf", "2", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(n0, n1):
        proc.stdin.write(film.frame(n).tobytes())
        if (n - n0) % 150 == 0:
            print(f"  frames {n0}-{n1}: {n - n0}/{n1 - n0}", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser(description="Compute the film God's Coming From the East.")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--still", type=float, nargs="*")
    ap.add_argument("--sheet", type=str)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--range", type=int, nargs=2, help="render only these frames to --out (used by --jobs)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--audio-only", action="store_true")
    ap.add_argument("--poster", type=float, help="write a title still from this moment of the film")
    ap.add_argument("--out", type=str)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cfg = Cfg(args.scale, args.fps)

    if args.audio_only:
        path = args.out or os.path.join(OUT, "score.wav")
        write_wav(path, compose())
        print(path)
        return
    if args.poster is not None:
        path = args.out or os.path.join(OUT, "gods_coming_from_the_east_poster.jpg")
        Image.fromarray(Film(cfg).frame(int(round(args.poster * cfg.fps)), poster=True)).save(path, quality=93)
        print(path)
        return
    if args.still is not None:
        film = Film(cfg)
        for t in args.still:
            path = args.out or os.path.join(OUT, f"still_{t:06.2f}.png")
            Image.fromarray(film.frame(int(round(t * cfg.fps)))).save(path)
            print(path)
        return
    if args.sheet:
        film = Film(cfg)
        times = parse_range(args.sheet)
        cols = args.cols
        rows = (len(times) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cfg.W, rows * cfg.H))
        for i, t in enumerate(times):
            im = Image.fromarray(film.frame(int(round(t * cfg.fps))))
            sheet.paste(im, ((i % cols) * cfg.W, (i // cols) * cfg.H))
        path = args.out or os.path.join(OUT, "sheet.jpg")
        sheet.save(path, quality=88)
        print(path)
        return
    if args.range:
        encode_range(cfg, args.range[0], args.range[1], args.out)
        return

    # the whole film: picture in parallel pieces, the score, then join them
    total = int(round(FILM * cfg.fps))
    jobs = max(1, min(args.jobs, 16))
    cuts = [round(total * i / jobs) for i in range(jobs + 1)]
    parts, procs = [], []
    for i in range(jobs):
        part = os.path.join(OUT, f"part_{i:02d}.mp4")
        parts.append(part)
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--scale", str(args.scale),
                                       "--fps", str(args.fps), "--range", str(cuts[i]), str(cuts[i + 1]), "--out", part]))
    wav = os.path.join(OUT, "score.wav")
    write_wav(wav, compose())
    print("score written", flush=True)
    if any(p.wait() != 0 for p in procs):
        raise SystemExit("a render piece failed")
    lst = os.path.join(OUT, "parts.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{p}'\n" for p in parts)
    final = args.out or os.path.join(OUT, "gods_coming_from_the_east.mp4")
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav,
                           "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", final])
    for p in parts + [lst]:
        os.remove(p)
    print(final)
    if args.scale == 1.0 and not args.out:
        web = os.path.join(OUT, "gods_coming_from_the_east_web.mp4")
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", final, "-c:v", "libx264", "-preset", "slow",
                               "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                               "-movflags", "+faststart", web])
        print(web)
        Image.fromarray(Film(cfg).frame(int(round(31.2 * cfg.fps)), poster=True)).save(
            os.path.join(OUT, "gods_coming_from_the_east_poster.jpg"), quality=93)


if __name__ == "__main__":
    main()
