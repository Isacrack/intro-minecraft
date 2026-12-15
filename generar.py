"""
Generador del Intro Pack "Aventura de bloques" (v2) para Reimagined Intro v4.
Estilo voxel / "Minecraft Legends": hora dorada, sierras de bloques en capas con
paralaje, aldea con atalaya y banderín, chispas flotantes, logotipo con relieve
tallado y música sintetizada (audio.ogg).

Uso:
    python generar.py            -> crea aventura-de-bloques.zip
    python generar.py carpeta    -> escribe el pack como carpeta desempaquetada
    python generar.py muestra    -> guarda 4 fotogramas de muestra en ./muestra

Requiere Pillow, numpy y soundfile (para el audio.ogg).
"""
import io
import json
import math
import os
import random
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# --------------------------------------------------------------------------
# Ajustes generales
# --------------------------------------------------------------------------
W, H = 1280, 720
FPS = 30
DURACION = 5.0
N_FRAMES = int(FPS * DURACION)
SEED = 26

CAM_MAX = 190.0          # recorrido de cámara en píxeles
BLOOM = 0.34
SATURACION = 1.14
CONTRASTE = 1.07

OUTNAME = "aventura-de-bloques.zip"

METADATA = {
    "id": "aventura_de_bloques",
    "name": "Aventura de bloques",
    "author": "Arena",
    "version": "2.0.0",
    "description": "Intro voxel de 5 segundos al estilo de un mundo legendario: atardecer dorado, sierras de bloques y una aldea con atalaya.",
    "fps": FPS,
}

HORIZON = 470
SUN = (int(W * 0.74), int(H * 0.50), 76)
MOON = (int(W * 0.17), int(H * 0.135), 30)

FOG_WARM = np.array([248.0, 158.0, 118.0], dtype=np.float32)
FOG_DAY = np.array([196.0, 226.0, 246.0], dtype=np.float32)


def _clamp01(x):
    return max(0.0, min(1.0, x))


def _hash01(a, b, seed=0):
    v = (a * 374761393 + b * 668265263 + seed * 362437 + 1013904223) & 0xFFFFFFFF
    v = (v ^ (v >> 13)) * 1274126177 & 0xFFFFFFFF
    v = v ^ (v >> 16)
    return (v & 0xFFFFFF) / float(0xFFFFFF)


def _fc(col, fog=0.0, fog_col=FOG_WARM):
    """Mezcla un color con la niebla."""
    if fog <= 0.0:
        return col
    out = []
    for k in range(3):
        v = col[k] * (1 - fog) + float(fog_col[k]) * fog
        out.append(int(max(0, min(255, v))))
    return tuple(out)


# --------------------------------------------------------------------------
# Cielo (precalculado)
# --------------------------------------------------------------------------
def _interp_stops(stops, n=H):
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    ys = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(ys, pos, cols[:, c]) for c in range(3)], axis=1)


SKY_STOPS_TWILIGHT = [
    (0.00, (14, 16, 52)),
    (0.18, (36, 28, 88)),
    (0.36, (96, 48, 112)),
    (0.52, (182, 72, 100)),
    (0.64, (238, 114, 88)),
    (0.74, (252, 164, 100)),
    (0.86, (255, 208, 150)),
    (1.00, (255, 236, 196)),
]

SKY_STOPS_DAY = [
    (0.00, (36, 104, 204)),
    (0.35, (76, 154, 232)),
    (0.62, (140, 202, 246)),
    (0.82, (200, 232, 252)),
    (1.00, (244, 248, 232)),
]


def _build_sky_arrays():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tw = np.repeat(_interp_stops(SKY_STOPS_TWILIGHT, H)[:, None, :], W, axis=1).astype(np.float32)

    sx, sy, sr = SUN
    d = np.sqrt(((xx - sx) / 1.55) ** 2 + ((yy - sy) * 1.02) ** 2)
    halo = (np.exp(-(d / (sr * 4.2)) ** 2) * 0.45 + np.exp(-(d / (sr * 1.5)) ** 2) * 0.60)[..., None]
    warm = np.array([255.0, 190.0, 112.0], dtype=np.float32)
    tw = tw * (1.0 - 0.26 * halo) + warm * (0.62 * halo)

    # resplandor horizontal en el horizonte
    hz = np.exp(-((yy - HORIZON) / 120.0) ** 2)[..., None]
    tw = tw + np.array([255.0, 150.0, 80.0], dtype=np.float32) * (0.18 * hz)

    # viñeta
    vx = (xx / W - 0.5) * 2
    vy = (yy / H - 0.5) * 2
    vig = 1.0 - 0.26 * np.clip((vx * vx + vy * vy) - 0.30, 0.0, None)
    tw *= vig[..., None]

    rng = np.random.default_rng(SEED)
    tw += rng.normal(0.0, 1.6, tw.shape).astype(np.float32)

    day = np.repeat(_interp_stops(SKY_STOPS_DAY, H)[:, None, :], W, axis=1).astype(np.float32)
    day *= vig[..., None]
    return np.clip(tw, 0, 255), np.clip(day, 0, 255)


SKY_TWILIGHT, SKY_DAY = _build_sky_arrays()


def _make_sun_sprite():
    r = SUN[2]
    s = r * 6
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = s / 2.0
    dist = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    out = np.zeros((s, s, 4), dtype=np.float32)
    # halo exterior (se apaga antes de llegar al borde del sprite)
    glow = np.exp(-((dist - r) / (r * 0.95)) ** 2) * 0.55
    glow *= np.clip(1.0 - dist / (s * 0.5), 0.0, 1.0) ** 1.5
    out[..., :3] = np.array([255.0, 178.0, 96.0], dtype=np.float32)
    out[..., 3] = np.clip(glow * 255, 0, 255)
    # disco con bandas
    disk = np.clip((r - dist) / 1.8 + 0.5, 0.0, 1.0)
    band = np.ones_like(disk)
    lower = yy > c + r * 0.10
    band[lower] = np.where((np.floor((yy[lower] - c) / 7.0) % 2) == 0, 1.0, 0.30)
    disk = disk * band
    t = np.clip(dist / max(r, 1.0), 0.0, 1.0)
    core = np.array([255.0, 250.0, 214.0], dtype=np.float32)
    edge = np.array([255.0, 170.0, 86.0], dtype=np.float32)
    col = core[None, None, :] * (1 - t[..., None]) + edge[None, None, :] * t[..., None]
    out[..., :3] = out[..., :3] * (1 - disk[..., None]) + col * disk[..., None]
    out[..., 3] = np.maximum(out[..., 3], disk * 255)
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")
    return im


def _make_moon_sprite():
    r = MOON[2]
    s = r * 6
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = s / 2.0
    dist = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    out = np.zeros((s, s, 4), dtype=np.float32)
    glow = np.exp(-((dist - r) / (r * 1.25)) ** 2) * 0.32
    glow *= np.clip(1.0 - dist / (s * 0.5), 0.0, 1.0) ** 1.5
    out[..., :3] = np.array([196.0, 208.0, 255.0], dtype=np.float32)
    out[..., 3] = np.clip(glow * 255, 0, 255)
    disk = np.clip((r - dist) / 1.5 + 0.5, 0.0, 1.0)
    col = np.full((s, s, 3), 0.0, dtype=np.float32) + np.array([232.0, 236.0, 248.0], dtype=np.float32)
    for (ox, oy, rr) in [(-0.30, -0.22, 0.28), (0.28, 0.10, 0.22), (-0.04, 0.36, 0.17)]:
        dd = np.sqrt((xx - (c + ox * r)) ** 2 + (yy - (c + oy * r)) ** 2)
        cr = np.clip((rr * r - dd) / 1.5 + 0.5, 0.0, 1.0)
        col = col - cr[..., None] * 30.0
    out[..., :3] = out[..., :3] * (1 - disk[..., None]) + col * disk[..., None]
    out[..., 3] = np.maximum(out[..., 3], disk * 255)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")


SUN_SPRITE = _make_sun_sprite()
MOON_SPRITE = _make_moon_sprite()


def _make_mist():
    """Banda de bruma cálida sobre el horizonte."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    a = np.exp(-((yy - (HORIZON - 16)) / 52.0) ** 2) * 0.30
    arr = np.zeros((H, W, 4), dtype=np.float32)
    arr[..., :3] = FOG_WARM
    arr[..., 3] = a * 255.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


MIST = _make_mist()


def _cloud_rects(layer, seed):
    """Nubes de bloques: lista de (x0, y, w, h) por capa."""
    rng = random.Random(seed)
    rects = []
    y_base = (46, 104, 168)[layer]
    n = (7, 6, 4)[layer]
    for _ in range(n):
        x0 = rng.uniform(0, W + 260)
        w = rng.randint(64, 150) * (0.7 + 0.22 * layer)
        h = rng.randint(14, 22) * (0.75 + 0.16 * layer)
        y = y_base + rng.randint(-16, 16)
        rects.append((x0, y + h * 0.62, w, h * 0.5))            # base
        rects.append((x0 + w * 0.14, y + h * 0.24, w * 0.68, h * 0.62))
        rects.append((x0 + w * 0.30, y, w * 0.38, h * 0.38))
    return rects


CLOUDS = [
    (10.0, 150, _cloud_rects(0, SEED + 1), (255, 216, 186), (176, 112, 150)),
    (22.0, 175, _cloud_rects(1, SEED + 2), (255, 208, 172), (158, 98, 142)),
    (40.0, 205, _cloud_rects(2, SEED + 3), (255, 200, 160), (138, 84, 130)),
]

# --------------------------------------------------------------------------
# Sierras de bloques (precalculadas)
# --------------------------------------------------------------------------
def _make_ridge(ncols, tile, base_y, base_h, amp, cap_col, body_col, fog, seed, fill_to=H + 30):
    rng = random.Random(seed)
    freqs = [1, 2, 3, 5, 8]
    amps = [amp, amp * 0.55, amp * 0.28, amp * 0.14, amp * 0.07]
    phases = [rng.uniform(0, math.tau) for _ in freqs]
    heights = []
    for c in range(ncols):
        v = base_h + sum(a * math.sin(math.tau * f * c / ncols + ph)
                         for a, f, ph in zip(amps, freqs, phases))
        heights.append(max(1, int(round(v))))

    blocks = []
    for c in range(ncols):
        h = heights[c]
        for r in range(h):
            x = c * tile
            y = base_y - (r + 1) * tile
            is_top = (r == h - 1)
            if is_top:
                base = cap_col
            else:
                t = (h - 1 - r) / max(1, h - 1)
                base = tuple(body_col[k] * (1.0 - 0.20 * t) for k in range(3))
            jit = (_hash01(c, r, seed) - 0.5) * 14.0
            col = tuple(int(max(0, min(255, base[k] + jit))) for k in range(3))
            col = _fc(col, fog)
            # lado iluminado (el sol está a la derecha): brillo en el borde derecho
            hi = _fc(tuple(min(255, int(base[k] + 15)) for k in range(3)), fog)
            blocks.append((x, y, tile, tile, col, is_top, hi))

    fill_col = _fc(tuple(int(c * 0.86) for c in body_col), fog)
    fill_hi = _fc(tuple(int(min(255, c * 0.86 + 18)) for c in body_col), fog)
    fill_sh = _fc(tuple(int(c * 0.62) for c in body_col), fog)
    span = ncols * tile
    return {
        "tile": tile, "base_y": base_y, "span": span, "heights": heights,
        "blocks": blocks, "fill_col": fill_col, "fill_hi": fill_hi, "fill_sh": fill_sh,
        "fill_to": fill_to, "fog": fog,
    }


RIDGE_FAR = _make_ridge(
    ncols=104, tile=13, base_y=488, base_h=4.9, amp=3.1,
    cap_col=(250, 196, 186), body_col=(124, 84, 146), fog=0.42, seed=SEED + 31)

RIDGE_MID = _make_ridge(
    ncols=82, tile=17, base_y=512, base_h=3.3, amp=2.5,
    cap_col=(244, 214, 214), body_col=(78, 84, 136), fog=0.22, seed=SEED + 47)

RIDGE_NEAR = _make_ridge(
    ncols=58, tile=24, base_y=554, base_h=2.6, amp=1.45,
    cap_col=(134, 184, 92), body_col=(52, 104, 66), fog=0.05, seed=SEED + 71)


# --------------------------------------------------------------------------
# Dibujo de props (bloques)
# --------------------------------------------------------------------------
def _draw_tree(d, x, base_y, scale, rng, fog=0.0, rim=True):
    tw = max(4, int(7 * scale))
    th = int((32 + rng.randint(0, 14)) * scale)
    trunk = _fc((92, 62, 40), fog)
    trunk_hi = _fc((124, 86, 54), fog)
    trunk_sh = _fc((62, 40, 26), fog)
    d.rectangle((x - tw // 2, base_y - th, x + tw // 2, base_y), fill=trunk)
    d.rectangle((x - tw // 2, base_y - th, x - tw // 2 + max(2, tw // 3), base_y), fill=trunk_hi)
    d.rectangle((x + tw // 2 - max(1, tw // 4), base_y - th, x + tw // 2, base_y), fill=trunk_sh)

    cw = int(46 * scale)
    ch = int(19 * scale)
    top_y = base_y - th - ch
    g_dark = _fc((50, 100, 48), fog)
    g_mid = _fc((74, 138, 62), fog)
    g_lite = _fc((104, 168, 80), fog)
    g_sh = _fc((34, 70, 40), fog)
    tiers = [
        (x - cw // 2, top_y, cw, ch),
        (x - int(cw * 0.38), top_y - int(ch * 0.60), int(cw * 0.76), int(ch * 0.80)),
        (x - int(cw * 0.20), top_y - int(ch * 1.12), int(cw * 0.40), int(ch * 0.60)),
    ]
    for (tx, ty, tw2, th2) in tiers:
        d.rectangle((tx, ty, tx + tw2, ty + th2), fill=g_mid)
        d.rectangle((tx, ty, tx + tw2, ty + max(2, th2 // 3)), fill=g_lite)
        d.rectangle((tx, ty + th2 - max(2, th2 // 4), tx + tw2, ty + th2), fill=g_sh)
        d.rectangle((tx, ty, tx + max(2, tw2 // 4), ty + th2), fill=g_dark)
        for _ in range(max(3, int(tw2 // 10))):
            lx = rng.randint(tx + 1, max(tx + 2, tx + tw2 - 4))
            ly = rng.randint(ty + 1, max(ty + 2, ty + th2 - 4))
            c = rng.choice((g_dark, g_mid, g_lite))
            d.rectangle((lx, ly, lx + 3, ly + 3), fill=c)
        if rim and fog < 0.2:
            # borde derecho iluminado por el sol
            d.rectangle((tx + tw2 - 3, ty + 2, tx + tw2, ty + th2 - 2), fill=(206, 196, 112))
            d.rectangle((tx + tw2 - 5, ty + 2, tx + tw2 - 3, ty + th2 - 2), fill=(150, 184, 96))


def _draw_pine(d, x, base_y, scale, rng, fog=0.0):
    tw = max(3, int(5 * scale))
    th = int((38 + rng.randint(0, 12)) * scale)
    d.rectangle((x - tw // 2, base_y - th, x + tw // 2, base_y), fill=_fc((74, 50, 36), fog))
    n = 5
    p_dark = _fc((34, 76, 54), fog)
    p_mid = _fc((48, 100, 68), fog)
    p_lite = _fc((68, 128, 84), fog)
    for i in range(n):
        t = i / (n - 1)
        w = int((44 * scale) * (1 - t * 0.78))
        y = base_y - th - int(i * 11 * scale)
        d.rectangle((x - w // 2, y - 11, x + w // 2, y), fill=p_dark)
        d.rectangle((x - w // 2, y - 11, x + w // 2, y - 7), fill=p_mid)
        d.rectangle((x + w // 2 - max(2, w // 5), y - 11, x + w // 2, y), fill=p_lite)


def _draw_house(d, x, base_y, scale=1.0):
    w = int(54 * scale)
    h = int(33 * scale)
    x0 = x - w // 2
    y0 = base_y - h
    d.rectangle((x0, y0, x0 + w, base_y), fill=(198, 188, 168))
    d.rectangle((x0, y0, x0 + max(4, int(5 * scale)), base_y), fill=(232, 222, 198))
    d.rectangle((x0 + w - max(4, int(6 * scale)), y0, x0 + w, base_y), fill=(148, 136, 118))
    for by in range(y0 + 9, base_y, 10):
        d.line((x0, by, x0 + w, by), fill=(168, 156, 136))
    # puerta
    dw, dh = int(7 * scale), int(21 * scale)
    d.rectangle((x - dw, base_y - dh, x + dw, base_y), fill=(84, 54, 34))
    d.rectangle((x - dw + 2, base_y - dh + 2, x + dw - 2, base_y - 2), fill=(126, 84, 50))
    d.rectangle((x + dw - 5, base_y - dh // 2, x + dw - 3, base_y - dh // 2 + 3), fill=(236, 200, 110))
    # ventanas encendidas
    for wx in (x - w // 2 + int(10 * scale), x + w // 2 - int(22 * scale)):
        ww, wh = int(12 * scale), int(11 * scale)
        d.rectangle((wx - 1, y0 + int(9 * scale), wx + ww + 1, y0 + int(9 * scale) + wh + 1), fill=(104, 70, 44))
        d.rectangle((wx, y0 + int(10 * scale), wx + ww, y0 + int(10 * scale) + wh), fill=(255, 206, 104))
        d.rectangle((wx + ww // 2 - 1, y0 + int(10 * scale), wx + ww // 2, y0 + int(10 * scale) + wh), fill=(126, 84, 50))
        d.rectangle((wx, y0 + int(10 * scale) + wh // 2 - 1, wx + ww, y0 + int(10 * scale) + wh // 2), fill=(126, 84, 50))
    # tejado a dos aguas escalonado
    roof_hi = (208, 80, 62)
    roof_mid = (172, 58, 48)
    roof_sh = (126, 38, 36)
    steps = 5
    for i in range(steps):
        rw = w + int(18 * scale) - i * int(13 * scale)
        ry = y0 - 2 - i * int(8 * scale)
        d.rectangle((x - rw // 2, ry, x + rw // 2, ry + int(9 * scale)), fill=roof_mid)
        d.rectangle((x - rw // 2, ry, x + rw // 2, ry + max(2, int(3 * scale))), fill=roof_hi)
        d.rectangle((x - rw // 2, ry + int(7 * scale), x + rw // 2, ry + int(9 * scale)), fill=roof_sh)
    # chimenea
    d.rectangle((x + int(12 * scale), y0 - int(30 * scale), x + int(21 * scale), y0 - int(6 * scale)),
                fill=(158, 150, 136))
    d.rectangle((x + int(11 * scale), y0 - int(32 * scale), x + int(22 * scale), y0 - int(28 * scale)),
                fill=(120, 112, 100))


def _draw_tower(d, x, base_y, scale=1.0):
    w = int(40 * scale)
    h = int(92 * scale)
    step = int(12 * scale)
    for i, by in enumerate(range(base_y, base_y - h, -step)):
        c = 176 if i % 2 == 0 else 154
        d.rectangle((x - w // 2, by - step, x + w // 2, by), fill=(c, c - 8, c - 20))
        d.rectangle((x - w // 2, by - step, x - w // 2 + max(3, w // 6), by), fill=(c + 26, c + 18, c + 2))
        d.rectangle((x + w // 2 - max(3, w // 6), by - step, x + w // 2, by), fill=(c - 34, c - 36, c - 42))
        if i % 2 == 0:
            d.rectangle((x - w // 2, by - step, x + w // 2, by - step + 2), fill=(104, 96, 86))
    top = base_y - h
    # ensanchamiento superior y almenas
    ew = w + int(14 * scale)
    d.rectangle((x - ew // 2, top - int(12 * scale), x + ew // 2, top + int(4 * scale)), fill=(158, 152, 138))
    d.rectangle((x - ew // 2, top - int(12 * scale), x - ew // 2 + 6, top + int(4 * scale)), fill=(196, 190, 172))
    n_mer = 5
    mw = int(ew / (n_mer * 2 - 1))
    for i in range(n_mer):
        ax = x - ew // 2 + i * mw * 2
        d.rectangle((ax, top - int(26 * scale), ax + mw, top - int(12 * scale)), fill=(170, 164, 148))
        d.rectangle((ax, top - int(26 * scale), ax + max(2, mw // 3), top - int(12 * scale)), fill=(206, 200, 180))
    # ventanas encendidas
    for wy in range(top + int(20 * scale), base_y - int(26 * scale), int(30 * scale)):
        d.rectangle((x - 5, wy, x + 5, wy + 13), fill=(255, 204, 102))
        d.rectangle((x - 5, wy, x - 2, wy + 13), fill=(255, 234, 170))
        d.rectangle((x - 7, wy - 2, x + 7, wy), fill=(112, 104, 92))
    # mástil y banderín ondeando
    px = x
    py = top - int(26 * scale)
    mast_h = int(40 * scale)
    d.rectangle((px - 2, py - mast_h, px + 2, py), fill=(84, 58, 38))
    d.rectangle((px - 2, py - mast_h, px, py), fill=(120, 86, 56))
    tail = int(7 * math.sin(_TIME * 4.5))
    d.polygon([(px + 2, py - mast_h + 2), (px + int(40 * scale), py - mast_h + 13 + tail),
               (px + 2, py - mast_h + 26)], fill=(188, 46, 42))
    d.polygon([(px + 2, py - mast_h + 6), (px + int(26 * scale), py - mast_h + 13 + tail // 2),
               (px + 2, py - mast_h + 21)], fill=(240, 92, 72))


def _draw_ruin(d, x, base_y, scale=1.0, rng=None):
    rng = rng or random
    w = int(15 * scale)
    rows = rng.randint(3, 6)
    step = int(9 * scale)
    for i in range(rows):
        by = base_y - i * step
        c = 200 if i % 2 == 0 else 178
        d.rectangle((x - w // 2, by - step, x + w // 2, by), fill=(c, c - 10, c - 26))
        d.rectangle((x - w // 2, by - step, x - w // 2 + max(2, w // 4), by), fill=(c + 24, c + 14, c - 4))
        d.rectangle((x + w // 2 - max(2, w // 4), by - step, x + w // 2, by), fill=(c - 36, c - 40, c - 46))
    if rng.random() < 0.6:
        d.rectangle((x - w // 2 - 4, base_y - rows * step - 5, x + w // 2 + 4, base_y - rows * step),
                    fill=(150, 148, 128))
    # musgo
    d.rectangle((x - w // 2, base_y - 5, x - w // 2 + 5, base_y), fill=(84, 128, 70))


def _draw_bush(d, x, base_y, rng):
    col = (62, 112, 56)
    col2 = (86, 146, 70)
    w = rng.randint(14, 26)
    h = rng.randint(8, 14)
    d.rectangle((x - w // 2, base_y - h, x + w // 2, base_y), fill=col)
    d.rectangle((x - w // 2, base_y - h, x + w // 2, base_y - h + 4), fill=col2)
    for _ in range(3):
        bx = rng.randint(x - w // 2 + 1, x + w // 2 - 4)
        by = rng.randint(base_y - h + 2, base_y - 3)
        d.rectangle((bx, by, bx + 3, by + 3), fill=rng.choice((col, col2)))


def _draw_grass(d, x, base_y, rng):
    c = rng.choice(((92, 146, 64), (122, 174, 82), (76, 124, 56)))
    h = rng.randint(5, 10)
    d.rectangle((x, base_y - h, x + 2, base_y), fill=c)
    d.rectangle((x + 3, base_y - h + 2, x + 5, base_y), fill=c)


def _draw_flowers(d, x, base_y, rng):
    for i in range(rng.randint(2, 4)):
        fx = x + i * 6
        h = rng.randint(4, 8)
        d.rectangle((fx, base_y - h, fx + 1, base_y), fill=(82, 128, 58))
        col = rng.choice(((244, 122, 110), (252, 214, 96), (246, 246, 240), (190, 132, 232)))
        d.rectangle((fx - 1, base_y - h - 3, fx + 2, base_y - h), fill=col)


def _draw_beacon(d, x, base_y, scale=1.0):
    """Faro/hoguera con luz cálida (punto de interés)."""
    w = int(12 * scale)
    d.rectangle((x - w // 2, base_y - 8, x + w // 2, base_y), fill=(110, 102, 92))
    d.rectangle((x - w // 2, base_y - 8, x, base_y), fill=(140, 132, 120))
    d.rectangle((x - 2, base_y - 18, x + 2, base_y - 8), fill=(96, 70, 44))
    flame = 0.5 + 0.5 * math.sin(_TIME * 9.0 + x)
    fh = int(10 + 5 * flame)
    d.rectangle((x - 5, base_y - 18 - fh, x + 5, base_y - 18), fill=(255, 148, 54))
    d.rectangle((x - 3, base_y - 18 - fh - 4, x + 3, base_y - 18), fill=(255, 220, 130))
    d.rectangle((x - 1, base_y - 18 - fh - 8, x + 1, base_y - 18), fill=(255, 248, 208))


# --------------------------------------------------------------------------
# Props de la sierra cercana (posiciones fijas en el espacio de la sierra)
# --------------------------------------------------------------------------
def _build_near_props():
    r = RIDGE_NEAR
    tile, ncols, base_y, heights, span = r["tile"], len(r["heights"]), r["base_y"], r["heights"], r["span"]
    props = []
    used = set()

    def top_y(c):
        return base_y - heights[c] * tile

    # estructuras fijas
    estructuras = [(0.20, "tower"), (0.10, "house"), (0.31, "house"), (0.50, "house"),
                   (0.63, "ruin"), (0.78, "house"), (0.90, "ruin"), (0.43, "beacon"),
                   (0.70, "beacon")]
    for frac, kind in estructuras:
        c0 = int(frac * (ncols - 1))
        best = None
        for dc in range(0, 6):
            for c in (c0 - dc, c0 + dc):
                if 0 <= c < ncols and c not in used and heights[c] >= 2:
                    best = c
                    break
            if best is not None:
                break
        if best is None:
            continue
        used.add(best)
        props.append((kind, best * tile + tile // 2, top_y(best)))

    # vegetación repartida
    rng = random.Random(SEED + 811)
    for c in range(ncols):
        if c in used:
            continue
        h = heights[c]
        if h >= 3:
            v = rng.random()
            if v < 0.55:
                props.append(("tree", c * tile + rng.randint(4, tile - 4), top_y(c)))
            elif v < 0.80:
                props.append(("bush", c * tile + rng.randint(6, tile - 6), top_y(c)))
            else:
                props.append(("grass", c * tile + rng.randint(4, tile - 8), top_y(c)))
        elif h >= 2:
            v = rng.random()
            if v < 0.38:
                props.append(("tree", c * tile + rng.randint(4, tile - 4), top_y(c)))
            elif v < 0.78:
                props.append(("grass", c * tile + rng.randint(4, tile - 8), top_y(c)))
                if rng.random() < 0.5:
                    props.append(("flower", c * tile + rng.randint(4, tile - 10), top_y(c)))
            else:
                props.append(("bush", c * tile + rng.randint(6, tile - 6), top_y(c)))
        else:
            if rng.random() < 0.5:
                props.append(("grass", c * tile + rng.randint(4, tile - 8), top_y(c)))
            if rng.random() < 0.25:
                props.append(("flower", c * tile + rng.randint(4, tile - 10), top_y(c)))
    return props


NEAR_PROPS = _build_near_props()


def _build_mid_pines():
    """Pinos en silueta sobre la sierra media para dar profundidad."""
    r = RIDGE_MID
    tile, ncols, base_y, heights = r["tile"], len(r["heights"]), r["base_y"], r["heights"]
    rng = random.Random(SEED + 907)
    out = []
    for c in range(ncols):
        if heights[c] >= 3 and rng.random() < 0.34:
            out.append((c * tile + tile // 2, base_y - heights[c] * tile,
                        0.55 + rng.random() * 0.30))
    return out


MID_PINES = _build_mid_pines()


# --------------------------------------------------------------------------
# Logotipo y subtítulo (precalculados)
# --------------------------------------------------------------------------
def _font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_logo(text, max_width, face_top, face_mid, face_bot, out_col, edge_col):
    size = 96
    while size > 16:
        f = _font(size)
        tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
        box = tmp.textbbox((0, 0), text, font=f)
        if box[2] - box[0] <= max_width:
            break
        size -= 2
    box = tmp.textbbox((0, 0), text, font=f)
    pad = 26
    w = box[2] - box[0] + pad * 2
    h = box[3] - box[1] + pad * 2
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((pad - box[0], pad - box[1]), text, font=f, fill=255)
    m = np.asarray(mask).astype(np.float32) / 255.0
    out_mask = np.asarray(mask.filter(ImageFilter.MaxFilter(9))).astype(np.float32) / 255.0

    extrude = max(6, int(size * 0.16))
    sh_dx, sh_dy = 7, 11
    cw = w + extrude + sh_dx + 8
    ch = h + extrude + sh_dy + 8
    canvas = np.zeros((ch, cw, 4), dtype=np.float32)

    def put(mask2d, color, alpha, dx, dy):
        hh, ww = mask2d.shape
        y0, x0 = dy, dx
        y1, x1 = y0 + hh, x0 + ww
        region = canvas[y0:y1, x0:x1]
        a = (mask2d * alpha)[..., None]
        region[..., :3] = region[..., :3] * (1 - a) + np.array(color, dtype=np.float32) * a
        region[..., 3] = np.maximum(region[..., 3], (mask2d * alpha) * 255.0)

    # sombra proyectada
    put(out_mask, (10, 6, 10), 0.55, sh_dx, sh_dy)
    # extrusión 3D (de abajo arriba)
    for dstep in range(extrude, 0, -1):
        t = dstep / extrude
        col = tuple(int(out_col[k] * (0.55 + 0.55 * (1 - t))) for k in range(3))
        put(out_mask, col, 1.0, 0, dstep)
    # contorno oscuro
    put(out_mask, out_col, 1.0, 0, 0)
    # cara con degradado
    face = np.zeros((ch, cw), dtype=np.float32)
    face[:h, :w] = m
    ys = np.arange(ch, dtype=np.float32)
    top_y, bot_y = float(pad), float(pad + (box[3] - box[1]))
    tt = np.clip((ys - top_y) / max(1.0, bot_y - top_y), 0, 1)[:, None]
    # degradado en tres tramos
    c_top = np.array(face_top, dtype=np.float32)
    c_mid = np.array(face_mid, dtype=np.float32)
    c_bot = np.array(face_bot, dtype=np.float32)
    grad = np.where(tt < 0.55,
                    c_top[None, :] + (c_mid - c_top)[None, :] * (tt / 0.55),
                    c_mid[None, :] + (c_bot - c_mid)[None, :] * ((tt - 0.55) / 0.45))
    grad2d = np.repeat(grad[:, None, :], cw, axis=1)
    a = face[..., None]
    canvas[..., :3] = canvas[..., :3] * (1 - a) + grad2d * a
    canvas[..., 3] = np.maximum(canvas[..., 3], face * 255.0)
    # bisel: luz arriba, sombra abajo
    hi = np.clip(face - np.roll(face, 3, axis=0), 0, 1)[..., None]
    lo = np.clip(face - np.roll(face, -3, axis=0), 0, 1)[..., None]
    canvas[..., :3] = canvas[..., :3] * (1 - hi) + np.array([255, 252, 232], dtype=np.float32) * hi
    canvas[..., :3] = canvas[..., :3] * (1 - lo * 0.75) + np.array([168, 96, 36], dtype=np.float32) * (lo * 0.75)
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), "RGBA")

    # halo cálido
    glow_a = np.zeros((ch, cw), dtype=np.float32)
    glow_a[:h, :w] = out_mask
    glow = Image.fromarray((np.clip(glow_a, 0, 1) * 255).astype(np.uint8), "L")
    glow = glow.filter(ImageFilter.GaussianBlur(12))
    ga = np.asarray(glow).astype(np.float32) / 255.0
    gcanvas = np.zeros((ch, cw, 4), dtype=np.float32)
    gcanvas[..., :3] = np.array([255, 176, 88], dtype=np.float32)
    gcanvas[..., 3] = np.clip(ga * 1.5, 0, 1) * 190.0
    glow_img = Image.fromarray(np.clip(gcanvas, 0, 255).astype(np.uint8), "RGBA")
    return {"img": img, "glow": glow_img, "size": (cw, ch)}


def _build_subtitle(text):
    f = _font(24)
    tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
    box = tmp.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    pad_x, pad_y = 30, 12
    w = tw + pad_x * 2
    h = th + pad_y * 2
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # cinta oscura con borde dorado y muescas
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=10, fill=(30, 18, 12, 208),
                        outline=(255, 206, 116, 230), width=2)
    d.rectangle((10, 3, w - 11, 4), fill=(255, 232, 170, 90))
    d.text((pad_x - box[0], pad_y - box[1]), text, font=f, fill=(255, 244, 216, 255))
    # diamantes ornamentales
    cy = h // 2
    for dx in (11, w - 12):
        d.polygon([(dx, cy - 5), (dx + 5, cy), (dx, cy + 5), (dx - 5, cy)], fill=(255, 210, 122, 255))
    return img


LOGO = _build_logo("AVENTURA DE BLOQUES", 1010,
                   (255, 246, 196), (255, 202, 90), (236, 138, 48),
                   (52, 30, 16), None)
SUBTITLE = _build_subtitle("UN MUNDO POR DESCUBRIR")

LOGO_X = (W - LOGO["size"][0]) // 2
LOGO_Y = 132
SUB_X = (W - SUBTITLE.size[0]) // 2
SUB_Y = LOGO_Y + 150


def _paste_scaled_alpha(dst, sprite, xy, alpha):
    """Pega un sprite RGBA modulando su alfa (0..1)."""
    if alpha >= 0.999:
        dst.alpha_composite(sprite, xy)
        return
    if alpha <= 0.002:
        return
    arr = np.asarray(sprite).astype(np.float32)
    arr[..., 3] *= alpha
    tmp = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    dst.alpha_composite(tmp, xy)


# --------------------------------------------------------------------------
# Fotograma
# --------------------------------------------------------------------------
_TIME = 0.0


def _ease_cam(p):
    # arranque suave y frenada al final
    return p * p * (3 - 2 * p)


def _draw_ridge(img, ridge, offset, alpha=1.0):
    d = ImageDraw.Draw(img, "RGBA")
    span = ridge["span"]
    tile = ridge["tile"]
    o = int(offset) % span
    # relleno inferior
    fill = ridge["fill_col"]
    hi = ridge["fill_hi"]
    sh = ridge["fill_sh"]
    if alpha >= 1.0:
        x = -o
        while x < W:
            d.rectangle((x, ridge["base_y"], x + span, ridge["fill_to"]), fill=fill)
            d.rectangle((x, ridge["base_y"] - 3, x + span, ridge["base_y"]), fill=hi)
            # sombreado de acantilado: bandas que se oscurecen hacia abajo
            y = ridge["base_y"] + 3
            step = max(8, tile // 2)
            k = 0
            while y < ridge["fill_to"]:
                t = min(1.0, (y - ridge["base_y"]) / 150.0)
                a = int(10 + 58 * t)
                if k % 2 == 0:
                    d.rectangle((x, y, x + span, y + step), fill=sh + (a,))
                y += step
                k += 1
            # juntas verticales de bloque
            xx = x
            while xx < x + span:
                d.rectangle((xx, ridge["base_y"] + 3, xx + 2, ridge["fill_to"]), fill=sh + (42,))
                xx += tile
            x += span
    for (bx, by, bw, bh, col, is_top, hi_col) in ridge["blocks"]:
        x0 = bx - o
        if x0 > W:
            x0 -= span
        if x0 + bw < 0:
            x0 += span
        if x0 + bw < 0 or x0 > W:
            continue
        if alpha < 1.0:
            col = tuple(int(c * alpha) for c in col)
        d.rectangle((x0, by, x0 + bw, by + bh), fill=col)
        # borde derecho iluminado
        d.rectangle((x0 + bw - 2, by, x0 + bw, by + bh), fill=hi_col)
        if is_top:
            d.rectangle((x0, by, x0 + bw, by + 3), fill=hi_col)
        # junta horizontal sutil
        d.line((x0, by + bh - 1, x0 + bw, by + bh - 1),
               fill=tuple(max(0, c - 11) for c in col))


def _draw_clouds(d, t, luz):
    for (speed, alpha, rects, top_col, bot_col) in CLOUDS:
        off = (speed * t) % (W + 400)
        for (x0, y, w, h) in rects:
            x = (x0 - off) % (W + 400) - 200
            if x > W or x + w < 0:
                continue
            tc = tuple(int(top_col[k] * (1 - luz) + 250 * luz) for k in range(3))
            bc = tuple(int(bot_col[k] * (1 - luz) + 178 * luz) for k in range(3))
            d.rectangle((x, y, x + w, y + h), fill=tc + (alpha,))
            d.rectangle((x, y + h * 0.55, x + w, y + h), fill=bc + (int(alpha * 0.85),))


def _draw_stars(d, strength):
    if strength <= 0.02:
        return
    rng = random.Random(SEED + 13)
    for _ in range(110):
        x = rng.randint(2, W - 4)
        y = rng.randint(2, int(HORIZON * 0.62))
        base = rng.uniform(0.35, 1.0)
        ph = rng.uniform(0, math.tau)
        sp = rng.uniform(2.0, 5.0)
        tw = 0.55 + 0.45 * math.sin(ph + sp * _TIME)
        a = int(255 * base * tw * strength)
        if a <= 4:
            continue
        s = 2 if base < 0.8 else 3
        d.rectangle((x, y, x + s, y + s), fill=(255, 248, 226, min(255, a)))
        if base > 0.90:
            d.rectangle((x - 1, y + s // 2, x + s + 1, y + s // 2 + 1), fill=(255, 244, 210, int(a * 0.28)))
            d.rectangle((x + s // 2, y - 1, x + s // 2 + 1, y + s + 1), fill=(255, 244, 210, int(a * 0.28)))


def _foreground_palette(luz):
    if luz < 0.5:
        return {
            "dirt": ((56, 40, 28), (48, 34, 24), (62, 44, 30)),
            "dirt_sh": (32, 22, 16),
            "grass": (88, 140, 68),
            "grass_lo": (58, 98, 52),
            "sil": (16, 24, 30),
            "sil_hi": (32, 46, 44),
            "sil_far": (40, 46, 62),
            "rim": (255, 150, 74),
        }
    return {
        "dirt": ((70, 50, 32), (60, 42, 28), (78, 56, 36)),
        "dirt_sh": (42, 30, 20),
        "grass": (108, 168, 78),
        "grass_lo": (76, 126, 62),
        "sil": (22, 38, 40),
        "sil_hi": (42, 64, 56),
        "sil_far": (62, 86, 96),
        "rim": (255, 190, 110),
    }


def _draw_silhouette_tree(d, x, base_y, scale, rng, col, col_hi, rim, rim_a=210):
    """Pino en silueta para el primer plano (aspecto de recorte)."""
    tw = max(6, int(8 * scale))
    th = int(26 * scale)
    d.rectangle((x - tw // 2, base_y - th, x + tw // 2, base_y), fill=col)
    d.rectangle((x + tw // 2 - max(2, tw // 3), base_y - th, x + tw // 2, base_y), fill=col_hi)
    # copa escalonada: pisos que se estrechan hacia la punta
    n = 7
    tier_h = int(18 * scale)
    tier_step = int(7 * scale)
    max_w = int(58 * scale)
    for i in range(n):
        t = i / (n - 1)
        w = int(max_w * (1.0 - 0.74 * t))
        y = base_y - th - i * tier_step - tier_h
        jitter = rng.randint(-2, 2)
        x0 = x - w // 2 + jitter
        d.rectangle((x0, y, x0 + w, y + tier_h + 3), fill=col)
        # cara izquierda un poco más clara y borde derecho con contraluz
        d.rectangle((x0, y, x0 + max(2, w // 5), y + tier_h + 3), fill=col_hi)
        rx = x0 + w
        if i > 0:
            d.rectangle((rx - 2, y + 2, rx, y + tier_h + 1), fill=rim + (int(rim_a * 0.75),))
    tip_w = max(4, int(6 * scale))
    tip_y = base_y - th - (n - 1) * tier_step - tier_h
    d.rectangle((x - tip_w // 2, tip_y - int(8 * scale), x + tip_w // 2, tip_y + 2), fill=col)
    d.rectangle((x + tip_w // 2 - 2, tip_y - int(8 * scale), x + tip_w // 2, tip_y + 2),
                fill=rim + (rim_a,))


def _draw_foreground(img, offset, luz):
    pal = _foreground_palette(luz)
    d = ImageDraw.Draw(img, "RGBA")
    slab_top = 676

    # --- losa de tierra con hierba ---
    x = -60 - int(offset) % 52 - 52
    idx = 0
    while x < W + 60:
        w = 38 + (idx * 17 + 5) % 15
        c = pal["dirt"][idx % 3]
        d.rectangle((x, slab_top, x + w, H), fill=c)
        d.rectangle((x, slab_top, x + 3, H), fill=pal["dirt_sh"])
        d.rectangle((x + w - 3, slab_top, x + w, H), fill=pal["dirt_sh"])
        for k in range(2):
            hx = x + 8 + k * 14
            hy = slab_top + 22 + ((idx + k * 3) % 4) * 9
            d.rectangle((hx, hy, hx + 7, hy + 4), fill=pal["dirt_sh"])
        d.rectangle((x, slab_top, x + w, slab_top + 10), fill=pal["grass"])
        d.rectangle((x - 1, slab_top, x + w + 1, slab_top + 3), fill=pal["grass"])
        d.rectangle((x, slab_top + 10, x + w, slab_top + 13), fill=pal["grass_lo"])
        nb = 2 + (idx % 3)
        for k in range(nb):
            gx = x + 4 + k * (w // (nb + 1)) + (idx * 5 + k * 3) % 5
            gh = 5 + ((idx + k * 2) % 4) * 3
            d.rectangle((gx, slab_top - gh, gx + 4, slab_top), fill=pal["grass"])
        x += w
        idx += 1

    # --- dos pinos grandes enmarcando los laterales ---
    for (bx, sc, shift, sd) in [(118, 2.30, 0.34, 1), (W - 104, 2.05, 0.30, 2)]:
        x = int(bx - offset * shift)
        _draw_silhouette_tree(d, x, slab_top + 8, sc, random.Random(SEED + sd),
                              pal["sil"], pal["sil_hi"], pal["rim"])
    # arbustos oscuros que asoman tras la losa
    for (bx, bw, bh, shift) in [(330, 62, 16, 0.55), (704, 50, 12, 0.42), (1006, 54, 14, 0.6)]:
        x = int(bx - offset * shift) % (W + 240) - 120
        d.rectangle((x, slab_top - bh + 4, x + bw, slab_top + 4), fill=pal["sil"])
        d.rectangle((x + 8, slab_top - bh, x + bw - 10, slab_top - bh + 8), fill=pal["sil"])
        d.rectangle((x + 18, slab_top - bh - 5, x + bw - 24, slab_top - bh + 4), fill=pal["sil"])
        d.rectangle((x + 18, slab_top - bh - 5, x + bw - 24, slab_top - bh - 1), fill=pal["sil_hi"])


def render_frame(i):
    global _TIME
    t = i / FPS
    _TIME = t
    p = i / max(1, N_FRAMES - 1)
    cam = _ease_cam(p) * CAM_MAX
    luz = _clamp01((p - 0.58) / 0.42) * 0.20

    # --- cielo ---
    if luz > 0:
        sky = SKY_TWILIGHT + (SKY_DAY - SKY_TWILIGHT) * luz
    else:
        sky = SKY_TWILIGHT
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")

    _draw_stars(d, max(0.0, 0.60 - luz * 3.0))

    # astros
    mx, my, mr = MOON
    img.alpha_composite(MOON_SPRITE, (mx - MOON_SPRITE.size[0] // 2, my - MOON_SPRITE.size[1] // 2))
    sx, sy, sr = SUN
    img.alpha_composite(SUN_SPRITE, (sx - SUN_SPRITE.size[0] // 2, sy - SUN_SPRITE.size[1] // 2))

    # nubes
    d = ImageDraw.Draw(img, "RGBA")
    _draw_clouds(d, t, luz)

    # --- sierra lejana ---
    _draw_ridge(img, RIDGE_FAR, cam * 0.12)
    img.alpha_composite(MIST, (0, 0))

    # --- sierra media + pinos en silueta ---
    _draw_ridge(img, RIDGE_MID, cam * 0.30)
    d = ImageDraw.Draw(img, "RGBA")
    span_m = RIDGE_MID["span"]
    om = int(cam * 0.30) % span_m
    for (px, py, sc) in MID_PINES:
        x0 = px - om
        if x0 > W:
            x0 -= span_m
        if x0 + 40 < 0:
            x0 += span_m
        if -40 < x0 < W + 40:
            _draw_pine(d, x0, py + 4, sc, random.Random(SEED + int(px)), fog=0.24)

    # --- sierra cercana + props ---
    _draw_ridge(img, RIDGE_NEAR, cam * 0.62)
    d = ImageDraw.Draw(img, "RGBA")
    span_n = RIDGE_NEAR["span"]
    on = int(cam * 0.62) % span_n
    rngp = random.Random(SEED + 1400)
    for (kind, px, py) in NEAR_PROPS:
        x0 = px - on
        if x0 > W:
            x0 -= span_n
        if x0 + 100 < 0:
            x0 += span_n
        if x0 < -100 or x0 > W + 100:
            continue
        if kind == "tree":
            _draw_tree(d, x0, py + 3, 0.62 + ((px // 7) % 5) * 0.06, rngp, fog=0.05)
        elif kind == "house":
            _draw_house(d, x0, py + 3, 0.92)
        elif kind == "tower":
            _draw_tower(d, x0, py + 3, 1.12)
        elif kind == "ruin":
            _draw_ruin(d, x0, py + 3, 0.95, random.Random(SEED + px))
        elif kind == "beacon":
            _draw_beacon(d, x0, py + 3, 1.0)
        elif kind == "bush":
            _draw_bush(d, x0, py + 3, random.Random(SEED + px))
        elif kind == "grass":
            _draw_grass(d, x0, py + 3, random.Random(SEED + px))
        elif kind == "flower":
            _draw_flowers(d, x0, py + 3, random.Random(SEED + px))

    # --- partículas: chispas y luciérnagas ---
    rngq = random.Random(SEED + 1500)
    for _ in range(72):
        px0 = rngq.uniform(0, W)
        sp = rngq.uniform(10, 34)
        py0 = (rngq.uniform(0, H + 90) - sp * t * 1.5) % (H + 90) - 45
        px = (px0 - t * 16 + math.sin(t * 1.2 + px0) * 16) % W
        size = rngq.choice((2, 2, 3, 3, 4))
        a = rngq.uniform(0.30, 0.85)
        col = rngq.choice(((255, 208, 120), (255, 164, 84), (255, 240, 196)))
        tw = 0.55 + 0.45 * math.sin(t * 2.4 + px0)
        alpha = int(255 * a * tw)
        if alpha < 8:
            continue
        d.rectangle((px, py0, px + size, py0 + size), fill=col + (alpha,))
        if size >= 3:
            d.rectangle((px - 1, py0 + 1, px + size + 1, py0 + size - 1), fill=col + (alpha // 3,))

    # --- primer plano ---
    _draw_foreground(img, cam * 1.35, luz)

    # --- logotipo ---
    fade_in = _clamp01((t - 0.85) / 0.70)
    fade_out = 1.0 - _clamp01((t - 4.30) / 0.55)
    fade = min(fade_in, fade_out)
    if fade > 0.002:
        ease = 1.0 - (1.0 - fade_in) ** 3
        dy = int((1.0 - ease) * 30)
        _paste_scaled_alpha(img, LOGO["glow"], (LOGO_X, LOGO_Y + 34 + dy), fade * 0.9)
        _paste_scaled_alpha(img, LOGO["img"], (LOGO_X, LOGO_Y + dy), fade)
        _paste_scaled_alpha(img, SUBTITLE, (SUB_X, SUB_Y + dy // 2), fade)

    # --- postproceso ---
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr = _bloom(arr)
    arr = _grade(arr)
    fade_out_black = 1.0
    if i > N_FRAMES - 13:
        fade_out_black = max(0.0, 1.0 - (i - (N_FRAMES - 13)) / 12.0)
    if fade_out_black < 1.0:
        arr *= fade_out_black
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


# --------------------------------------------------------------------------
# Postproceso
# --------------------------------------------------------------------------
def _bloom(arr):
    lum = (arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722) / 255.0
    mask = np.clip((lum - 0.70) / 0.30, 0, 1) ** 1.3
    bright = np.clip(arr * mask[..., None], 0, 255).astype(np.uint8)
    small = Image.fromarray(bright, "RGB").resize((W // 4, H // 4), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(5))
    up = small.resize((W, H), Image.BILINEAR)
    return arr + np.asarray(up).astype(np.float32) * BLOOM


def _grade(arr):
    lum = (arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722)[..., None]
    arr = lum + (arr - lum) * SATURACION
    arr = (arr - 128.0) * CONTRASTE + 128.0
    light = np.clip(lum / 255.0, 0, 1)
    warm = np.array([10.0, 4.0, -7.0], dtype=np.float32)
    cool = np.array([-5.0, -1.0, 9.0], dtype=np.float32)
    arr = arr + warm * light + cool * (1 - light)
    return np.clip(arr, 0, 255)


# --------------------------------------------------------------------------
# Audio sintetizado (audio.ogg): tambores, pad y arpegio
# --------------------------------------------------------------------------
def _synth_audio(path="audio.ogg", sr=44100):
    try:
        import soundfile as sf
    except ImportError:
        return False
    n = int(sr * DURACION)
    buf = np.zeros((n, 2), dtype=np.float32)

    def add(sig, start, gain=1.0, pan=0.0):
        i0 = int(start * sr)
        if i0 >= n:
            return
        m = min(len(sig), n - i0)
        if m <= 0:
            return
        left = math.cos((pan + 1) * math.pi / 4)
        right = math.sin((pan + 1) * math.pi / 4)
        buf[i0:i0 + m, 0] += sig[:m] * gain * left
        buf[i0:i0 + m, 1] += sig[:m] * gain * right

    def env_exp(length, decay, attack=0.005):
        t = np.arange(int(length * sr)) / sr
        a = np.minimum(1.0, t / max(attack, 1e-4))
        return a * np.exp(-t / decay)

    def kick(length=0.5, f0=110, f1=42):
        t = np.arange(int(length * sr)) / sr
        f = f1 + (f0 - f1) * np.exp(-t * 26)
        ph = 2 * np.pi * np.cumsum(f) / sr
        return np.sin(ph) * env_exp(length, 0.16, 0.002)

    def tom(length=0.45, f0=160, f1=80):
        t = np.arange(int(length * sr)) / sr
        f = f1 + (f0 - f1) * np.exp(-t * 18)
        ph = 2 * np.pi * np.cumsum(f) / sr
        return np.sin(ph) * env_exp(length, 0.13, 0.003)

    def snare(length=0.22, seed=3):
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 1, int(length * sr)).astype(np.float32)
        # filtro pasa-banda sencillo (vectorizado)
        y = np.empty_like(noise)
        acc = 0.0
        alpha = 0.35
        for i in range(len(noise)):
            acc += alpha * (noise[i] - acc)
            y[i] = acc
        t = np.arange(len(y)) / sr
        return (y * 0.9 + np.sin(2 * np.pi * 190 * t) * 0.4) * env_exp(length, 0.07, 0.001)

    def note(freq, dur=0.5, wave_type="tri", decay=0.35):
        t = np.arange(int(dur * sr)) / sr
        if wave_type == "tri":
            s = 2 / np.pi * np.arcsin(np.sin(2 * np.pi * freq * t))
        elif wave_type == "saw":
            s = 2 * (t * freq - np.floor(0.5 + t * freq))
        else:
            s = np.sin(2 * np.pi * freq * t)
        return s * env_exp(dur, decay, 0.01)

    def pad(freqs, dur, gain=0.04):
        t = np.arange(int(dur * sr)) / sr
        out = np.zeros_like(t)
        for f in freqs:
            out += np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2 * t + 0.5)
            out += 0.2 * np.sin(2 * np.pi * f * 0.5 * t)
        env = np.minimum(1.0, t / 0.8) * np.minimum(1.0, (dur - t) / 0.9)
        return out * env * gain / max(1, len(freqs))

    # pad: La menor -> Fa -> Do -> Sol
    chord_len = DURACION / 4
    chords = [
        [110.0, 164.81, 220.0],
        [87.31, 130.81, 174.61],
        [130.81, 164.81, 196.0],
        [98.0, 146.83, 196.0],
    ]
    for i, ch in enumerate(chords):
        add(pad(ch, chord_len + 0.4), i * chord_len, gain=0.9, pan=0.0)

    # tambores a 120 bpm (negra = 0.5 s)
    beat = 0.5
    for b in range(int(DURACION / beat)):
        tt = b * beat
        if b % 4 == 0:
            add(kick(), tt, gain=0.55)
        if b % 4 == 2:
            add(snare(), tt, gain=0.26, pan=0.08)
        if b % 4 == 3:
            add(tom(), tt, gain=0.26, pan=-0.1)
    for k in range(6):
        add(snare(seed=10 + k), 4.15 + k * 0.13, gain=0.09 + k * 0.022, pan=0.05 * (-1) ** k)

    # arpegio heroico
    arp = [220.0, 329.63, 440.0, 493.88, 587.33, 659.25]
    step = 1 / 6.0
    for i in range(int(DURACION / step)):
        tt = i * step
        if tt > 4.5:
            break
        f = arp[(i * 2) % len(arp)]
        add(note(f, dur=step * 1.8, wave_type="tri", decay=0.16), tt, gain=0.09, pan=0.35 * math.sin(i))

    # campanada al aparecer el título
    add(note(880.0, dur=1.2, wave_type="sin", decay=0.5), 1.55, gain=0.065, pan=0.0)

    ramp = int(0.25 * sr)
    buf[:ramp] *= np.linspace(0, 1, ramp)[:, None]
    end = int(0.55 * sr)
    buf[-end:] *= np.linspace(1, 0, end)[:, None]
    peak = float(np.max(np.abs(buf))) or 1.0
    buf = np.tanh(buf / peak * 1.3) * 0.85
    sf.write(path, buf, sr, format="OGG", subtype="VORBIS")
    return True


# --------------------------------------------------------------------------
# Salida
# --------------------------------------------------------------------------
def _jpeg_bytes(im, quality=86):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality, optimize=True, subsampling=1)
    return b.getvalue()


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else "zip"

    if modo == "muestra":
        os.makedirs("muestra", exist_ok=True)
        for idx in (0, 40, 90, 140):
            render_frame(idx).save(os.path.join("muestra", f"fotograma_{idx + 1:04}.png"))
        print("Muestras en ./muestra")
        return

    tmp_audio = "/tmp/audio_intro.ogg"
    ok_audio = _synth_audio(tmp_audio)
    print("audio:", "sintetizado (audio.ogg)" if ok_audio else "omitido (falta soundfile)")

    frames = []
    for i in range(N_FRAMES):
        if i % 10 == 0:
            print(f"  fotograma {i + 1}/{N_FRAMES}", end="\r", flush=True)
        frames.append(_jpeg_bytes(render_frame(i)))
    print()

    thumb = render_frame(int(N_FRAMES * 0.60))
    tb = io.BytesIO()
    thumb.save(tb, "PNG", optimize=True)
    thumb_bytes = tb.getvalue()

    if modo == "carpeta":
        import shutil
        out = os.path.join(".", METADATA["id"])
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(os.path.join(out, "intro"), exist_ok=True)
        with open(os.path.join(out, "intro_pack.json"), "w", encoding="utf-8") as f:
            json.dump(METADATA, f, ensure_ascii=False, indent=2)
        for i, b in enumerate(frames):
            with open(os.path.join(out, "intro", f"frame_{i + 1:04}.jpg"), "wb") as f:
                f.write(b)
        with open(os.path.join(out, "thumbnail.png"), "wb") as f:
            f.write(thumb_bytes)
        if ok_audio:
            shutil.copyfile(tmp_audio, os.path.join(out, "audio.ogg"))
        print("Pack escrito en la carpeta", out)
        return

    with zipfile.ZipFile(OUTNAME, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("intro_pack.json", json.dumps(METADATA, ensure_ascii=False, indent=2))
        z.writestr("thumbnail.png", thumb_bytes)
        for i, b in enumerate(frames):
            z.writestr(f"intro/frame_{i + 1:04}.jpg", b)
        if ok_audio:
            with open(tmp_audio, "rb") as f:
                z.writestr("audio.ogg", f.read())
    size = os.path.getsize(OUTNAME)
    print(f"Pack creado: {OUTNAME} ({size / 1024 / 1024:.2f} MB, {N_FRAMES} fotogramas)")


if __name__ == "__main__":
    main()
