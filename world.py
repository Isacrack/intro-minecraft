"""
Construcción del mundo voxel de "Aventura de bloques" y trayectoria de cámara.
Valle con río serpenteante, aldea amurallada con atalaya y puente, cascada,
colada luminosa, bosques, montañas nevadas y un logotipo monumental en el cielo
al atardecer, al estilo de los packs cinematográficos de intro.
"""
import math
import numpy as np

from voxel import (
    AIR, GRASS, DIRT, STONE, WOOD, LEAVES, WATER, SAND, SNOW, PLASTER, ROOF,
    WINDOW, GOLD, TORCH, LOGO, LOGO_TRIM, MOSS, FOAM, PINE, PATH, RED, WATERFALL,
    ihash, vnoise2, fbm2,
)

NX, NY, NZ = 256, 112, 256

# ---------------------------------------------------------------------------
# Fuente de píxeles 5x7 para el logotipo
# ---------------------------------------------------------------------------
FONT = {
    'A': ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    'B': ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    'C': ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    'D': ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    'E': ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    'F': ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    'G': ["01111", "10000", "10000", "10000", "10011", "10001", "01110"],
    'H': ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    'I': ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    'J': ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    'K': ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    'L': ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    'M': ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    'N': ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    'O': ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    'P': ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    'Q': ["01110", "10001", "10001", "10001", "10101", "10011", "01111"],
    'R': ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    'S': ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    'T': ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    'U': ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    'V': ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    'W': ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    'X': ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    'Y': ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    'Z': ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    ' ': ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def _h2(x, z, s=0):
    return float(ihash(int(x), int(z), 0, s + 1000))


def _fbm(x, z, octh=4, s=7):
    return float(fbm2(x, z, octh, s))


# ---------------------------------------------------------------------------
# Relieve y río
# ---------------------------------------------------------------------------
RIVER_END = 166.0               # el río nace en la cascada, en z = RIVER_END
CLIFF_Z0, CLIFF_Z1 = 166.0, 176.0
VILLAGE = (94, 21, 112)         # centro de la aldea (orilla oeste)
WATER_Y = 18.6
BRIDGE_Z = 112


def river_center(z):
    return 128.0 + 18.0 * math.sin((z - 40.0) * 0.028 + 0.2) + 6.0 * math.sin((z - 40.0) * 0.070 + 1.1)


def terrain_height_column(x, z):
    """Altura del terreno (en bloques) para una columna (x, z)."""
    xc = river_center(z)
    d = abs(x - xc)
    river_on = z < CLIFF_Z0
    # ladera del valle
    slope = max(0.0, d - 16.0)
    rise = 0.0040 * slope ** 2.0
    zf = max(0.0, (z - 70.0) / 186.0)
    edge = max(0.0, (d - 58.0) / 58.0)
    mount = rise * (0.25 + 1.25 * zf ** 1.3) + 26.0 * edge ** 1.5 * (0.35 + 0.9 * zf)
    rough = _fbm(x * 0.026, z * 0.026, 4, 7) * 8.0 + _fbm(x * 0.085, z * 0.085, 3, 19) * 2.2
    h = 20.2 + mount + rough * (0.15 + 0.75 * min(1.0, slope / 40.0))

    # meseta de la aldea (orilla oeste, sin tocar el cauce)
    vx, vy, vz = VILLAGE
    vd = math.hypot((x - vx) * 0.82, (z - vz) * 0.95)
    if vd < 40.0:
        t = 1.0 - vd / 40.0
        t = t * t * (3.0 - 2.0 * t)
        h = h * (1.0 - t * 0.94) + float(vy) * (t * 0.94)

    # cauce del río
    if river_on and d < 11.0:
        t = 1.0 - d / 11.0
        t = t * t * (3.0 - 2.0 * t)
        h = h * (1.0 - t) + 15.2 * t
    elif river_on and d < 16.0:
        t = 1.0 - (d - 11.0) / 5.0
        h = h * (1.0 - t * 0.55) + 17.6 * (t * 0.55)

    # acantilado en la cabecera del río, con un aliviadero por donde cae la cascada
    cliff_front = CLIFF_Z0 + 3.0 * _fbm(x * 0.045, 3.0, 2, 79) - 1.5
    if z >= cliff_front and z <= CLIFF_Z1:
        lip = 8.0 * _fbm(x * 0.05, 1.0, 3, 77) - 2.0
        if d < 6.5:
            h = min(h, 15.0)
        else:
            h = max(h, 38.0 + lip)
    # cordillera del fondo (detrás de la cascada) para cerrar el horizonte
    if z > CLIFF_Z1:
        tz = (z - CLIFF_Z1) / 78.0
        ridge = 46.0 + 34.0 * _fbm(x * 0.020, 0.0, 3, 71) + 16.0 * _fbm(x * 0.060, 1.0, 2, 73)
        h = max(h, 46.0 + tz ** 0.9 * ridge * 0.85)
    return max(1.0, h)


def build_world():
    """Devuelve (mat, info) con el mundo completo."""
    mat = np.zeros((NY, NX, NZ), dtype=np.uint8)
    rng = np.random.default_rng(26)

    hmap = np.zeros((NX, NZ), dtype=np.float32)
    for z in range(NZ):
        for x in range(NX):
            hmap[x, z] = terrain_height_column(x, z)

    for z in range(NZ):
        xc = river_center(z)
        river_on = z < CLIFF_Z0
        for x in range(NX):
            h = hmap[x, z]
            hb = int(round(h))
            d = abs(x - xc)
            hn = float(_fbm(x * 0.05 + 11.0, z * 0.05, 3, 23))
            cliff = (CLIFF_Z0 - 2.0 <= z <= CLIFF_Z1 + 2.0) and hb >= 34
            if hb > 58 + hn * 10.0:
                top, sub, sub2 = SNOW, STONE, STONE
            elif hb > 52:
                top, sub, sub2 = STONE, STONE, STONE
            elif cliff:
                top = MOSS if hn > 0.52 else GRASS
                sub, sub2 = STONE, STONE
            elif river_on and d < 16.5 and hb < 21:
                top, sub, sub2 = SAND, SAND, DIRT
            else:
                top = MOSS if hn > 0.56 else GRASS
                sub, sub2 = DIRT, STONE
            ytop = max(0, min(NY - 1, hb))
            mat[0:ytop + 1, x, z] = STONE
            mat[max(0, ytop - 3):ytop, x, z] = sub2
            mat[max(0, ytop - 2):ytop, x, z] = sub
            mat[ytop, x, z] = top
            if river_on and h < WATER_Y:
                wy = hb + 1
                limit = int(math.floor(WATER_Y))
                while wy <= limit:
                    if wy < NY and mat[wy, x, z] == AIR:
                        mat[wy, x, z] = WATER
                    wy += 1

    # lámina continua de agua en el cauce
    for z in range(min(NZ, int(CLIFF_Z0))):
        xc = river_center(z)
        for x in range(max(0, int(xc - 10)), min(NX, int(xc + 11))):
            col_top = int(round(hmap[x, z]))
            for y in range(col_top + 1, int(WATER_Y) + 1):
                if 0 <= y < NY and mat[y, x, z] == AIR:
                    mat[y, x, z] = WATER

    info = {"water_y": WATER_Y, "hmap": hmap, "village": VILLAGE}

    # cascada en el nacimiento del río + colada luminosa en la ladera oeste
    wf_x = int(round(river_center(171.0) - 0.5))
    _waterfall(mat, wf_x, 168, 45)
    _lava_run(mat, 34, 158, 50)

    # vegetación
    _build_vegetation(mat, hmap, rng)

    # aldea
    vx, vy, vz = VILLAGE
    _build_village(mat, rng, vx, vy, vz, hmap)

    return mat, info


def _waterfall(mat, x, z, top):
    """Cascada en el aliviadero del acantilado: lámina de agua y poza con espuma."""
    for y in range(19, top):
        for dx in range(-6, 7):
            for dz in range(0, 5):
                xx, zz = x + dx, z + dz
                if 0 <= xx < NX and 0 <= zz < NZ and mat[y, xx, zz] == AIR:
                    mat[y, xx, zz] = WATERFALL
    # labio del aliviadero: agua en la coronación del salto
    for dz in range(0, 7):
        for dx in range(-6, 7):
            xx, zz = x + dx, z + dz
            if 0 <= xx < NX and 0 <= zz < NZ:
                # rellenar el hueco del aliviadero con agua hasta el borde
                for y in range(15, top + 1):
                    if mat[y, xx, zz] == AIR:
                        mat[y, xx, zz] = WATER
                if mat[top, xx, zz] == AIR:
                    mat[top, xx, zz] = WATER
    # poza al pie con espuma en el borde de impacto
    for dx in range(-9, 10):
        for dz in range(-12, 4):
            xx, zz = x + dx, z - 2 + dz
            if not (0 <= xx < NX and 0 <= zz < NZ):
                continue
            dd = math.hypot(dx * 0.8, dz)
            if dd < 8.0 and zz < CLIFF_Z0:
                for y in range(0, 20):
                    if mat[y, xx, zz] != AIR:
                        break
                    mat[y, xx, zz] = WATER
                if abs(dx) <= 6 and abs(dz + 3) <= 2 and mat[19, xx, zz] == AIR:
                    mat[19, xx, zz] = FOAM
                if abs(dx) <= 4 and abs(dz + 4) <= 1 and mat[20, xx, zz] == AIR:
                    mat[20, xx, zz] = FOAM


def _lava_run(mat, x, z, top):
    """Colada luminosa (bloques dorados) que baja por la ladera hasta una charca."""
    for y in range(22, top):
        for dx in range(4):
            for dz in range(4):
                xx, zz = x + dx, z + dz
                if 0 <= xx < NX and 0 <= zz < NZ and mat[y, xx, zz] == AIR:
                    mat[y, xx, zz] = TORCH
    for dx in range(-5, 10):
        for dz in range(-5, 10):
            xx, zz = x + 1 + dx, z + 1 + dz
            if not (0 <= xx < NX and 0 <= zz < NZ):
                continue
            dd = math.hypot(dx, dz)
            if dd < 6.5:
                for y in range(20, 24):
                    if mat[y, xx, zz] == AIR and dd < 4.2:
                        mat[y, xx, zz] = TORCH
                    elif mat[y, xx, zz] == AIR and y == 20:
                        mat[y, xx, zz] = STONE


def _tree_small(mat, x, y, z, rng, pine=False):
    if not (3 <= x < NX - 3 and 3 <= z < NZ - 3 and y < NY - 14):
        return
    h = 4 + int(rng.integers(0, 3))
    for i in range(h):
        if y + i < NY:
            mat[y + i, x, z] = WOOD
    leaf = PINE if pine else LEAVES
    for dy in range(-1, 3):
        r = 2 if dy < 2 else 1
        for dx in range(-r, r + 1):
            for dz in range(-r, r + 1):
                if abs(dx) == r and abs(dz) == r:
                    continue
                xx, yy, zz = x + dx, y + h + dy, z + dz
                if 0 <= xx < NX and 0 <= yy < NY and 0 <= zz < NZ and mat[yy, xx, zz] == AIR:
                    mat[yy, xx, zz] = leaf


def _tree_big(mat, x, y, z, rng, pine=False):
    if not (6 <= x < NX - 6 and 6 <= z < NZ - 6 and y < NY - 22):
        return
    h = 5 + int(rng.integers(0, 4))
    for i in range(h + 2):
        if y + i < NY:
            mat[y + i, x, z] = WOOD
    for (dx, dz) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if mat[y, x + dx, z + dz] == AIR:
            mat[y, x + dx, z + dz] = WOOD
    leaf = PINE if pine else LEAVES
    if pine:
        n = 7
        for i in range(n):
            t = i / (n - 1)
            r = int(round(3.0 * (1.0 - 0.76 * t)))
            yy = y + h - 1 + i
            for dx in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    if abs(dx) == r and abs(dz) == r and r > 1:
                        continue
                    xx, zz = x + dx, z + dz
                    if 0 <= xx < NX and 0 <= yy < NY and 0 <= zz < NZ and mat[yy, xx, zz] == AIR:
                        mat[yy, xx, zz] = leaf
    else:
        cy = y + h + 2
        for dy in range(-2, 4):
            r = 3 if 0 <= dy <= 1 else 2
            for dx in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    dist = math.sqrt(dx * dx + dz * dz + (dy * 0.85) ** 2)
                    if dist > r + 0.45:
                        continue
                    if float(rng.random()) < 0.14 and dist > r - 0.9:
                        continue
                    xx, yy, zz = x + dx, cy + dy, z + dz
                    if 0 <= xx < NX and 0 <= yy < NY and 0 <= zz < NZ and mat[yy, xx, zz] == AIR:
                        mat[yy, xx, zz] = leaf


def _in_vista_corridor(x, z, h):
    """Zonas despejadas de árboles para la cámara y la vista del río."""
    # corredor del río (para ver el agua y la cascada)
    if abs(x - river_center(z)) < 26 and z < RIVER_END + 14:
        return True
    # corredor de la cámara al entrar desde el sur
    if abs(x - river_center(z)) < 36 and z < 100:
        return True
    # franja de vista entre el río y la aldea
    if 100 <= x <= 140 and 60 <= z <= 160 and h < 34:
        return True
    return False


def _build_vegetation(mat, hmap, rng):
    vx, vy, vz = VILLAGE
    for z in range(3, NZ - 3, 2):
        for x in range(3, NX - 3, 2):
            h = int(round(hmap[x, z]))
            if h < 20 or h > 64:
                continue
            xc = river_center(z)
            if abs(x - xc) < 16.0:
                continue
            if math.hypot((x - vx) * 0.82, (z - vz) * 0.95) < 40.0:
                continue
            if _in_vista_corridor(x, z, h):
                continue
            forest = _fbm(x * 0.033 + 3.0, z * 0.033 - 2.0, 3, 41)
            dens = 0.0
            if forest > 0.47:
                dens = (forest - 0.47) * 4.4
            if h > 46:
                dens *= 0.35
            if rng.random() < dens * 0.9:
                xx = x + int(rng.integers(-1, 2))
                zz = z + int(rng.integers(-1, 2))
                if not (4 <= xx < NX - 4 and 4 <= zz < NZ - 4):
                    continue
                hh = int(round(hmap[xx, zz]))
                if mat[hh - 1, xx, zz] not in (GRASS, DIRT, STONE, MOSS, SNOW):
                    continue
                h_a = float(hmap[max(0, xx - 3), zz])
                h_b = float(hmap[min(NX - 1, xx + 3), zz])
                h_c = float(hmap[xx, max(0, zz - 3)])
                h_d = float(hmap[xx, min(NZ - 1, zz + 3)])
                if max(abs(hh - h_a), abs(hh - h_b), abs(hh - h_c), abs(hh - h_d)) > 3.5:
                    continue
                pine = (h > 42) or (_fbm(xx * 0.05, zz * 0.05, 2, 55) > 0.5)
                if rng.random() < 0.42:
                    _tree_big(mat, xx, hh, zz, rng, pine=pine)
                else:
                    _tree_small(mat, xx, hh, zz, rng, pine=pine)


def _fill_box(mat, x0, y0, z0, x1, y1, z1, m):
    x0, x1 = max(0, min(int(x0), int(x1))), min(NX - 1, max(int(x0), int(x1)))
    y0, y1 = max(0, min(int(y0), int(y1))), min(NY - 1, max(int(y0), int(y1)))
    z0, z1 = max(0, min(int(z0), int(z1))), min(NZ - 1, max(int(z0), int(z1)))
    mat[y0:y1 + 1, x0:x1 + 1, z0:z1 + 1] = m


def _house(mat, x, y, z, w, d, h, rng):
    """Casa encalada con esquinas de piedra, tejado a dos aguas y ventanas."""
    _fill_box(mat, x - 2, y - 5, z - 2, x + w + 2, y, z + d + 2, STONE)
    _fill_box(mat, x, y + 1, z, x + w, y + h, z + d, PLASTER)
    for (cx, cz) in ((x, z), (x + w, z), (x, z + d), (x + w, z + d)):
        for yy in range(y + 1, y + h + 1):
            mat[yy, cx, cz] = STONE
    for xx in range(x, x + w + 1):
        mat[y + 1, xx, z] = WOOD
        mat[y + 1, xx, z + d] = WOOD
    for zz in range(z, z + d + 1):
        mat[y + 1, x, zz] = WOOD
        mat[y + 1, x + w, zz] = WOOD
    dx0 = x + w // 2 - (1 if w >= 8 else 0)
    for yy in range(y + 1, y + 3):
        mat[yy, dx0, z] = WOOD
        if w >= 8:
            mat[yy, dx0 + 1, z] = WOOD
    _fill_box(mat, dx0 - 1, y + 3, z, dx0 + (2 if w >= 8 else 1), y + 3, z, WOOD)
    for xx in range(x + 2, x + w - 1, 3):
        if abs(xx - dx0) < 2:
            continue
        for zz in (z, z + d):
            for yy in (y + 2, y + 3):
                mat[yy, xx, zz] = WINDOW
    for zz in range(z + 2, z + d - 1, 3):
        for xx in (x, x + w):
            for yy in (y + 2, y + 3):
                mat[yy, xx, zz] = WINDOW
    steps = (w + 3) // 2 + 1
    for i in range(steps):
        yy = y + h + 1 + i
        x0 = x - 2 + i
        x1 = x + w + 2 - i
        if x0 > x1:
            break
        _fill_box(mat, x0, yy, z - 1, x1, yy, z + d + 1, ROOF)
    chx = x + w - 2
    chz = z + d - 2
    for yy in range(y + h, y + h + steps + 3):
        mat[yy, chx, chz] = STONE
        mat[yy, chx + 1, chz] = STONE


def _tower(mat, x, y, z, r=5, h=28):
    """Atalaya de piedra con almenas, ventanas encendidas y banderín."""
    _fill_box(mat, x - r - 2, y - 6, z - r - 2, x + r + 2, y + 1, z + r + 2, STONE)
    for yy in range(y + 1, y + h + 1):
        for dx in range(-r, r + 1):
            for dz in range(-r, r + 1):
                if abs(dx) != r and abs(dz) != r:
                    continue
                corner = (abs(dx) == r and abs(dz) == r)
                if corner or (yy % 6 == 0) or (yy % 6 == 1 and (dx + dz) % 2 == 0):
                    mat[yy, x + dx, z + dz] = STONE
                else:
                    mat[yy, x + dx, z + dz] = PLASTER
    _fill_box(mat, x - r, y + h, z - r, x + r, y + h, z + r, WOOD)
    _fill_box(mat, x - r - 1, y + h - 1, z - r - 1, x + r + 1, y + h - 1, z + r + 1, STONE)
    for dx in range(-r - 1, r + 2):
        for dz in (-r - 1, r + 1):
            if abs(dx) == r + 1 and abs(dz) == r + 1:
                continue
            mat[y + h, x + dx, z + dz] = STONE
    for dz in range(-r - 1, r + 2):
        for dx in (-r - 1, r + 1):
            if abs(dx) == r + 1 and abs(dz) == r + 1:
                continue
            mat[y + h, x + dx, z + dz] = STONE
    for dx in range(-r, r + 1, 2):
        for dz in (-r, r):
            for yy in (y + h + 1, y + h + 2):
                mat[yy, x + dx, z + dz] = STONE
    for dz in range(-r, r + 1, 2):
        for dx in (-r, r):
            for yy in (y + h + 1, y + h + 2):
                mat[yy, x + dx, z + dz] = STONE
    for yy in range(y + 5, y + h - 2, 5):
        for (wx, wz) in ((x, z - r), (x, z + r), (x - r, z), (x + r, z)):
            mat[yy, wx, wz] = WINDOW
            if yy + 1 < NY:
                mat[yy + 1, wx, wz] = WINDOW
    _fill_box(mat, x - 1, y + 1, z - r, x + 1, y + 3, z - r, WOOD)
    for yy in range(y + h + 1, y + h + 8):
        mat[yy, x, z] = WOOD
    for k in range(4):
        mat[y + h + 6 - k // 2, x + 1 + k, z] = RED
        mat[y + h + 5 - k // 2, x + 1 + k, z] = RED


def _lamp_post(mat, x, y, z):
    for yy in range(y, y + 3):
        if 0 <= yy < NY:
            mat[yy, x, z] = WOOD
    if y + 3 < NY:
        mat[y + 3, x, z] = TORCH


def _build_village(mat, rng, vx, vy, vz, hmap):
    cx, cz = int(vx), int(vz)
    x0, x1 = cx - 32, cx + 32
    z0, z1 = cz - 34, cz + 34
    # nivelar plaza
    _fill_box(mat, x0, vy - 8, z0, x1, vy, z1, DIRT)
    _fill_box(mat, x0, vy, z0, x1, vy, z1, GRASS)
    # caminos
    for zz in range(z0 - 4, z1 + 6):
        for xx in range(cx - 3, cx + 4):
            mat[vy, xx, zz] = PATH
    for xx in range(x0, x1 + 1):
        mat[vy, xx, cz] = PATH
        mat[vy, xx, cz + 1] = PATH

    # casas
    casas = [
        (cx - 28, cz - 26, 10, 9, 5),
        (cx - 28, cz + 8, 9, 10, 5),
        (cx - 12, cz - 30, 11, 8, 6),
        (cx + 4, cz - 29, 9, 8, 5),
        (cx + 18, cz - 27, 9, 9, 5),
        (cx + 14, cz + 9, 10, 10, 6),
        (cx - 10, cz + 14, 9, 9, 5),
        (cx + 24, cz + 13, 8, 9, 5),
    ]
    for (hx, hz, w, d, h) in casas:
        _house(mat, hx, vy, hz, w, d, h, rng)

    # atalaya
    _tower(mat, cx + 2, vy, cz - 4, r=5, h=30)

    # muralla perimetral con portones
    for xx in range(x0, x1 + 1):
        for yy in range(vy, vy + 5):
            m = STONE if (yy == vy + 4 or xx % 8 == 0) else PLASTER
            mat[yy, xx, z0] = m
            mat[yy, xx, z1] = m
        if xx % 2 == 0:
            mat[vy + 5, xx, z0] = STONE
            mat[vy + 5, xx, z1] = STONE
    for zz in range(z0, z1 + 1):
        for yy in range(vy, vy + 5):
            m = STONE if (yy == vy + 4 or zz % 8 == 0) else PLASTER
            mat[yy, x0, zz] = m
            mat[yy, x1, zz] = m
        if zz % 2 == 0:
            mat[vy + 5, x0, zz] = STONE
            mat[vy + 5, x1, zz] = STONE
    # portones: norte/sur en el camino, este hacia el puente
    for xx in range(cx - 3, cx + 4):
        for yy in range(vy, vy + 6):
            mat[yy, xx, z0] = AIR
            mat[yy, xx, z1] = AIR
    for zz in range(cz - 3, cz + 4):
        for yy in range(vy, vy + 6):
            mat[yy, x1, zz] = AIR
    # torreones en las esquinas
    for (tx, tz) in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
        _fill_box(mat, tx - 2, vy - 4, tz - 2, tx + 2, vy + 9, tz + 2, STONE)
        _fill_box(mat, tx - 1, vy + 9, tz - 1, tx + 1, vy + 10, tz + 1, STONE)
        mat[vy + 7, tx, tz] = WINDOW

    # puente de madera sobre el río, desde el portón este
    xc = int(river_center(BRIDGE_Z))
    b0 = x1
    b1 = xc + 15
    for xx in range(b0, b1 + 1):
        for zz in range(cz - 3, cz + 4):
            mat[vy + 1, xx, zz] = WOOD if (xx % 2 == 0 or zz % 2 == 0) else PATH
            if zz == cz - 3 or zz == cz + 3:
                mat[vy + 2, xx, zz] = WOOD
                if xx % 4 == 0:
                    mat[vy + 3, xx, zz] = WOOD
        if xx in (b0 + 2, xc - 2, xc + 2, b1 - 2):
            for yy in range(11, vy + 1):
                for zz in (cz - 3, cz + 3):
                    if mat[yy, xx, zz] in (AIR, WATER):
                        mat[yy, xx, zz] = WOOD

    # farolas
    for (lx, lz) in [(cx - 30, cz - 2), (cx + 29, cz - 2), (cx, cz - 32), (cx, cz + 32),
                     (cx - 16, cz - 14), (cx + 16, cz - 14), (cx - 16, cz + 16),
                     (cx + 16, cz + 16)]:
        _lamp_post(mat, lx, vy + 1, lz)
    # hoguera en la plaza
    fx, fz = cx + 8, cz + 20
    for dx in range(-2, 3):
        for dz in range(-2, 3):
            if abs(dx) == 2 and abs(dz) == 2:
                continue
            mat[vy + 1, fx + dx, fz + dz] = STONE if abs(dx) == 2 or abs(dz) == 2 else WOOD
    mat[vy + 2, fx, fz] = TORCH
    mat[vy + 3, fx, fz] = TORCH
    for _ in range(50):
        fx2 = cx + int(rng.integers(-30, 31))
        fz2 = cz + int(rng.integers(-32, 33))
        if abs(fx2 - cx) > 6 and abs(fz2 - cz) > 6 and mat[vy, fx2, fz2] == GRASS and mat[vy + 1, fx2, fz2] == AIR:
            mat[vy + 1, fx2, fz2] = GOLD if rng.random() < 0.45 else RED


# ---------------------------------------------------------------------------
# Volumen voxel del logotipo (se renderiza por separado y se compone)
# ---------------------------------------------------------------------------
def build_logo_volume(scale=2, depth=5):
    """Devuelve (mat_logo, info) con el texto en relieve listo para renderizar."""
    main_text = "AVENTURA DE BLOQUES"
    sub_text = "UN MUNDO POR DESCUBRIR"
    w_main = (len(main_text) * 6 - 1) * scale
    w_sub = (len(sub_text) * 6 - 1)
    width = max(w_main, w_sub) + 20
    h_main = 7 * scale
    height = h_main + 6 + 8 + 7 + 8
    depth_total = depth + 5
    NXl, NYl, NZl = width, height, depth_total
    m = np.zeros((NYl, NXl, NZl), dtype=np.uint8)

    def put_text(text, sc, y0, z_front, front_mat, side_mat, extrude):
        w = (len(text) * 6 - 1) * sc
        x0 = (NXl - w) // 2
        for ci, ch in enumerate(text):
            rows = FONT.get(ch, FONT[' '])
            for r in range(7):
                line = rows[r]
                for c in range(5):
                    if line[c] != '1':
                        continue
                    for sx in range(sc):
                        for sy in range(sc):
                            xx = x0 + (ci * 6 + c) * sc + sx
                            yy = y0 + (6 - r) * sc + sy
                            if not (0 <= xx < NXl and 0 <= yy < NYl):
                                continue
                            # cara frontal (mirando a -z, hacia la cámara)
                            if 0 <= z_front < NZl:
                                m[yy, xx, z_front] = front_mat
                            # relieve hacia atrás
                            for dz in range(1, extrude + 1):
                                zz = z_front + dz
                                if zz < NZl:
                                    m[yy, xx, zz] = side_mat

    # la cámara mira hacia +z: la cara visible es la de z menor
    main_y0 = 8 + 7 + 8
    put_text(main_text, scale, main_y0, 2, LOGO, LOGO_TRIM, depth)
    put_text(sub_text, 1, 6, 3, LOGO_TRIM, LOGO_TRIM, 2)

    info = {
        "size": (NXl, NYl, NZl),
        "span_x": NXl * 0.5 * 1.14,
        "span_y": NYl * 0.5 * 1.14,
        "aspect": NXl / float(NYl),
    }
    return m, info


# ---------------------------------------------------------------------------
# Cámara
# ---------------------------------------------------------------------------
def _smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _catmull(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                  (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


class CameraPath:
    def __init__(self, keys):
        self.keys = keys

    def sample(self, t):
        keys = self.keys
        if t <= keys[0][0]:
            return keys[0][1], keys[0][2], keys[0][3]
        if t >= keys[-1][0]:
            return keys[-1][1], keys[-1][2], keys[-1][3]
        i = 0
        for k in range(len(keys) - 1):
            if keys[k][0] <= t <= keys[k + 1][0]:
                i = k
                break
        k0 = keys[max(0, i - 1)]
        k1 = keys[i]
        k2 = keys[i + 1]
        k3 = keys[min(len(keys) - 1, i + 2)]
        span = max(1e-6, k2[0] - k1[0])
        u = (t - k1[0]) / span
        pos = tuple(_catmull(k0[1][c], k1[1][c], k2[1][c], k3[1][c], u) for c in range(3))
        tgt = tuple(_catmull(k0[2][c], k1[2][c], k2[2][c], k3[2][c], u) for c in range(3))
        fov = k1[3] + (k2[3] - k1[3]) * _smooth(u)
        return pos, tgt, fov

    def basis(self, t):
        pos, tgt, fov = self.sample(t)
        sway_x = math.sin(t * 0.9) * 0.40 + math.sin(t * 2.1 + 1.0) * 0.14
        sway_y = math.sin(t * 1.1 + 0.7) * 0.30
        sway_z = math.cos(t * 0.8) * 0.25
        pos = (pos[0] + sway_x, pos[1] + sway_y, pos[2] + sway_z)
        fx, fy, fz = tgt[0] - pos[0], tgt[1] - pos[1], tgt[2] - pos[2]
        fl = math.sqrt(fx * fx + fy * fy + fz * fz)
        fx, fy, fz = fx / fl, fy / fl, fz / fl
        rx = -fz
        ry = 0.0
        rz = fx
        rl = math.sqrt(rx * rx + rz * rz)
        if rl < 1e-5:
            rx, ry, rz = 1.0, 0.0, 0.0
        else:
            rx, rz = rx / rl, rz / rl
        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx
        ul = math.sqrt(ux * ux + uy * uy + uz * uz)
        ux, uy, uz = ux / ul, uy / ul, uz / ul
        roll = math.sin(t * 1.3 + 0.4) * 0.012
        cr = math.cos(roll)
        sr = math.sin(roll)
        rx2 = rx * cr + ux * sr
        ry2 = ry * cr + uy * sr
        rz2 = rz * cr + uz * sr
        ux2 = ux * cr - rx * sr
        uy2 = uy * cr - ry * sr
        uz2 = uz * cr - rz * sr
        fov_tan = math.tan(math.radians(fov) * 0.5)
        return pos, (fx, fy, fz), (rx2, ry2, rz2), (ux2, uy2, uz2), fov_tan


def make_camera():
    """Plano único: descenso y avance sobre el río hacia la aldea y el atardecer."""
    xc = river_center
    bz = BRIDGE_Z
    keys = [
        (0.0, (xc(16) + 4.0, 48.0, 14.0), (xc(84), 30.0, 86.0), 62.0),
        (1.5, (xc(32) + 2.0, 39.0, 32.0), (xc(90), 30.0, 98.0), 60.0),
        (3.0, (xc(46) - 2.0, 32.0, 48.0), (112.0, 31.0, bz + 4), 58.0),
        (4.1, (xc(58) + 2.0, 29.5, 60.0), (112.0, 34.0, bz + 16), 60.0),
        (5.0, (xc(68) + 6.0, 31.0, 70.0), (120.0, 44.0, 150.0), 66.0),
    ]
    return CameraPath(keys)


def sun_direction():
    """Dirección hacia el sol (normalizada): bajo, al frente y a la derecha."""
    x, y, z = 0.10, 0.115, 0.985
    l = math.sqrt(x * x + y * y + z * z)
    return x / l, y / l, z / l
