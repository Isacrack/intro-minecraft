"""
Motor de render voxel por trazado de rayos (DDA) acelerado con Numba.
Genera escenas cinematográficas de bloques con luz solar, sombras, oclusión
ambiental, agua reflectante, niebla, nubes y un logotipo tridimensional.

Uso desde generar.py. No depende de recursos externos.
"""
import math
import numpy as np
from numba import njit, prange

# ---------------------------------------------------------------------------
# Materiales
# ---------------------------------------------------------------------------
AIR = 0
GRASS = 1
DIRT = 2
STONE = 3
WOOD = 4
LEAVES = 5
WATER = 6
SAND = 7
SNOW = 8
PLASTER = 9
ROOF = 10
WINDOW = 11
GOLD = 12
TORCH = 13
LOGO = 14
LOGO_TRIM = 15
MOSS = 16
FOAM = 17
PINE = 18
PATH = 19
RED = 20
WATERFALL = 21

# paleta base por material (r, g, b) en 0..255
# se define dentro de numba como función para evitar arrays globales
@njit(inline='always')
def mat_color(m):
    if m == GRASS:
        return 104.0, 168.0, 72.0
    elif m == DIRT:
        return 116.0, 82.0, 52.0
    elif m == STONE:
        return 148.0, 148.0, 154.0
    elif m == WOOD:
        return 106.0, 74.0, 46.0
    elif m == LEAVES:
        return 62.0, 130.0, 58.0
    elif m == WATER:
        return 42.0, 104.0, 150.0
    elif m == SAND:
        return 222.0, 200.0, 142.0
    elif m == SNOW:
        return 236.0, 242.0, 250.0
    elif m == PLASTER:
        return 216.0, 206.0, 184.0
    elif m == ROOF:
        return 182.0, 64.0, 52.0
    elif m == WINDOW:
        return 255.0, 208.0, 108.0
    elif m == GOLD:
        return 246.0, 196.0, 84.0
    elif m == TORCH:
        return 255.0, 186.0, 92.0
    elif m == LOGO:
        return 244.0, 242.0, 236.0
    elif m == LOGO_TRIM:
        return 214.0, 146.0, 58.0
    elif m == MOSS:
        return 88.0, 122.0, 70.0
    elif m == FOAM:
        return 228.0, 240.0, 246.0
    elif m == PINE:
        return 44.0, 100.0, 68.0
    elif m == PATH:
        return 172.0, 150.0, 112.0
    elif m == RED:
        return 190.0, 52.0, 46.0
    elif m == WATERFALL:
        return 196.0, 228.0, 242.0
    return 0.0, 0.0, 0.0


@njit(inline='always')
def is_emissive(m):
    return m == WINDOW or m == TORCH or m == GOLD


@njit(inline='always')
def is_transparent(m):
    return m == WATER or m == WATERFALL


@njit(inline='always')
def is_waterish(m):
    return m == WATER or m == WATERFALL


@njit(inline='always')
def mat_solid(m):
    return m != AIR and m != WATER and m != WATERFALL


@njit(inline='always')
def ihash(x, y, z, s):
    h = (int(x) * 374761393 + int(y) * 668265263 + int(z) * 1274126177 + int(s) * 362437) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / 16777215.0


@njit(fastmath=True)
def vnoise2(x, y, s):
    xi = math.floor(x)
    yi = math.floor(y)
    xf = x - xi
    yf = y - yi
    xi = int(xi)
    yi = int(yi)
    u = xf * xf * (3.0 - 2.0 * xf)
    v = yf * yf * (3.0 - 2.0 * yf)
    a = ihash(xi, yi, 0, s)
    b = ihash(xi + 1, yi, 0, s)
    c = ihash(xi, yi + 1, 0, s)
    d = ihash(xi + 1, yi + 1, 0, s)
    return (a * (1.0 - u) + b * u) * (1.0 - v) + (c * (1.0 - u) + d * u) * v


@njit(fastmath=True)
def fbm2(x, y, octaves, s):
    total = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        total += amp * vnoise2(x * freq, y * freq, s + i * 17)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


@njit(fastmath=True)
def vnoise3(x, y, z, s):
    xi = int(math.floor(x))
    yi = int(math.floor(y))
    zi = int(math.floor(z))
    xf = x - xi
    yf = y - yi
    zf = z - zi
    u = xf * xf * (3.0 - 2.0 * xf)
    v = yf * yf * (3.0 - 2.0 * yf)
    w = zf * zf * (3.0 - 2.0 * zf)
    c000 = ihash(xi, yi, zi, s)
    c100 = ihash(xi + 1, yi, zi, s)
    c010 = ihash(xi, yi + 1, zi, s)
    c110 = ihash(xi + 1, yi + 1, zi, s)
    c001 = ihash(xi, yi, zi + 1, s)
    c101 = ihash(xi + 1, yi, zi + 1, s)
    c011 = ihash(xi, yi + 1, zi + 1, s)
    c111 = ihash(xi + 1, yi + 1, zi + 1, s)
    x00 = c000 * (1 - u) + c100 * u
    x10 = c010 * (1 - u) + c110 * u
    x01 = c001 * (1 - u) + c101 * u
    x11 = c011 * (1 - u) + c111 * u
    y0 = x00 * (1 - v) + x10 * v
    y1 = x01 * (1 - v) + x11 * v
    return y0 * (1 - w) + y1 * w


# ---------------------------------------------------------------------------
# Trazado DDA
# ---------------------------------------------------------------------------
@njit(fastmath=True)
def trace(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz, maxd):
    """Devuelve (hit, t, ix, iy, iz, nx, ny, nz)."""
    ix = int(math.floor(ox))
    iy = int(math.floor(oy))
    iz = int(math.floor(oz))
    if dx > 0:
        stepx = 1
        tmx = (ix + 1.0 - ox) / dx
        tdx = 1.0 / dx
    elif dx < 0:
        stepx = -1
        tmx = (ox - ix) / (-dx)
        tdx = -1.0 / dx
    else:
        stepx = 0
        tmx = 1e30
        tdx = 1e30
    if dy > 0:
        stepy = 1
        tmy = (iy + 1.0 - oy) / dy
        tdy = 1.0 / dy
    elif dy < 0:
        stepy = -1
        tmy = (oy - iy) / (-dy)
        tdy = -1.0 / dy
    else:
        stepy = 0
        tmy = 1e30
        tdy = 1e30
    if dz > 0:
        stepz = 1
        tmz = (iz + 1.0 - oz) / dz
        tdz = 1.0 / dz
    elif dz < 0:
        stepz = -1
        tmz = (oz - iz) / (-dz)
        tdz = -1.0 / dz
    else:
        stepz = 0
        tmz = 1e30
        tdz = 1e30

    t = 0.0
    nx = 0.0
    ny = 0.0
    nz = 0.0
    # si la cámara arranca dentro del mundo, avanzamos hasta salir
    for _ in range(600):
        if ix >= 0 and ix < NX and iy >= 0 and iy < NY and iz >= 0 and iz < NZ:
            m = mat[iy, ix, iz]
            if m != AIR:
                return True, t, ix, iy, iz, nx, ny, nz
        else:
            # fuera del mundo: si la cámara ya está fuera y se aleja, corte
            if t > maxd:
                return False, maxd, ix, iy, iz, nx, ny, nz
        if tmx < tmy and tmx < tmz:
            t = tmx
            ix += stepx
            tmx += tdx
            nx = -float(stepx)
            ny = 0.0
            nz = 0.0
        elif tmy < tmz:
            t = tmy
            iy += stepy
            tmy += tdy
            nx = 0.0
            ny = -float(stepy)
            nz = 0.0
        else:
            t = tmz
            iz += stepz
            tmz += tdz
            nx = 0.0
            ny = 0.0
            nz = -float(stepz)
        if t > maxd:
            return False, maxd, ix, iy, iz, nx, ny, nz
    return False, maxd, ix, iy, iz, nx, ny, nz


@njit(fastmath=True)
def sample_solid(mat, NX, NY, NZ, x, y, z):
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    iz = int(math.floor(z))
    if ix < 0 or ix >= NX or iy < 0 or iy >= NY or iz < 0 or iz >= NZ:
        return 0
    return mat[iy, ix, iz]


@njit(fastmath=True)
def shadow_blocked(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz, maxd):
    hit, t, ix, iy, iz, nx, ny, nz = trace(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz, maxd)
    if not hit:
        return 0.0
    m = mat[iy, ix, iz]
    if m == AIR:
        return 0.0
    if is_transparent(m):
        # el agua deja pasar parte de la luz
        return 0.35
    return 1.0


# ---------------------------------------------------------------------------
# Cielo
# ---------------------------------------------------------------------------
@njit(fastmath=True)
def sky_color(dx, dy, dz, sunx, suny, sunz, t):
    # degradado de atardecer
    h = dy if dy > 0.0 else 0.0
    # azul noche arriba -> malva -> naranja ardiente pegado al horizonte
    t1 = math.pow(1.0 - h, 7.0)
    t2 = math.pow(1.0 - h, 2.4)
    r = 16.0 + 240.0 * t1 * 0.92 + 60.0 * t2
    g = 22.0 + 132.0 * t1 * 0.92 + 26.0 * t2
    b = 64.0 + 30.0 * t1 + 44.0 * t2
    if dy < 0.0:
        # por debajo del horizonte: bruma cálida que se funde con el horizonte
        k = math.exp(dy * 14.0)
        r = 86.0 + 92.0 * k
        g = 62.0 + 44.0 * k
        b = 74.0 + 12.0 * k
    # halo solar: amplio y suave
    cosang = dx * sunx + dy * suny + dz * sunz
    if cosang < 0.0:
        cosang = 0.0
    glow = math.pow(cosang, 42.0)
    halo = math.pow(cosang, 5.0)
    r += 210.0 * glow * 0.95 + 170.0 * halo * 0.55
    g += 132.0 * glow * 0.85 + 86.0 * halo * 0.42
    b += 40.0 * glow * 0.60 + 18.0 * halo * 0.26
    # disco solar (radio angular ~2.6 grados) con bandas retro en la mitad inferior
    if cosang > 0.9986:
        t_d = (cosang - 0.9986) / 0.0009
        if t_d > 1.0:
            t_d = 1.0
        r = r * (1.0 - t_d) + 255.0 * t_d
        g = g * (1.0 - t_d) + 236.0 * t_d
        b = b * (1.0 - t_d) + 174.0 * t_d
        # bandas horizontales: oscurecen franjas alternas de la mitad inferior
        if dy < suny:
            band = math.floor((dy - suny) * 150.0)
            if int(band) % 2 == 0:
                r *= 0.82
                g *= 0.70
                b *= 0.55
    # nubes: plano a altura fija (se desvanecen cerca del sol y del horizonte)
    cloud_fade = 1.0
    if cosang > 0.90:
        cloud_fade = max(0.0, 1.0 - (cosang - 0.90) / 0.10)
    if dy < 0.10:
        cloud_fade *= max(0.0, (dy - 0.015) / 0.085)
    if dy > 0.015 and cloud_fade > 0.01:
        ph = 1.0 / dy
        px = dx * ph
        pz = dz * ph
        u = px * 0.55 + t * 0.02
        v = pz * 0.55
        n = fbm2(u, v, 4, 5)
        n2 = fbm2(u * 2.3 + 4.1, v * 2.3 - 1.7, 3, 19)
        cov = n * 0.72 + n2 * 0.28
        if cov > 0.44:
            ca = (cov - 0.44) / 0.40
            ca = ca * ca * (3.0 - 2.0 * ca) * cloud_fade
            # sombra interior de la nube
            lit = 0.55 + 0.45 * fbm2(u * 1.7 - 3.0, v * 1.7 + 2.0, 2, 31)
            # cerca del sol las nubes se encienden
            sunlit = 0.30 + 0.70 * math.pow(cosang, 2.6)
            edge = 1.0 - ca
            # interior oscuro, borde iluminado por el sol
            shade = 0.20 + 0.80 * lit
            cr = (58.0 + 168.0 * sunlit) * shade + 210.0 * edge * sunlit
            cg = (44.0 + 110.0 * sunlit) * shade + 120.0 * edge * sunlit
            cb = (78.0 + 60.0 * sunlit) * shade + 60.0 * edge * sunlit
            r = r * (1.0 - 0.86 * ca) + cr * 0.86 * ca
            g = g * (1.0 - 0.86 * ca) + cg * 0.86 * ca
            b = b * (1.0 - 0.86 * ca) + cb * 0.86 * ca
    return r, g, b


# ---------------------------------------------------------------------------
# Texturas de bloque
# ---------------------------------------------------------------------------
@njit(fastmath=True)
def tex_albedo(m, ix, iy, iz, nx, ny, nz, u, v, t):
    r, g, b = mat_color(m)
    # coordenadas de téxel 16x16
    tu = int(u * 16.0)
    tv = int(v * 16.0)
    if tu < 0:
        tu = 0
    elif tu > 15:
        tu = 15
    if tv < 0:
        tv = 0
    elif tv > 15:
        tv = 15
    # borde biselado
    edge = (tu == 0 or tu == 15 or tv == 0 or tv == 15)
    te = 0.88 if edge else 1.0

    if m == GRASS:
        if abs(ny) > 0.5:
            j = (ihash(tu, tv, ix * 7 + iz, 3) - 0.5) * 34.0
            r += j * 0.7
            g += j
            b += j * 0.4
        else:
            # lateral: tierra con franja de hierba arriba
            strip = (v > 0.68) if True else False
            if strip and ihash(tu, tv, ix + iz, 9) > 0.18:
                j = (ihash(tu, tv, ix * 3 + iz * 5, 4) - 0.5) * 30.0
                r = 100.0 + j * 0.6
                g = 164.0 + j
                b = 62.0 + j * 0.4
            else:
                j = (ihash(tu, tv, ix * 11 + iz, 5) - 0.5) * 30.0
                r += j
                g += j * 0.7
                b += j * 0.4
    elif m == DIRT:
        j = (ihash(tu, tv, ix * 5 + iz * 3, 6) - 0.5) * 36.0
        r += j
        g += j * 0.8
        b += j * 0.5
        if ihash(tu // 3, tv // 3, ix + iz, 7) > 0.82:
            r *= 0.8
            g *= 0.8
            b *= 0.8
    elif m == STONE:
        j = (ihash(tu, tv, ix * 13 + iz * 7 + iy * 3, 8) - 0.5) * 30.0
        r += j
        g += j
        b += j * 1.05
        if ihash(tu // 2, tv // 2, ix + iy * 3 + iz * 5, 11) > 0.86:
            r *= 0.82
            g *= 0.82
            b *= 0.85
    elif m == WOOD:
        # tablones verticales
        pl = tu // 4
        j = (ihash(pl, 0, ix * 3 + iz * 7, 12) - 0.5) * 26.0
        r += j
        g += j * 0.8
        b += j * 0.6
        if ihash(tu, tv * 2, ix * 5 + iz * 3, 13) > 0.78:
            r *= 0.88
            g *= 0.86
            b *= 0.84
        if tu % 4 == 0:
            r *= 0.82
            g *= 0.80
            b *= 0.78
    elif m == LEAVES:
        j = (ihash(tu, tv, ix * 7 + iz * 11 + iy, 14) - 0.5) * 54.0
        r += j * 0.7
        g += j
        b += j * 0.45
        if ihash(tu // 2, tv // 2, ix + iz * 3 + iy * 5, 15) > 0.78:
            r *= 0.78
            g *= 0.82
            b *= 0.78
    elif m == PINE:
        j = (ihash(tu, tv, ix * 3 + iz * 13 + iy, 16) - 0.5) * 44.0
        r += j * 0.6
        g += j
        b += j * 0.55
        if ihash(tu // 2, tv, ix + iz * 5 + iy * 3, 17) > 0.74:
            r *= 0.82
            g *= 0.86
            b *= 0.84
    elif m == SAND:
        j = (ihash(tu, tv, ix * 9 + iz * 5, 18) - 0.5) * 24.0
        r += j
        g += j * 0.95
        b += j * 0.75
    elif m == SNOW:
        j = (ihash(tu, tv, ix + iz * 3, 19) - 0.5) * 14.0
        r += j
        g += j
        b += j
    elif m == PLASTER:
        # piedra clara con juntas de sillar
        j = (ihash(tu, tv, ix * 3 + iz * 5 + iy, 20) - 0.5) * 18.0
        r += j
        g += j * 0.95
        b += j * 0.85
        row = (iy * 3 + iz) % 2
        if (tu == 0) or (tv == 0 and ((tu + row * 8) % 16) < 1):
            r *= 0.82
            g *= 0.82
            b *= 0.82
    elif m == ROOF:
        j = (ihash(tu, tv, ix * 5 + iz * 3 + iy * 7, 21) - 0.5) * 26.0
        r += j
        g += j * 0.6
        b += j * 0.5
        if tv % 4 == 0 or (tu + (tv // 4) * 4) % 8 == 0:
            r *= 0.8
            g *= 0.78
            b *= 0.78
    elif m == GOLD:
        j = (ihash(tu, tv, ix * 3 + iz * 5 + iy * 7, 22) - 0.5) * 20.0
        r += j
        g += j * 0.9
        b += j * 0.5
    elif m == WINDOW:
        # celosía de madera
        if tu == 0 or tu == 15 or tv == 0 or tv == 15 or tu == 7 or tu == 8 or tv == 7 or tv == 8:
            r = 88.0
            g = 58.0
            b = 36.0
        else:
            j = (ihash(tu, tv, 1, 23) - 0.5) * 30.0
            r = 255.0
            g = 198.0 + j
            b = 96.0 + j * 0.5
    elif m == TORCH:
        j = (ihash(tu, tv, 2, 24) - 0.5) * 26.0
        r = 255.0
        g = 196.0 + j
        b = 110.0 + j * 0.5
    elif m == LOGO:
        # letras de piedra clara con vetas
        j = (ihash(tu, tv, ix * 3 + iy * 7 + iz * 5, 25) - 0.5) * 16.0
        r += j
        g += j
        b += j
        if ihash(tu // 2, tv // 2, ix + iy * 3, 26) > 0.88:
            r *= 0.84
            g *= 0.84
            b *= 0.86
    elif m == LOGO_TRIM:
        j = (ihash(tu, tv, ix * 5 + iy * 3 + iz, 27) - 0.5) * 18.0
        r += j
        g += j * 0.9
        b += j * 0.6
    elif m == MOSS:
        j = (ihash(tu, tv, ix * 7 + iz * 3 + iy, 28) - 0.5) * 40.0
        r += j * 0.7
        g += j
        b += j * 0.5
    elif m == FOAM:
        j = (ihash(tu, tv, ix + iz + iy * 3, 29) - 0.5) * 16.0
        r += j
        g += j
        b += j
    elif m == PATH:
        j = (ihash(tu, tv, ix * 3 + iz * 7 + iy, 30) - 0.5) * 30.0
        r += j
        g += j * 0.9
        b += j * 0.7
        if ihash(tu // 2, tv // 2, ix + iz * 3, 31) > 0.8:
            r *= 0.85
            g *= 0.85
            b *= 0.85
    elif m == RED:
        j = (ihash(tu, tv, ix * 3 + iz * 5 + iy, 32) - 0.5) * 22.0
        r += j
        g += j * 0.5
        b += j * 0.5
    elif m == WATER:
        # ondas animadas
        ph = t * 1.6 + ix * 0.6 + iz * 0.4
        w = math.sin(ph + tu * 0.5) * 0.5 + math.sin(ph * 1.7 + tv * 0.6) * 0.5
        r += w * 14.0
        g += w * 18.0
        b += w * 22.0
    elif m == WATERFALL:
        # caída animada hacia abajo con vetas verticales
        ph = t * 7.0 + iy * 1.1
        w = math.sin(ph + tu * 0.9) * 0.5 + math.sin(ph * 2.3 + tv * 1.1) * 0.5
        veta = ihash(tu, 0, ix + iz * 3, 51) * 2.0 - 1.0
        k = 0.55 * w + 0.45 * veta
        r += k * 42.0
        g += k * 40.0
        b += k * 34.0
    return max(0.0, r * te), max(0.0, g * te), max(0.0, b * te)


@njit(fastmath=True)
def face_uv(px, py, pz, nx, ny, nz):
    fx = px - math.floor(px)
    fy = py - math.floor(py)
    fz = pz - math.floor(pz)
    if abs(nx) > 0.5:
        return fz, fy
    elif abs(ny) > 0.5:
        return fx, fz
    else:
        return fx, fy


# ---------------------------------------------------------------------------
# Sombreado de un impacto
# ---------------------------------------------------------------------------
@njit(fastmath=True)
def ambient_occlusion(mat, NX, NY, NZ, ix, iy, iz, nx, ny, nz):
    """AO discreta estilo Minecraft alrededor de la cara impactada."""
    occ_side = 0
    occ_corner = 0
    # ejes tangentes
    if abs(ny) > 0.5:
        ux, uy, uz = 1, 0, 0
        vx, vy, vz = 0, 0, 1
    elif abs(nx) > 0.5:
        ux, uy, uz = 0, 1, 0
        vx, vy, vz = 0, 0, 1
    else:
        ux, uy, uz = 1, 0, 0
        vx, vy, vz = 0, 1, 0
    cx = ix + int(nx)
    cy = iy + int(ny)
    cz = iz + int(nz)
    for su in range(-1, 2):
        for sv in range(-1, 2):
            if su == 0 and sv == 0:
                continue
            sx = cx + su * ux + sv * vx
            sy = cy + su * uy + sv * vy
            sz = cz + su * uz + sv * vz
            if sx < 0 or sx >= NX or sy < 0 or sy >= NY or sz < 0 or sz >= NZ:
                continue
            if mat[sy, sx, sz] != AIR and not is_transparent(mat[sy, sx, sz]):
                if su != 0 and sv != 0:
                    occ_corner += 1
                else:
                    occ_side += 1
    ao = 1.0 - 0.10 * occ_side - 0.06 * occ_corner
    if ao < 0.34:
        ao = 0.34
    return ao


@njit(fastmath=True)
def shade_hit(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz, t, ix, iy, iz, nx, ny, nz,
              sunx, suny, sunz, time_sec, bounce):
    px = ox + dx * t
    py = oy + dy * t
    pz = oz + dz * t
    m = mat[iy, ix, iz]
    u, v = face_uv(px, py, pz, nx, ny, nz)
    ar, ag, ab = tex_albedo(m, ix, iy, iz, nx, ny, nz, u, v, time_sec)
    ar /= 255.0
    ag /= 255.0
    ab /= 255.0

    # emisivos
    if m == WINDOW or m == TORCH:
        fl = 0.92 + 0.08 * math.sin(time_sec * 9.0 + ix * 1.7 + iz * 2.3)
        em = 1.0 if m == WINDOW else 1.35
        return ar * em * 1.9 * fl, ag * em * 1.55 * fl, ab * em * 1.0 * fl
    if m == GOLD:
        # brillo metálico cálido con reflejo del sol y algo de emisión
        rr, gg, bb = sky_color(-dx * 0.6 + sunx * 0.4, 0.4, -dz * 0.6 + sunz * 0.4, sunx, suny, sunz, time_sec)
        er = 0.62 * ar * 1.35 + 0.22 * rr / 255.0 + 0.18
        eg = 0.62 * ag * 1.18 + 0.22 * gg / 255.0 + 0.13
        eb = 0.62 * ab * 0.85 + 0.22 * bb / 255.0 + 0.04
        return er, eg, eb

    # luz solar + sombra
    sh_orig_x = px + nx * 0.02
    sh_orig_y = py + ny * 0.02
    sh_orig_z = pz + nz * 0.02
    shadow = shadow_blocked(mat, NX, NY, NZ, sh_orig_x, sh_orig_y, sh_orig_z, sunx, suny, sunz, 90.0)
    ndl = nx * sunx + ny * suny + nz * sunz
    if ndl < 0.0:
        ndl = 0.0
    # luz solar cálida
    sun_r = 1.46
    sun_g = 1.12
    sun_b = 0.74
    direct = (1.0 - shadow) * ndl

    # luz ambiente: cielo arriba, rebote cálido del suelo
    up = 0.5 + 0.5 * ny
    ao = 1.0 if bounce else ambient_occlusion(mat, NX, NY, NZ, ix, iy, iz, nx, ny, nz)
    amb_r = (0.24 + 0.36 * up) * ao
    amb_g = (0.21 + 0.32 * up) * ao
    amb_b = (0.27 + 0.34 * up) * ao

    # rebote cálido del sol en las superficies orientadas hacia el sol (rim)
    rim = 0.0
    if ndl <= 0.05:
        inv = -(nx * sunx + ny * suny + nz * sunz)
        if inv > 0.0:
            rim = inv * inv * (1.0 - shadow) * 0.40

    r = ar * (sun_r * direct + amb_r + rim * 1.3)
    g = ag * (sun_g * direct + amb_g + rim * 0.8)
    b = ab * (sun_b * direct + amb_b + rim * 0.4)

    # agua y cascada: reflejo del cielo + brillo especular
    if is_waterish(m):
        # normal perturbada por ondas
        if abs(ny) > 0.5:
            wx = math.sin(time_sec * 2.1 + px * 0.8 + pz * 0.5) * 0.045
            wz = math.sin(time_sec * 1.7 + pz * 0.9 - px * 0.4) * 0.045
            rnx = wx
            rny = 1.0
            rnz = wz
        else:
            rnx = nx
            rny = 0.0
            rnz = nz
        rl = math.sqrt(rnx * rnx + rny * rny + rnz * rnz)
        rnx /= rl
        rny /= rl
        rnz /= rl
        dotdn = dx * rnx + dy * rny + dz * rnz
        rx = dx - 2.0 * dotdn * rnx
        ry = dy - 2.0 * dotdn * rny
        rz = dz - 2.0 * dotdn * rnz
        cosi = -(dx * rnx + dy * rny + dz * rnz)
        if cosi < 0.0:
            cosi = 0.0
        fres = 0.04 + 0.96 * math.pow(1.0 - cosi, 4.0)
        if m == WATERFALL:
            fres = 0.30
        # traza el reflejo
        if ry > 0.0 or bounce:
            sr, sg, sb = sky_color(rx, ry, rz, sunx, suny, sunz, time_sec)
        else:
            h, rt, rix, riy, riz, rnx2, rny2, rnz2 = trace(mat, NX, NY, NZ,
                                                          px + nx * 0.05, py + ny * 0.05, pz + nz * 0.05,
                                                          rx, ry, rz, 70.0)
            if h:
                mm = mat[riy, rix, riz]
                if is_waterish(mm):
                    sr, sg, sb = sky_color(rx, ry, rz, sunx, suny, sunz, time_sec)
                else:
                    ur, ug, ub = tex_albedo(mm, rix, riy, riz, 0.0, 0.0, 0.0,
                                            (px + rt * rx) - math.floor(px + rt * rx),
                                            (pz + rt * rz) - math.floor(pz + rt * rz), time_sec)
                    # sombreado sencillo del reflejo
                    nd = rnx2 * sunx + rny2 * suny + rnz2 * sunz
                    if nd < 0.0:
                        nd = 0.0
                    sr = ur * (0.28 + 0.95 * nd) + 30.0
                    sg = ug * (0.26 + 0.80 * nd) + 26.0
                    sb = ub * (0.30 + 0.55 * nd) + 34.0
            else:
                sr, sg, sb = sky_color(rx, ry, rz, sunx, suny, sunz, time_sec)
        sr /= 255.0
        sg /= 255.0
        sb /= 255.0
        # especular del sol
        hx = sunx - dx
        hy = suny - dy
        hz = sunz - dz
        hl = math.sqrt(hx * hx + hy * hy + hz * hz)
        if hl > 1e-5:
            hx /= hl
            hy /= hl
            hz /= hl
            spec = math.pow(max(0.0, rnx * hx + rny * hy + rnz * hz), 180.0) * (1.0 - shadow)
        else:
            spec = 0.0
        fmax = 0.72 if m == WATER else 0.55
        fres = min(fres, fmax)
        r = r * (1.0 - fres) + (sr * 0.80 + 0.02) * fres + spec * 1.4
        g = g * (1.0 - fres) + (sg * 0.80 + 0.04) * fres + spec * 1.25
        b = b * (1.0 - fres) + (sb * 0.82 + 0.06) * fres + spec * 0.9
        if m == WATERFALL:
            r = r * 0.55 + 0.45 * (0.85 + 0.15 * fogflut(time_sec, px, py, pz))
            g = g * 0.55 + 0.45 * (0.90 + 0.10 * fogflut(time_sec, px, py, pz))
            b = b * 0.55 + 0.45 * (0.95 + 0.05 * fogflut(time_sec, px, py, pz))

    return r, g, b


@njit(inline='always')
def fogflut(t, x, y, z):
    return math.sin(t * 7.0 + y * 1.3 + x * 0.7) * 0.5 + math.sin(t * 11.0 + z * 0.9) * 0.5


@njit(fastmath=True)
def apply_fog(colr, colg, colb, t, dx, dy, dz, sunx, suny, sunz, time_sec):
    # niebla exponencial teñida por el sol
    dens = 0.0009
    f = 1.0 - math.exp(-t * dens)
    if f > 0.90:
        f = 0.90
    # color de la bruma en esa dirección
    fr, fg, fb = sky_color(dx, dy * 0.25 + 0.08, dz, sunx, suny, sunz, time_sec)
    colr = colr * (1.0 - f) + (fr / 255.0) * 0.82 * f
    colg = colg * (1.0 - f) + (fg / 255.0) * 0.82 * f
    colb = colb * (1.0 - f) + (fb / 255.0) * 0.82 * f
    return colr, colg, colb


@njit(fastmath=True)
def render_pixel(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz,
                 sunx, suny, sunz, time_sec, quality):
    """Lanza un rayo y devuelve (r, g, b) en 0..1."""
    hit, t, ix, iy, iz, nx, ny, nz = trace(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz, 150.0)
    if not hit:
        r, g, b = sky_color(dx, dy, dz, sunx, suny, sunz, time_sec)
        # estrellas tenues arriba
        return r / 255.0, g / 255.0, b / 255.0
    # si el primer impacto es agua/transparente, buscar el sólido detrás
    m = mat[iy, ix, iz]
    if is_transparent(m):
        r, g, b = shade_hit(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz, t, ix, iy, iz, nx, ny, nz,
                            sunx, suny, sunz, time_sec, False)
        r, g, b = apply_fog(r, g, b, t, dx, dy, dz, sunx, suny, sunz, time_sec)
        return r, g, b
    r, g, b = shade_hit(mat, NX, NY, NZ, ox, oy, oz, dx, dy, dz, t, ix, iy, iz, nx, ny, nz,
                        sunx, suny, sunz, time_sec, False)
    r, g, b = apply_fog(r, g, b, t, dx, dy, dz, sunx, suny, sunz, time_sec)
    return r, g, b


@njit(parallel=True, fastmath=True)
def render_buffer(mat, NX, NY, NZ, out,
                  camx, camy, camz,
                  rx, ry, rz, ux, uy, uz, vx, vy, vz,
                  fov_tan, aspect,
                  sunx, suny, sunz, time_sec, ss):
    """Renderiza un fotograma completo en out (H, W, 3) float32."""
    Hh = out.shape[0]
    Ww = out.shape[1]
    inv_ss = 1.0 / ss
    inv_ss2 = 1.0 / (ss * ss)
    for j in prange(Hh):
        for i in range(Ww):
            ar = 0.0
            ag = 0.0
            ab = 0.0
            for sj in range(ss):
                for si in range(ss):
                    # subpíxel
                    u = ((i + (si + 0.5) * inv_ss) / Ww) * 2.0 - 1.0
                    v = 1.0 - ((j + (sj + 0.5) * inv_ss) / Hh) * 2.0
                    sx = rx + ux * u * fov_tan * aspect + vx * v * fov_tan
                    sy = ry + uy * u * fov_tan * aspect + vy * v * fov_tan
                    sz = rz + uz * u * fov_tan * aspect + vz * v * fov_tan
                    l = math.sqrt(sx * sx + sy * sy + sz * sz)
                    sx /= l
                    sy /= l
                    sz /= l
                    pr, pg, pb = render_pixel(mat, NX, NY, NZ, camx, camy, camz, sx, sy, sz,
                                              sunx, suny, sunz, time_sec, 1)
                    ar += pr
                    ag += pg
                    ab += pb
            out[j, i, 0] = ar * inv_ss2
            out[j, i, 1] = ag * inv_ss2
            out[j, i, 2] = ab * inv_ss2


# ---------------------------------------------------------------------------
# Logotipo: volumen voxel propio renderizado aparte y compuesto en el cielo
# ---------------------------------------------------------------------------
@njit(parallel=True, fastmath=True)
def render_logo(mat, NXl, NYl, NZl, out,
                span_x, span_y, off_x, off_y,
                cam_dx, cam_dy, cam_dz,
                sunx, suny, sunz, time_sec, ss):
    """Renderiza el volumen del logotipo en out (H, W, 4) RGBA (0..1)."""
    Hh = out.shape[0]
    Ww = out.shape[1]
    cx = NXl * 0.5
    cy = NYl * 0.5
    cz = NZl * 0.5
    # cámara lejana con perspectiva suave
    camx = cx + cam_dx
    camy = cy + cam_dy
    camz = cz - cam_dz
    # luz frontal cálida para que el relieve se lea
    lx, ly, lz = 0.42, 0.34, -0.84
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= ll
    ly /= ll
    lz /= ll
    inv_ss = 1.0 / ss
    inv_ss2 = 1.0 / (ss * ss)
    for j in prange(Hh):
        for i in range(Ww):
            ar = 0.0
            ag = 0.0
            ab = 0.0
            aa = 0.0
            for sj in range(ss):
                for si in range(ss):
                    u = ((i + (si + 0.5) * inv_ss) / Ww) * 2.0 - 1.0
                    v = 1.0 - ((j + (sj + 0.5) * inv_ss) / Hh) * 2.0
                    px = cx + (u + off_x) * span_x
                    py = cy + (v + off_y) * span_y
                    pz = cz
                    dx = px - camx
                    dy = py - camy
                    dz = pz - camz
                    l = math.sqrt(dx * dx + dy * dy + dz * dz)
                    dx /= l
                    dy /= l
                    dz /= l
                    hit, t, ix, iy, iz, nx, ny, nz = trace(mat, NXl, NYl, NZl,
                                                           camx, camy, camz,
                                                           dx, dy, dz, cam_dz * 2.5)
                    if hit:
                        m = mat[iy, ix, iz]
                        if m != AIR:
                            r, g, b = shade_hit(mat, NXl, NYl, NZl, camx, camy, camz,
                                                dx, dy, dz, t, ix, iy, iz, nx, ny, nz,
                                                lx, ly, lz, time_sec, True)
                            ar += r
                            ag += g
                            ab += b
                            aa += 1.0
            out[j, i, 0] = ar * inv_ss2
            out[j, i, 1] = ag * inv_ss2
            out[j, i, 2] = ab * inv_ss2
            out[j, i, 3] = aa * inv_ss2
