"""
Generador del Intro Pack "Aventura de bloques" (v3) para Reimagined Intro v4.

Escena cinematográfica voxel renderizada con un trazador de rayos (DDA) en
Numba: cañón con río y puente, aldea amurallada con atalaya, acantilado con
cascada, cordillera al fondo, sol naciente y logotipo tridimensional flotando
en el cielo. Incluye audio.ogg sintetizado.

Uso:
    python generar.py            -> crea aventura-de-bloques.zip
    python generar.py carpeta    -> escribe el pack como carpeta desempaquetada
    python generar.py muestra    -> guarda 5 fotogramas de muestra en ./muestra

Requiere: pillow, numpy, numba y soundfile.
"""
import io
import json
import math
import os
import shutil
import sys
import time
import zipfile

import numpy as np
from PIL import Image, ImageFilter

# --------------------------------------------------------------------------
# Ajustes generales
# --------------------------------------------------------------------------
W, H = 1280, 720
FPS = 30
DURACION = 5.0
N_FRAMES = int(FPS * DURACION)
SEED = 26

SS = 2                  # supermuestreo del trazador (2 = antialias)
OUTNAME = "aventura-de-bloques.zip"

METADATA = {
    "id": "aventura_de_bloques",
    "name": "Aventura de bloques",
    "author": "Arena",
    "version": "3.0.0",
    "description": "Intro voxel cinematográfica de 5 segundos: cañón, aldea amurallada con atalaya y logotipo de bloques al amanecer.",
    "fps": FPS,
}

JPEG_QUALITY = 88


def _grade(img):
    """Tonemapping fílmico + saturación + contraste suave."""
    x = np.clip(img * 1.10, 0.0, None)
    x = 1.0 - np.exp(-x * 1.0)
    x = np.power(x, 1.0 / 1.15)
    lum = (x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722)[..., None]
    x = lum + (x - lum) * 1.20
    x = (x - 0.5) * 1.10 + 0.5
    return np.clip(x, 0.0, 1.0)


def _vignette(arr):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vx = (xx / W - 0.5) * 2.0
    vy = (yy / H - 0.5) * 2.0
    v = 1.0 - 0.16 * np.clip((vx * vx + vy * vy) - 0.35, 0.0, None)
    return arr * v[..., None]


class Scene:
    def __init__(self):
        import world
        import voxel
        self.world = world
        self.voxel = voxel
        self.mat, self.info = world.build_world()
        self.lmat, self.linfo = world.build_logo_volume()
        self.cam = world.make_camera()
        self.sun = world.sun_direction()

    def render(self, t):
        voxel = self.voxel
        world = self.world
        sx, sy, sz = self.sun
        out = np.zeros((H, W, 3), dtype=np.float32)
        pos, fwd, right, up, fovt = self.cam.basis(t)
        voxel.render_buffer(self.mat, world.NX, world.NY, world.NZ, out,
                            pos[0], pos[1], pos[2],
                            fwd[0], fwd[1], fwd[2],
                            right[0], right[1], right[2],
                            up[0], up[1], up[2],
                            fovt, W / H, sx, sy, sz, t, SS)
        # --- logotipo voxel (plano medio, aparece con la cámara) ---
        appear = max(0.0, min(1.0, (t - 0.15) / 0.85))
        appear = appear * appear * (3.0 - 2.0 * appear)
        if appear > 0.002:
            linfo = self.linfo
            LW = int(W * 0.58)
            LH = int(round(LW / linfo["aspect"]))
            logo = np.zeros((LH, LW, 4), dtype=np.float32)
            sway = math.sin(t * 0.8) * 0.008
            voxel.render_logo(self.lmat, *linfo["size"], logo,
                              linfo["span_x"], linfo["span_y"],
                              sway, 0.01, 0.0, 0.0, 420.0,
                              sx, sy, sz, t, 2)
            logo[..., 3] *= appear
            # sombra suave para despegar el logotipo del cielo
            a_img = Image.fromarray((np.clip(logo[..., 3], 0, 1) * 255).astype(np.uint8))
            sha = np.asarray(a_img.filter(ImageFilter.GaussianBlur(7))).astype(np.float32) / 255.0
            ox = (W - LW) // 2
            oy = int(H * 0.042) + int((1.0 - appear) * 8)
            reg = out[oy:oy + LH, ox:ox + LW]
            reg *= (1.0 - 0.55 * sha[..., None])
            a = logo[..., 3:4]
            reg[:] = reg * (1.0 - a) + logo[..., :3] * a

        # --- postproceso ---
        img = _grade(out)
        img = _vignette(img)
        # fundido de entrada y salida a negro
        fade = 1.0
        if t < 0.28:
            fade = t / 0.28
        if t > DURACION - 0.55:
            fade = min(fade, max(0.0, (DURACION - t) / 0.55))
        if fade < 1.0:
            img *= fade
        # grano fino
        rng = np.random.default_rng(1000 + int(t * 1000))
        img = img + rng.normal(0.0, 0.006, img.shape).astype(np.float32)
        return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB")


def _jpeg_bytes(im, quality=JPEG_QUALITY):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality, optimize=True, subsampling=1)
    return b.getvalue()


# --------------------------------------------------------------------------
# Audio sintetizado (audio.ogg)
# --------------------------------------------------------------------------
def _synth_audio(path="audio.ogg", sr=48000):
    try:
        import soundfile as sf
    except ImportError:
        return False
    n = int(sr * DURACION)
    buf = np.zeros((n, 2), dtype=np.float32)
    rng = np.random.default_rng(7)

    def add(sig, start, gain=1.0, pan=0.0):
        i0 = int(start * sr)
        s_off = 0
        if i0 < 0:
            s_off = -i0
            i0 = 0
        if i0 >= n or s_off >= len(sig):
            return
        m = min(len(sig) - s_off, n - i0)
        if m <= 0:
            return
        left = math.cos((pan + 1) * math.pi / 4)
        right = math.sin((pan + 1) * math.pi / 4)
        buf[i0:i0 + m, 0] += sig[s_off:s_off + m] * gain * left
        buf[i0:i0 + m, 1] += sig[s_off:s_off + m] * gain * right

    def env_exp(length, decay, attack=0.004):
        t = np.arange(int(length * sr)) / sr
        a = np.minimum(1.0, t / max(attack, 1e-4))
        return a * np.exp(-t / decay)

    def kick(length=0.55, f0=120, f1=40):
        t = np.arange(int(length * sr)) / sr
        f = f1 + (f0 - f1) * np.exp(-t * 28)
        ph = 2 * np.pi * np.cumsum(f) / sr
        return np.sin(ph) * env_exp(length, 0.18, 0.0015) + 0.25 * np.sin(2 * ph) * env_exp(length, 0.06, 0.001)

    def tom(length=0.5, f0=150, f1=72):
        t = np.arange(int(length * sr)) / sr
        f = f1 + (f0 - f1) * np.exp(-t * 16)
        ph = 2 * np.pi * np.cumsum(f) / sr
        return np.sin(ph) * env_exp(length, 0.15, 0.002)

    def noise_band(length, lo, hi, seed=1):
        r = np.random.default_rng(seed)
        x = r.normal(0, 1, int(length * sr)).astype(np.float32)
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
        mask = ((freqs >= lo) & (freqs <= hi)).astype(np.float32)
        X *= mask
        y = np.fft.irfft(X, n=len(x)).astype(np.float32)
        return y

    def snare(length=0.28, seed=5):
        y = noise_band(length, 800, 6500, seed)
        y /= (np.max(np.abs(y)) + 1e-6)
        t = np.arange(len(y)) / sr
        return (y * 0.85 + np.sin(2 * np.pi * 185 * t) * 0.45) * env_exp(length, 0.085, 0.001)

    def boom(length=1.6, f0=70, f1=30):
        t = np.arange(int(length * sr)) / sr
        f = f1 + (f0 - f1) * np.exp(-t * 5)
        ph = 2 * np.pi * np.cumsum(f) / sr
        return np.sin(ph) * env_exp(length, 0.55, 0.004)

    def note(freq, dur=0.5, wave_type="tri", decay=0.3, attack=0.008):
        t = np.arange(int(dur * sr)) / sr
        if wave_type == "tri":
            s = 2 / np.pi * np.arcsin(np.sin(2 * np.pi * freq * t))
            s = s + 0.3 * np.sin(2 * np.pi * freq * 2 * t)
        elif wave_type == "saw":
            s = 2 * (t * freq - np.floor(0.5 + t * freq))
        else:
            s = np.sin(2 * np.pi * freq * t)
        return s * env_exp(dur, decay, attack)

    def pad(freqs, dur, gain=0.05):
        t = np.arange(int(dur * sr)) / sr
        out = np.zeros_like(t)
        for f in freqs:
            out += np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2 * t + 0.5)
            out += 0.3 * np.sin(2 * np.pi * f * 0.5 * t + 0.2)
        env = np.minimum(1.0, t / 0.9) * np.minimum(1.0, (dur - t) / 1.0)
        return out * env * gain / max(1, len(freqs))

    def reverse_swell(length=2.0, seed=9):
        y = noise_band(length, 180, 3200, seed)
        y /= (np.max(np.abs(y)) + 1e-6)
        t = np.arange(len(y)) / sr
        env = np.power(t / length, 2.6) * np.minimum(1.0, (length - t) / 0.12)
        return y * env * 0.55

    # --- drone / pad coral: Re menor -> Si bemol -> Fa -> Do -> Re ---
    seg = DURACION / 5.0
    chords = [
        [146.83, 220.0, 293.66],      # Dm
        [116.54, 174.61, 233.08],     # Bb
        [130.81, 196.0, 261.63],      # C sus
        [174.61, 220.0, 349.23],      # F
        [146.83, 220.0, 293.66, 440.0],  # Dm abierto
    ]
    for i, ch in enumerate(chords):
        add(pad(ch, seg + 0.6, gain=0.85), i * seg - 0.1, gain=0.95)

    # sub-graves
    t = np.arange(n) / sr
    sub = np.sin(2 * np.pi * 43.65 * t) * 0.10 * np.minimum(1.0, t / 0.8)
    buf[:, 0] += sub
    buf[:, 1] += sub

    # --- tambores épicos: 90 bpm ---
    beat = 60.0 / 90.0
    pattern = [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    nb = int(DURACION / beat)
    for b in range(nb):
        tt = b * beat
        if tt < 0.25:
            continue
        p = pattern[b % len(pattern)]
        if p == 1:
            add(kick(), tt, gain=0.62)
            add(tom(), tt + beat * 0.5, gain=0.30, pan=-0.15 if b % 2 else 0.15)
        if b % 6 == 3:
            add(snare(seed=20 + b), tt, gain=0.20, pan=0.1)
    # redoble creciente hacia el golpe del logotipo (t ≈ 1.0)
    for k in range(8):
        tt = 0.25 + k * 0.09
        add(snare(seed=40 + k), tt, gain=0.06 + k * 0.022, pan=0.12 * (-1) ** k)
    # golpe + campana al aparecer el logotipo
    add(boom(), 0.95, gain=0.85)
    add(note(587.33, dur=1.6, wave_type="sin", decay=0.6, attack=0.002), 0.95, gain=0.10)
    add(note(880.0, dur=1.4, wave_type="sin", decay=0.45, attack=0.002), 0.97, gain=0.07, pan=0.2)
    add(note(1174.66, dur=1.2, wave_type="sin", decay=0.35, attack=0.002), 0.99, gain=0.04, pan=-0.2)
    # swell de ruido hacia el final (gran plano del logotipo sobre el valle)
    add(reverse_swell(2.2, 11), DURACION - 2.2, gain=0.55)
    # arpegio heroico suave a partir de 1.6 s
    arp = [293.66, 349.23, 440.0, 587.33, 698.46, 880.0, 587.33, 440.0]
    step = 1 / 6.0
    for i in range(int(DURACION / step)):
        tt = i * step
        if tt < 1.5 or tt > 4.35:
            continue
        f = arp[i % len(arp)]
        add(note(f, dur=step * 1.7, wave_type="tri", decay=0.14), tt,
            gain=0.075 * min(1.0, (tt - 1.5) / 0.8), pan=0.35 * math.sin(i * 0.9))
    # bajo
    bass_notes = [73.42, 58.27, 65.41, 87.31, 73.42]
    for i, f in enumerate(bass_notes):
        add(note(f, dur=seg * 0.95, wave_type="sin", decay=1.2, attack=0.05),
            i * seg, gain=0.22)

    # fades globales
    ramp = int(0.20 * sr)
    buf[:ramp] *= np.linspace(0, 1, ramp)[:, None]
    end = int(0.60 * sr)
    buf[-end:] *= np.linspace(1, 0, end)[:, None]
    peak = float(np.max(np.abs(buf))) or 1.0
    buf = np.tanh(buf / peak * 1.4) * 0.86
    sf.write(path, buf, sr, format="OGG", subtype="VORBIS")
    return True


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else "zip"

    if modo == "muestra":
        os.makedirs("muestra", exist_ok=True)
        sc = Scene()
        for idx in (0, 45, 90, 126, 142):
            sc.render(idx / FPS).save(os.path.join("muestra", f"fotograma_{idx + 1:04}.png"))
        print("Muestras en ./muestra")
        return

    t0 = time.time()
    print("Construyendo mundo...")
    sc = Scene()
    print(f"  mundo listo en {time.time() - t0:.1f} s")

    tmp_audio = "/tmp/audio_intro.ogg"
    ok_audio = _synth_audio(tmp_audio)
    print("audio:", "sintetizado (audio.ogg)" if ok_audio else "omitido (falta soundfile)")

    frames = []
    t1 = time.time()
    for i in range(N_FRAMES):
        if i % 5 == 0:
            el = time.time() - t1
            eta = el / max(1, i) * (N_FRAMES - i) if i else 0
            print(f"  fotograma {i + 1}/{N_FRAMES}  ({el:.0f}s, eta {eta:.0f}s)", end="\r", flush=True)
        frames.append(_jpeg_bytes(sc.render(i / FPS)))
    print()

    thumb = sc.render(int(N_FRAMES * 0.88 / FPS))
    tb = io.BytesIO()
    thumb.save(tb, "PNG", optimize=True)
    thumb_bytes = tb.getvalue()

    if modo == "carpeta":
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
    print(f"Pack creado: {OUTNAME} ({size / 1024 / 1024:.2f} MB, {N_FRAMES} fotogramas, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
