# Aventura de bloques — Reimagined Intro v4

Intro voxel cinematográfica de 5 segundos a 30 FPS, 1280×720, con estética de mundo de bloques al amanecer: cañón con río y puente, aldea amurallada con atalaya y banderín, acantilado con cascada, cordillera con nieve al fondo y un logotipo tridimensional de bloques flotando en el cielo. Incluye `audio.ogg` (Ogg Vorbis) con tambores épicos, pad coral, campana y swell final.

Archivo listo: `aventura-de-bloques.zip` (versión 3.0.0: 150 fotogramas JPEG 1280×720, `thumbnail.png`, `audio.ogg` y `intro_pack.json`).

## Instalar desde GitHub

URL de descarga directa para **Install Intro Pack from URL**:

```
https://raw.githubusercontent.com/Isacrack/intro-minecraft/main/aventura-de-bloques.zip
```

También sirve:

```
https://github.com/Isacrack/intro-minecraft/raw/refs/heads/main/aventura-de-bloques.zip
```

En Minecraft, pulsa **F8** (Intro Packs), elige **Install Intro Pack from URL**, pega la dirección, pulsa **Download & Install**, selecciona **Aventura de bloques** y prueba con **F6**.

Alternativa local: copia `aventura-de-bloques.zip` en `.minecraft/intros/`.

## Regenerar el pack

El render es procedural (trazador de rayos DDA sobre un mundo voxel) y no usa recursos oficiales de Minecraft. Requiere Python 3 con `pillow`, `numpy`, `numba` y `soundfile`:

```
python generar.py            # crea aventura-de-bloques.zip (~5 min)
python generar.py carpeta    # escribe el pack como carpeta desempaquetada
python generar.py muestra    # guarda 5 fotogramas de muestra en ./muestra
```

Módulos:

- `world.py`: relieve, río, aldea, puente, cascada, cordillera, logotipo y trayectoria de cámara.
- `voxel.py`: materiales, texturas de bloque, trazado de rayos, sombras, oclusión ambiental, agua reflectante, nubes, sol/luna y postproceso del logotipo.
- `generar.py`: composición de fotogramas, logotipo, etalonaje, `audio.ogg` y empaquetado ZIP.
