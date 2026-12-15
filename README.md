# Aventura de bloques — Reimagined Intro v4

Intro voxel de 5 segundos a 30 FPS, 1280×720, inspirada en el estilo de un mundo de bloques legendario: hora dorada, sierras de bloques en tres capas con paralaje, aldea con atalaya y banderín, chispas flotantes, logotipo con relieve y música sintetizada (`audio.ogg`, Ogg Vorbis). Archivo listo: `aventura-de-bloques.zip`.

El ZIP incluye `intro_pack.json`, `thumbnail.png`, `audio.ogg` y los 150 fotogramas en `intro/` según la documentación de Reimagined Intro v4.

## Instalar desde GitHub

1. Repositorio público: `Isacrack/intro-minecraft` (rama `main`).
2. URL de descarga directa para **Install Intro Pack from URL**:

   `https://raw.githubusercontent.com/Isacrack/intro-minecraft/main/aventura-de-bloques.zip`

   (También sirve `https://github.com/Isacrack/intro-minecraft/raw/refs/heads/main/aventura-de-bloques.zip`.)

3. En Minecraft, abre Intro Packs con F8, elige instalar desde URL, pega la dirección y pulsa Download & Install. Selecciona el pack. Prueba con F6.

Alternativa local: copia `aventura-de-bloques.zip` en la carpeta `.minecraft/intros/` de tu instancia. Reinicia si no aparece.

## Regenerar el pack

`generar.py` permite regenerar el pack con Python 3 y las librerías `pillow`, `numpy` y `soundfile`:

```
python generar.py            # crea aventura-de-bloques.zip
python generar.py carpeta    # escribe el pack como carpeta desempaquetada
python generar.py muestra    # guarda 4 fotogramas de muestra en ./muestra
```

No utiliza recursos oficiales de Minecraft: todos los fotogramas y el audio son procedurales.
