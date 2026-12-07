# 3D_Convert

Wandelt 360°-Mono-Videos (z. B. Insta360, 7680×3840) lokal per KI-Tiefenschätzung in
360°-3D-Videos um: Top-Bottom, 7680×7680, linkes Auge oben, ohne Ton.

## Architektur

```
Video 7680×3840 ──FFmpeg──► Originalbild (wird nie skaliert) ─────────────┐
                                 │                                        │
                                 ▼ temporäre Kopie 1540×770               │
                     15 % Rand links/rechts anfügen                       │
                                 ▼                                        │
                        Depth Anything V2 (GPU)                           │
                                 ▼                                        │
                     Rand überblenden und wegschneiden                    │
                                 ▼                                        │
                     Glättung über Optical Flow                           │
                                 ▼                                        ▼
                     Tiefe auf 8K ──► Guided Filter (Führung: 8K-Original)
                                 ▼
             linkes + rechtes Auge, Pole ausgeblendet, Lücken gefüllt
                                 ▼
          7680×7680 ──FFmpeg──► H.264/H.265 ──► 360°-3D-Metadaten
```

| Datei | Aufgabe |
|---|---|
| `convert_3d.py` | **Einstellungen (ganz oben)**, Ablauf, Fortschritt |
| `gui.py` | Drag-and-Drop-Fenster |
| `vr3d/depth.py` | KI-Tiefe, nahtlose Rückseite, Glättung |
| `vr3d/stereo.py` | Guided Filter, Stereo-Bilder, Lückenfüllung |
| `vr3d/video.py` | Lesen und Schreiben mit FFmpeg |
| `vr3d/metadata.py` | Google Spatial Media Metadata (V1 und V2) |

## Installation (einmalig)

**Windows** (empfohlen: NVIDIA-Karte ab RTX 20, 16 GB RAM)

1. Auf GitHub **Code → Download ZIP**, dann entpacken.
2. Doppelklick auf `1_Installieren_Windows.bat`. Das Skript installiert bei Bedarf Python 3.12
   und FFmpeg, danach PyTorch und die Pakete (mehrere GB).
3. Am Ende sollte `NVIDIA-Grafikkarte nutzbar: JA` stehen.

Falls Windows warnt: „Weitere Informationen“ → „Trotzdem ausführen“.

**macOS / Linux:** `1_Installieren_Mac_Linux.command` starten. Voraussetzung auf dem Mac sind
Python von [python.org](https://www.python.org) und [Homebrew](https://brew.sh).

Beim ersten Video wird zusätzlich das KI-Modell heruntergeladen (rund 100 MB).

## Benutzung

Insta360-Dateien (`.insv`) zuerst in Insta360 Studio als **360°-Video, 7680×3840, MP4** exportieren.

- **Windows:** ein oder mehrere Videos auf `3D_Convert_Windows.bat` ziehen.
- **Fenster (Windows, macOS, Linux):** Starter doppelklicken und Videos ins Fenster ziehen.
  Auf dem Mac ist das der einzige Weg, weil der Finder keine Dateien an `.command` übergibt.

Das Ergebnis `NAME_3D_TB_8K.mp4` liegt neben dem Original. Vorhandene Dateien werden nicht
überschrieben. Andere Auflösungen werden nicht hochskaliert und heißen z. B. `NAME_3D_TB_5760x5760.mp4`.

**Vor langen Videos immer zuerst „Nur 5 Sekunden testen“ anhaken** und in der Brille prüfen.
Eine abgebrochene Umwandlung beginnt wieder von vorn.

## H.264 oder H.265?

Standard ist H.264. Das Format endet offiziell aber bei rund 35,6 Millionen Pixeln pro Bild,
7680×7680 sind 59 Millionen. Die Datei entsteht trotzdem, aber:

| | H.264 | H.265 |
|---|---|---|
| Erstellen | meist nur über den Prozessor, langsam | NVIDIA ab GTX 10 in Hardware |
| Weiterverarbeiten am PC | nur mit Software-Dekodierung, vorher testen | gut |
| Abspielen in der VR-Brille | voraussichtlich nicht möglich | Quest 3: bis etwa 30 Bilder/s |

Umschalten im Fenster oder dauerhaft mit `CODEC = "h265"` in `convert_3d.py`.

## Schärfe in der Brille

Entscheidend ist die Auflösung der Quelle. Die Quest 3 zeigt etwa 25 Pixel pro Grad:

| Quelle | Pixel pro Grad |
|---|---|
| 3840 breit (4K, Proxy) | 10,7 |
| 5760 breit | 16 |
| 7680 breit (8K) | 21,3 |

Deshalb immer das 8K-Original verwenden, nie eine Proxy-Datei.

## Wichtigste Einstellungen

| Einstellung | Wirkung |
|---|---|
| `PARALLAX_FACTOR` | 3D-Stärke: 0.5 dezent, 1.0 natürlich, 2.0 kräftig (Standard) |
| `SHARPNESS` | Schärfung: 0 = Original, 0.5 = Standard, 1.0 = stark |
| `IPD_MM` | Augenabstand |
| `NEAR_DISTANCE_M` | Entfernung des nächsten Objekts, draussen meist die Kamerahöhe über dem Boden; kleiner = mehr 3D |
| `TEMPORAL_SMOOTHING` | höher = weniger Flackern |
| `DEPTH_WIDTH` | 2048 für feinere Tiefe, langsamer |
| `GUIDE_COLOR` | `True` = genauere Kanten, langsamer |

Das Standardmodell (Small) darf kommerziell genutzt werden (Apache 2.0). Die Modelle Base und
Large sind genauer, aber nur für nicht-kommerzielle Zwecke lizenziert (CC BY-NC 4.0).

## FFmpeg-Befehle

```bash
# Auflösung, Codec und 360°-3D-Metadaten prüfen
ffprobe -v error -show_streams video_3D_TB_8K.mp4

# Separat aufgenommenen Ton hinzufügen
ffmpeg -i video_3D_TB_8K.mp4 -i ton.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 320k -shortest -strict unofficial fertig.mp4

# H.265-Ergebnis für schwächere Brillen verkleinern
ffmpeg -i video_3D_TB_8K.mp4 -vf scale=5760:5760:flags=lanczos -c:v hevc_nvenc -b:v 80M -tag:v hvc1 klein_360_TB.mp4
```

## Grenzen

- Die KI schätzt die Tiefe. Glas, Spiegelungen, Haare und feine Äste können Fehler zeigen.
- Verdeckte Bereiche werden aus dem Hintergrund daneben ergänzt, nicht neu erfunden.
- 10-Bit-Quellen bleiben nur mit H.265 in 10 Bit.

Tests für Entwickler: `pip install pytest`, dann `python -m pytest tests`.
