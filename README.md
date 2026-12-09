# 3D_Convert

Wandelt 360°-Mono-Videos und -Bilder (z. B. Insta360, 7680×3840) lokal per KI-Tiefenschätzung in
360°-3D um: Top-Bottom, 7680×7680, linkes Auge oben, ohne Ton.

## Architektur

```
Video 7680×3840 ──FFmpeg──► Originalbild (wird nie skaliert) ───────────┐
                                 ▼ temporäre kleine Kopie               │
              6 unverzerrte Ansichten rundum (je 90°, überlappend)      │
                                 ▼                                      │
                        Depth Anything V2 (GPU)                         │
                                 ▼                                      │
        Ansichten angleichen, nahtlos zum Ring zusammensetzen           │
                                 ▼                                      │
                     Glättung über Optical Flow                         │
                                 ▼                                      │
     Personen suchen, heranzoomen, mit Kopf und Haaren nachrechnen      ▼
                                 └──► Tiefe auf 8K, Kanten exakt nach Originalfarben
                                                  ▼
               linkes + rechtes Auge, Pole ausgeblendet, Lücken gefüllt
                                                  ▼
               FFmpeg: H.264/H.265 ──► 360°-3D-Metadaten
```

Warum sechs Ansichten? Tiefen-KIs kennen nur normale Fotos. Im verzerrten 360°-Bild schätzen sie
eine Säule oben anders ein als unten. Die überlappenden Ansichten ersetzen auch das seitliche
Padding: Der Ring hat hinten keine Naht. Die Kanten richtet ein Farbvergleich mit dem Original aus.
Der zuerst verwendete Guided Filter erzeugte an Pfosten und Laternen einen Hof.

| Datei | Aufgabe |
|---|---|
| `convert_3d.py` | **Einstellungen (ganz oben)**, Ablauf, Fortschritt |
| `app.pyw`, `gui.py`, `editor.py` | Programmfenster: Drop, Tiefe bearbeiten, Berechnen |
| `vr3d/depth.py` | 6 Ansichten, KI-Tiefe, Zusammensetzen, Glättung |
| `vr3d/details.py` | dünne Gegenstände und Hängelampen samt Seilen nachrechnen |
| `vr3d/people.py` | Personen finden, verfolgen und einzeln nachrechnen |
| `vr3d/layers.py` | Personen und Lampen pixelgenau freistellen, Hintergrund dahinter ergänzen |
| `vr3d/room.py` | Innenräume: Tiefe am Boden eichen, Boden und Decke ebnen, durch Glastüren schauen |
| `vr3d/scene.py` | Innenraum-Bilder: Fenster, Möbel und Pflanzen erkennen (DPT-Large ADE20K, Apache-2.0) und fein berechnen |
| `vr3d/inpaint.py` | Verdeckte Stellen in Innenraum-Bildern ergänzen (LaMa, Apache-2.0) |
| `vr3d/stereo.py` | Objektkanten, Stereo-Bilder, Lückenfüllung |
| `vr3d/video.py` | Lesen und Schreiben mit FFmpeg |
| `vr3d/image.py` | Bilder lesen und schreiben |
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

Beim ersten Video werden zusätzlich das KI-Modell (rund 100 MB) und die Personen-Erkennung (36 MB) heruntergeladen.

## Benutzung

Insta360-Dateien (`.insv`) zuerst in Insta360 Studio als **360°-Video, 7680×3840, MP4** exportieren.

**Programm „3D Convert“:** Symbol auf dem Desktop öffnen (legt die Installation an) oder `3D_Convert_Starten.bat`.

1. Bild oder Video in das Feld **DROP** ziehen.
2. Die Tiefenkarte wird berechnet und erscheint im gleichen Fenster zum Bearbeiten.
3. **Berechnen** klicken. Am Schluss zeigt das Fenster die fertige Datei.

Meldungen und Fehler stehen in `3D_Convert.log`. Weitere Wege:

- **Windows, Pico G3:** ein oder mehrere Videos auf `3D_Convert_Pico_G3.bat` ziehen.
- **Windows, volle Auflösung:** Videos auf `3D_Convert_Windows.bat` ziehen.
- **macOS, Linux:** Starter doppelklicken, es öffnet sich das gleiche Fenster.
  Auf dem Mac ist das der einzige Weg, weil der Finder keine Dateien an `.command` übergibt.

Das Ergebnis `NAME_3D_TB_8K.mp4` liegt neben dem Original. Vorhandene Dateien werden nicht
überschrieben. Andere Auflösungen werden nicht hochskaliert und heißen z. B. `NAME_3D_TB_5760x5760.mp4`.

**360°-Bilder** (JPG, PNG, TIFF, WebP) gehen genauso: Datei auf den Starter ziehen. Ergebnis ist z. B.
`NAME_3D_TB_8K.jpg`. Für 3D-Fotos gibt es keine einheitlichen Metadaten, im Player deshalb
„360° / 3D / Top-Bottom“ wählen, falls er es nicht am Namen erkennt.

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

**Pico G3:** Im Fenster „Pico G3“ wählen. Die Brille spielt 360°-3D höchstens in 5760×5760 ab, das
Profil speichert deshalb H.265 in dieser Grösse. Verkleinert wird erst das fertige 3D-Bild.

Dauerhaft umschalten mit `CODEC = "h265"` oder `CODEC = "pico"` in `convert_3d.py`.

## Schärfe in der Brille

Entscheidend ist die Auflösung der Quelle. Die Pico G3 zeigt etwa 19 Pixel pro Grad, die Quest 3 etwa 25:

| Quelle | Pixel pro Grad |
|---|---|
| 3840 breit (4K, Proxy) | 10,7 |
| 5760 breit | 16 |
| 7680 breit (8K) | 21,3 |

Deshalb immer das 8K-Original verwenden, nie eine Proxy-Datei.

## Wichtigste Einstellungen

| Einstellung | Wirkung |
|---|---|
| `PARALLAX_FACTOR` | 3D-Stärke: 1.0 natürlich; mehr = stärker, aber der Boden rückt näher |
| `SHARPNESS` | Schärfung: 0 = Original, 0.3 = Standard, 0.6 = stark (kann flimmern) |
| `IPD_MM` | Augenabstand |
| `EYE_HEIGHT_M` | gefühlte Augenhöhe; grösser = Boden weiter weg |
| `TEMPORAL_SMOOTHING` | höher = weniger Flackern |
| `DEPTH_DETAIL` | KI-Auflösung: 518 schnell, 756 fein (Standard), 1022 sehr fein |
| `THIN_OBJECTS_VIDEO` | `True` = dünne Gegenstände auch in Videos nachrechnen (rund viermal so lange) |
| `MAX_PARALLAX_DEG` | Obergrenze für sehr nahe Objekte; kleiner = angenehmer |

Das Standardmodell (Small) und die Personen-Erkennung YOLOX dürfen kommerziell genutzt werden (Apache 2.0). Die Modelle Base und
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

- Alle erkannten Personen werden einzeln berechnet, auch in einer Menge. Sehr kleine (unter 48 Pixel hoch,
  in 8K rund 40 m, in 4K rund 22 m entfernt) und fast ganz verdeckte Personen behalten die normale Tiefe.
- Die KI schätzt die Tiefe. Glas, Spiegelungen, Haare und feine Äste können Fehler zeigen.
- Bei ruhiger Kamera steht hinter Personen der echte Hintergrund, sonst wird er aus der Umgebung ergänzt.
- Andere verdeckte Bereiche werden durch leichtes Dehnen des Hintergrunds daneben gefüllt, nicht neu erfunden.
- 10-Bit-Quellen bleiben nur mit H.265 in 10 Bit.

Tests für Entwickler: `pip install pytest`, dann `python -m pytest tests`.

## Korrekturen für ein einzelnes Bild

Manches verrät ein Foto nicht, z. B. ob eine Pflanze in der Vase steht oder weit dahinter. Dafür kann neben
`Bild.png` eine Datei `Bild_korrektur.json` liegen. Sie wird automatisch verwendet:

    [{"art": "pflanze", "meter": 8.9, "ecken": [[16.8, 49.3], [18.7, 49.3], [18.7, 53.9]]}]

`art` ist `pflanze` oder `aeste` (braune Zweige), `ecken` sind Punkte in Prozent der Bildbreite und Bildhöhe.

## Tiefe selbst bearbeiten (Editor)

Im Programmfenster öffnet sich der Editor von selbst (ausser bei „Ohne Bearbeiten direkt berechnen“).
**3D-Vorschau:** Im Menü „3D-Vorschau“ lässt sich das Bild schon vor dem Berechnen als Wackelbild oder für eine
**Rot-Cyan-** bzw. **Grün-Magenta-Brille** anzeigen, mit allen Korrekturen. Die Brillen-Ansicht bleibt beim Zoomen und
Bearbeiten aktiv.

**Kanten automatisch** (eingeschaltet): Grob über einen Gegenstand malen genügt. Beim Loslassen füllt das Programm
die Änderung bis an die Kante des Gegenstands auf und nimmt zurück, was darüber hinaus gemalt wurde. Wo der Strich
beginnt, legt fest, was der Gegenstand ist. Für pixelgenaues Malen ausschalten.

**Reparieren (einkreisen):** Den Fehler mit gedrückter Maustaste umfahren, egal wie gross. Das Programm zerlegt den
Kreis an den Farbkanten in Flächen und erkennt, was sie sind (Stuhl, Storen, Baum …). Geändert werden nur die falschen
Flächen, genau bis zur Kante: Was über den Kreis hinausgeht, wird so fortgesetzt, wie es aussen richtig ist; ein Ding
ganz im Kreis bekommt die Tiefe eines gleichen Dings daneben oder dessen, worauf es steht. Passt es nicht, zeigt **Andere Variante** weitere Lösungen
(KI, Umgebung, Glatt). Alles ausserhalb des Kreises gilt als richtig und bleibt unverändert.

Rot ist nah, blau ist weit. Mit **+ Näher** und **− Weiter** malen, mit der **Pipette** eine Tiefe aufnehmen und
damit weitermalen. **Nur gleiche Farbe** malt z. B. nur auf dem Blatt und nicht auf der Wand dahinter.
Die Korrektur wird neben der Datei gespeichert (`..._tiefe.npz`) und beim nächsten Mal wieder verwendet.

Videos: Die Korrektur gilt ab der bearbeiteten Stelle, folgt der Bewegung im Bild und endet beim nächsten
Schnitt. Mit **Weitere Stelle ...** lässt sich eine andere Sekunde bearbeiten.

## Lern-Ordner

Jedes Mal, wenn du ein Bild im Editor korrigierst und auf **Berechnen** drückst, legt das Programm
im Ordner `Lernen` (im Programmordner) ein Lern-Beispiel ab: Bild, automatische Tiefe und deine
korrigierte Tiefe (verkleinert auf 2048 Pixel Breite, etwa 3 MB). Kleine Korrekturen unter 0.5 % der
Bildfläche werden nicht gespeichert, ein erneut korrigiertes Bild ersetzt sein altes Beispiel.
Ab etwa 20–50 Beispielen kann die Tiefen-KI damit nachtrainiert werden.
