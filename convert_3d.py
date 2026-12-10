"""3D_Convert: 360-Grad-Mono-Video -> 360-Grad-3D-Video (Top-Bottom, 7680x7680).

Normale Bedienung: Video auf das Starter-Skript ziehen (siehe README.md).
Im Terminal:       python convert_3d.py video1.mp4 video2.mp4 [--test 5]
"""
from __future__ import annotations

# =============================================================================
#  EINSTELLUNGEN - hier anpassen
# =============================================================================

# --- 3D-Effekt ---
IPD_MM = 64.0             # Augenabstand in Millimetern
PARALLAX_FACTOR = 1.0     # 1.0 = natuerlich; mehr = staerker, aber der Boden rueckt naeher
EYE_HEIGHT_M = 1.5        # Gefuehlte Augenhoehe ueber dem Boden; groesser = Boden weiter weg
MAX_PARALLAX_DEG = 3.5    # Obergrenze fuer sehr nahe Objekte (Augenkomfort)
POLE_FADE_START = 60.0    # Ab diesem Blickwinkel (Grad hoch/runter) laesst 3D nach ...
POLE_FADE_END = 85.0      # ... und ist hier komplett aus

# --- KI-Tiefe ---
ROOM_GEOMETRY = True      # Innenraeume am Boden eichen, Glastueren durchschauen; False = wie frueher
FINE_DEPTH = True         # Innenraum-Bilder: feine Tiefe mit Depth Anything 3 (dauert laenger)
THIN_OBJECTS_IMAGE = True  # Lampenstangen, Kabel usw. in Bildern einzeln nachrechnen
THIN_OBJECTS_VIDEO = False # dasselbe fuer Videos: rund viermal so lange Rechenzeit
REFINE_PEOPLE = True      # Personen einzeln nachrechnen (Koepfe, Haare)
IMAGE_DEPTH_DETAIL = 1022 # dasselbe fuer Einzelbilder (hier zaehlt die Zeit kaum)
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"  # oder ...-Base-hf / ...-Large-hf
DEPTH_DETAIL = 756        # Breite jeder der 6 KI-Ansichten: 518 = schnell, 756 = fein, 1022 = sehr fein
TEMPORAL_SMOOTHING = 0.85 # 0 = aus, 0.85 = normal, 0.93 = sehr ruhig

# --- Schaerfe ---
SHARPNESS = 0.3           # 0 = Original, 0.3 = normal, 0.6 = stark (kann flimmern)

# --- Ausgabe (immer ohne Ton) ---
CODEC = "h264"            # "h264", "h265" oder "pico" (Pico G3: H.265, hoechstens 5760x5760)
BITRATE_MBPS = 120
MAX_BITRATE_MBPS = 150

# =============================================================================

import argparse
import ctypes
import hashlib
import os
import pickle
import queue
import shutil
import sys
import threading
from pathlib import Path

from tqdm import tqdm

from vr3d.image import IMAGE_TYPES, read_image, write_image
from vr3d.video import ConvertError, Reader, Writer, choose_encoder, probe, sample_frames

VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}
PICO_MAX_WIDTH = 5760        # Video
PICO_MAX_IMAGE_WIDTH = 8192  # Einzelbild
LEARN = Path(__file__).resolve().parent / "Lernen"  # deine Korrekturen als Lern-Beispiele
CACHE = Path(__file__).resolve().parent / "cache"  # berechnete Tiefen fuer den Editor (die letzten 5)
DEPTH_VERSION = 4
on_status = None  # vom Fenster gesetzt: on_status(text, anteil 0..1 oder None). Darf Cancelled ausloesen.
_END = object()


class Cancelled(Exception):
    """Der Benutzer hat abgebrochen."""


def status(text: str, share: float | None = None) -> None:
    if on_status:
        on_status(text, share)


def output_path(source: Path, width: int, height: int, test: bool, suffix: str = ".mp4") -> Path:
    """Zielname neben dem Original. Vorhandene Dateien werden nie ueberschrieben."""
    size = "8K" if width == 7680 else f"{width}x{height * 2}"
    stem = f"{source.stem}{'_TEST' if test else ''}_3D_TB_{size}"
    path, number = source.with_name(f"{stem}{suffix}"), 2
    while path.exists():
        path, number = source.with_name(f"{stem}_{number}{suffix}"), number + 1
    return path


def check_input(source: Path):
    if source.suffix.lower() in {".insv", ".360"}:
        raise ConvertError("Das ist eine Kamera-Rohdatei. Bitte zuerst in Insta360 Studio als "
                           "360-Grad-Video (MP4, 7680x3840) exportieren.")
    if source.suffix.lower() == ".insp":
        raise ConvertError("Das ist ein Kamera-Rohbild. Bitte zuerst in Insta360 Studio als "
                           "360-Grad-Bild (JPG) exportieren.")
    if source.suffix.lower() not in VIDEO_TYPES | IMAGE_TYPES:
        raise ConvertError(f"Dateityp {source.suffix or '(ohne Endung)'} wird nicht unterstuetzt.")
    if not source.is_file():
        raise ConvertError("Datei nicht gefunden.")
    info = None if source.suffix.lower() in IMAGE_TYPES else probe(source)
    if info:
        check_shape(info.width, info.height)
    return info


def check_shape(width: int, height: int) -> None:
    # Manche Dateien sind leicht gestaucht (z. B. 3840x2048), zeigen aber die volle Kugel.
    if not 1.8 <= width / height <= 2.2 or width % 2 or height % 2:
        raise ConvertError(f"{width}x{height} ist keine 360-Grad-Mono-Aufnahme. Erwartet wird "
                           "ein Seitenverhaeltnis von etwa 2:1, z. B. 7680x3840.")


def _stage(items, stop: threading.Event, work=None):
    """Laesst einen Arbeitsschritt parallel in einem eigenen Thread laufen."""
    buffer: queue.Queue = queue.Queue(maxsize=2)

    def put(item) -> bool:
        while not stop.is_set():
            try:
                buffer.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def run():
        try:
            for item in items:
                if not put(work(item) if work else item):
                    return
            put(_END)
        except BaseException as error:  # wird im Hauptthread erneut ausgeloest
            put(error)

    threading.Thread(target=run, daemon=True).start()
    while True:
        try:
            item = buffer.get(timeout=0.2)
        except queue.Empty:
            if stop.is_set():
                return
            continue
        if item is _END:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def load_depth_model():
    from vr3d.depth import DepthModel

    status("KI wird geladen (beim ersten Mal mit Download) ...")
    print("Lade KI-Tiefenmodell (beim ersten Mal mit Download) ...", flush=True)
    model = DepthModel(DEPTH_MODEL)
    print(f"KI laeuft auf: {model.device}", flush=True)
    if model.device == "cpu":
        print("ACHTUNG: Keine Grafikkarte gefunden, die Berechnung wird sehr langsam.", flush=True)
    return model


def make_estimator(model, detail: int, smoothing: float, thin_objects: bool):
    from vr3d.depth import DepthEstimator
    from vr3d.people import People, load_detector

    people = None
    if REFINE_PEOPLE:
        try:
            people = People(load_detector(), model)
        except Exception as error:  # z. B. kein Internet beim ersten Start
            print(f"Hinweis: Personen werden nicht extra berechnet ({error})", flush=True)
    return DepthEstimator(model, detail, smoothing, people, thin_objects, ROOM_GEOMETRY)


def load_segmenter(model):
    """Erkennung von Fenstern, Moebeln und Pflanzen; geladen wird sie erst beim ersten Innenraum."""
    loaded = []

    def segment(view):
        if not loaded:
            from vr3d.scene import Segmenter

            status("Raum-Erkennung wird geladen (beim ersten Mal 1.4 GB Download) ...")
            print("Lade Raum-Erkennung (beim ersten Mal 1.4 GB Download) ...", flush=True)
            loaded.append(Segmenter(model.device))
            status("Raum wird vermessen ...")
        return loaded[0](view)
    return segment


def load_inpainter(model):
    """Bild-Ergaenzung, geladen erst wenn sie gebraucht wird. None, wenn das nicht geht."""
    loaded = []

    def get():
        if not loaded:
            from vr3d.inpaint import Inpainter

            try:
                loaded.append(Inpainter(model.device))
            except Exception as error:  # z. B. kein Internet beim ersten Mal
                print(f"Hinweis: Bild-Ergaenzung nicht verfuegbar ({error})", flush=True)
                loaded.append(None)
        return loaded[0]
    return get


def make_renderer(width: int, height: int):
    from vr3d.stereo import StereoRenderer

    return StereoRenderer(
        width, height, ipd_mm=IPD_MM, eye_height=EYE_HEIGHT_M, factor=PARALLAX_FACTOR,
        fade_start=POLE_FADE_START, fade_end=POLE_FADE_END,
        sharpness=SHARPNESS, max_degrees=MAX_PARALLAX_DEG)


def image_depth(source: Path, image, model, keep: bool):
    """Tiefe eines Bilds: (Tiefe, feine Karte oder None). keep: fuer den Editor zwischenspeichern."""
    stat = source.stat()
    key = hashlib.sha1(f"{DEPTH_VERSION}|{source.name}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:20]
    cache = CACHE / f"{key}.pkl"
    if cache.exists():
        try:
            depth, fine = pickle.loads(cache.read_bytes())
            print("Tiefe ist schon berechnet und wird wiederverwendet.", flush=True)
            if fine is None:
                return depth, None
            from vr3d.fine import fill_gaps

            return depth, fill_gaps(fine.astype("float32"))
        except Exception:
            cache.unlink(missing_ok=True)
    status("Tiefenkarte wird berechnet ...")
    estimator = make_estimator(model, IMAGE_DEPTH_DETAIL, 0, THIN_OBJECTS_IMAGE)
    if ROOM_GEOMETRY:
        estimator.segment = load_segmenter(model)
    depth, fine = estimator(image), None
    seen, estimator.segment = estimator.seen, None  # Grafikspeicher freigeben
    if getattr(model, "device", "") == "cuda":
        model.torch.cuda.empty_cache()
    if depth.room and seen and FINE_DEPTH:
        fine = refine_room(source, image, depth, seen)
        if fine is not None:
            import numpy as np
            from vr3d.fine import fill_gaps

            if not np.isfinite(fine).all():
                print("Hinweis: Luecken in der Tiefe aufgefuellt.", flush=True)
            fine = fill_gaps(fine)
    if keep:
        CACHE.mkdir(exist_ok=True)
        cache.write_bytes(pickle.dumps((depth if fine is None else None, None if fine is None else fine.astype("float16"))))
        for old in sorted(CACHE.glob("*.pkl"), key=lambda path: path.stat().st_mtime)[:-5]:
            old.unlink(missing_ok=True)
    return depth, fine


def refine_room(source: Path, image, depth, seen):
    """Feine Tiefenkarte fuer Innenraeume. None, wenn das nicht geht: dann gilt die normale Tiefe."""
    from vr3d.da3 import FineDepth
    from vr3d.fine import fine_depth, flatten
    from vr3d.scene import read_fixes

    fixes = read_fixes(source)
    color = (image >> 8).astype("uint8") if image.dtype == "uint16" else image
    status("Feine Tiefe wird geladen (beim ersten Mal mit Download) ...")
    try:
        model = FineDepth()
        with tqdm(unit="Ansicht", desc="Feine Tiefe") as bar:
            def progress(done, total):
                bar.total = total
                bar.update(done - bar.n)
                status(f"Feine Tiefe: Ansicht {done} von {total}", done / total)
            return fine_depth(model, color, seen, flatten(depth, image.shape[1], image.shape[0]), fixes, progress,
                              depth.front.patches)
    except Cancelled:
        raise
    except Exception as error:
        print(f"Hinweis: Feine Tiefe nicht verfuegbar ({error})", flush=True)
        return None


def convert_image(source: Path, model, codec: str, edit=None) -> Path:
    """Wandelt ein einzelnes 360-Grad-Bild um. JPG bleibt JPG, PNG und TIFF bleiben verlustfrei."""
    import cv2
    import numpy as np
    from vr3d.edits import apply_delta, find_edits, store_edit
    from vr3d.fine import flatten

    image = read_image(source)
    height, width = image.shape[:2]
    check_shape(width, height)
    depth, fine = image_depth(source, image, model, edit is not None)
    shown = fine if fine is not None else flatten(depth, width, height) if edit or find_edits(source) else None
    delta = next((delta for _, delta in find_edits(source) if delta.shape == (height, width)), None)
    if delta is not None:
        print(f"Gespeicherte Korrektur geladen ({int(np.count_nonzero(delta))} Pixel).", flush=True)
    elif find_edits(source):
        print("Gespeicherte Korrektur passt nicht zur Bildgroesse und wird nicht verwendet.", flush=True)
    if edit:
        near, _ = edit(image, shown, source.name, None if delta is None else shown + delta,
                       save=lambda near: store_edit(source, near - shown))
        if near is None:
            raise Cancelled
        delta = near - shown
        store_edit(source, delta)
        print(f"Korrektur gespeichert ({int(np.count_nonzero(delta))} Pixel).", flush=True)
        try:
            from vr3d.learn import collect, count

            if collect(LEARN, source, image, shown, near):
                print(f"Als Lern-Beispiel gespeichert ({count(LEARN)} im Ordner Lernen).", flush=True)
        except Exception as error:  # Lernen darf das Umwandeln nie aufhalten
            print(f"Hinweis: Lern-Beispiel nicht gespeichert ({error})", flush=True)
    status("3D-Bild wird berechnet ...")
    if fine is not None:
        from vr3d.still import render_pair

        near = fine if delta is None else (fine + delta).clip(0)
        stereo = render_pair(image, near, load_inpainter(model)(), IPD_MM, PARALLAX_FACTOR,
                             painted=None if delta is None else delta != 0,
                             progress=lambda done, total: status("3D-Bild wird berechnet ...", done / total))
    else:
        if delta is not None:
            apply_delta(depth, delta, width=width)
        renderer = make_renderer(width, height)
        renderer.inpaint = load_inpainter(model)() if depth.room else None
        stereo = renderer.render(image, depth)
    if codec == "pico" and width > PICO_MAX_IMAGE_WIDTH:
        height, width = round(height * PICO_MAX_IMAGE_WIDTH / width), PICO_MAX_IMAGE_WIDTH
        stereo = cv2.resize(stereo, (width, height * 2), interpolation=cv2.INTER_AREA)
    suffix = source.suffix.lower() if source.suffix.lower() in {".png", ".tif", ".tiff"} else ".jpg"
    target = output_path(source, width, height, False, suffix)
    status("Bild wird gespeichert ...")
    write_image(target, stereo)
    return target


def edit_video(source: Path, info, model, edit) -> None:
    """Tiefe an einer oder mehreren Stellen des Videos von Hand korrigieren (wird gespeichert)."""
    import cv2
    from vr3d.edits import find_edits, store_edit
    from vr3d.fine import flatten

    seconds = 0.0
    while seconds is not None:
        reader = Reader(source, info, 1.0, start=seconds)
        try:
            frame = next(iter(reader), None)
        finally:
            reader.kill()
        if frame is None:
            raise ConvertError(f"Bei Sekunde {seconds:g} konnte kein Bild gelesen werden.")
        status("Tiefenkarte wird berechnet ...")
        depth = make_estimator(model, DEPTH_DETAIL, 0, False)(frame)
        width = min(info.width, 4096)
        size = (width, round(info.height * width / info.width))
        frame, shown = cv2.resize(frame, size, interpolation=cv2.INTER_AREA), flatten(depth, *size)
        earlier = [delta for time, delta in find_edits(source) if time <= seconds and delta.shape == shown.shape]
        near, following = edit(frame, shown, f"{source.name}, Sekunde {seconds:g}",
                               shown + earlier[-1] if earlier else None, info.duration or 1.0,
                               save=lambda near, at=seconds, base=shown: store_edit(source, near - base, at))
        if near is None:
            raise Cancelled
        store_edit(source, near - shown, seconds)
        seconds = following


def convert(source: Path, model, *, codec: str = CODEC, test_seconds: float | None = None,
            on_progress=None, cancel: threading.Event | None = None, edit=None) -> Path:
    """Wandelt ein Video oder Bild um und gibt den Pfad der fertigen Datei zurueck.

    on_progress(fertige_frames, alle_frames, restsekunden) ist fuer das Fenster gedacht.
    edit: oeffnet vor dem Rechnen den Tiefen-Editor (siehe editor.edit).
    """
    from vr3d.edits import MovingEdits, find_edits
    from vr3d.metadata import inject_360_top_bottom

    source = Path(source).resolve()
    info = check_input(source)
    if info is None:
        return convert_image(source, model, codec, edit)
    if info.width != 7680:
        print(f"Hinweis: Das Original hat {info.width}x{info.height}. Es wird nicht hochskaliert, "
              f"das 3D-Video bekommt {info.width}x{info.height * 2}.", flush=True)
    seconds = min(test_seconds, info.duration or test_seconds) if test_seconds else None
    total = max(1, round(seconds * info.fps)) if seconds else info.frames

    needed = total / float(info.fps) * MAX_BITRATE_MBPS / 8 * 1e6
    if shutil.disk_usage(source.parent).free < needed:
        raise ConvertError(f"Zu wenig Speicherplatz: Es werden bis zu {needed / 1e9:.1f} GB benoetigt.")

    # Nur das Pico-Profil verkleinert, und erst das fertige 3D-Bild beim Speichern.
    width, height = info.width, info.height
    if codec == "pico":
        codec = "h265"
        if width > PICO_MAX_WIDTH:
            width, height = PICO_MAX_WIDTH, round(height * PICO_MAX_WIDTH / width / 2) * 2
    if edit:
        edit_video(source, info, model, edit)
    status("Video wird vorbereitet ...")
    encoder = choose_encoder(codec, width, height * 2, info.ten_bit)
    print(f"Encoder: {encoder}, {BITRATE_MBPS} Mbit/s", flush=True)
    target = output_path(source, width, height, bool(seconds))
    partial = target.with_name(f"{target.stem}.unfertig-{os.getpid()}.mp4")

    estimator = make_estimator(model, DEPTH_DETAIL, TEMPORAL_SMOOTHING, THIN_OBJECTS_VIDEO)
    renderer = make_renderer(info.width, info.height)
    edits = find_edits(source)
    if edits:
        print(f"Korrekturen aus dem Editor: {len(edits)}", flush=True)
        estimator.edits = MovingEdits(edits, float(info.fps))

    if REFINE_PEOPLE:
        from vr3d.layers import still_background

        # Ruhige Kamera? Dann ist bekannt, wie es hinter den Personen aussieht.
        renderer.backdrop.prior = still_background(sample_frames(source, info, 9, 60.0))

    stop = threading.Event()
    reader = writer = None
    try:
        reader = Reader(source, info, seconds)
        writer = Writer(partial, info, encoder, BITRATE_MBPS, MAX_BITRATE_MBPS, (width, height * 2))
        # Lesen, KI, Stereo-Berechnung und Schreiben laufen gleichzeitig.
        frames = _stage(reader, stop)
        with_depth = _stage(frames, stop, lambda frame: (frame, estimator(frame)))
        stereo = _stage(with_depth, stop, lambda pair: renderer.render(*pair))
        done = 0
        with tqdm(total=total, unit="Bild", desc=source.name[:30], smoothing=0.1) as bar:
            for image in stereo:
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                writer.write(image)
                done += 1
                bar.update()
                if on_progress:
                    rate = bar.format_dict["rate"] or done / max(bar.format_dict["elapsed"], 1e-3)
                    on_progress(done, total, max(0, total - done) / rate)
        if not done:
            raise ConvertError("Aus dem Video konnte kein Bild gelesen werden.")
        writer.finish()
        inject_360_top_bottom(partial)
        result = probe(partial)
        if (result.width, result.height) != (width, height * 2) or abs(result.frames - done) > 1:
            raise ConvertError("Das fertige Video ist beschaedigt. Bitte erneut starten.")
        partial.rename(target)
        return target
    finally:
        stop.set()
        for process in (reader, writer):
            if process:
                process.kill()
        partial.unlink(missing_ok=True)


def keep_awake(active: bool) -> None:
    """Verhindert unter Windows, dass der PC waehrend der Berechnung einschlaeft."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if active else 0x80000000)


def main() -> int:
    parser = argparse.ArgumentParser(description="360-Grad-Mono-Video in 3D Top-Bottom umwandeln")
    parser.add_argument("videos", nargs="*", type=Path)
    parser.add_argument("--test", type=float, metavar="SEKUNDEN", help="nur den Anfang umwandeln")
    parser.add_argument("--codec", choices=["h264", "h265", "pico"], default=CODEC)
    parser.add_argument("--bearbeiten", action="store_true", help="Tiefenkarte vorher im Editor korrigieren")
    args = parser.parse_args()
    if args.test is not None and args.test <= 0:
        parser.error("--test braucht eine Zahl groesser als 0")
    if not args.videos:
        from gui import run_gui
        run_gui(args.codec)
        return 0

    open_editor = None
    if args.bearbeiten:
        from editor import edit as open_editor
    failed, model = 0, None
    keep_awake(True)
    try:
        for number, video in enumerate(args.videos, 1):
            print(f"\n[{number}/{len(args.videos)}] {video.name}", flush=True)
            try:
                check_input(video)
                model = model or load_depth_model()
                target = convert(video, model, codec=args.codec, test_seconds=args.test, edit=open_editor)
                print(f"Fertig: {target}", flush=True)
            except (KeyboardInterrupt, Cancelled):
                print("\nAbgebrochen.")
                return 1
            except Exception as error:
                failed += 1
                print(f"FEHLER: {error}", flush=True)
    finally:
        keep_awake(False)
    print(f"\n{len(args.videos) - failed} von {len(args.videos)} Dateien erfolgreich.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
