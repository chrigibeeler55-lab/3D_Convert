import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vr3d.paint import DepthPaint, load_edit, save_edit


def make():
    image = np.full((300, 600, 3), 200, np.uint8)
    image[100:140, 280:320] = (40, 120, 40)  # ein Blatt
    return DepthPaint(image, np.full((300, 600), 0.4, np.float32))


def test_nearer_farther_and_no_buildup_within_stroke():
    paint = make()
    paint.begin(300, 50)
    for _ in range(20):
        paint.dab(300, 50, 10, "naeher", 0.5)
    paint.end()
    assert abs(paint.near[50, 300] - 0.605) < 0.001 and paint.near[50, 330] == np.float32(0.4)
    paint.begin(100, 50)
    paint.dab(100, 50, 10, "weiter", 1.0)
    paint.end()
    assert abs(paint.near[50, 100] - 0.2) < 0.001


def test_pipette_color_stays_on_leaf():
    paint = make()
    paint.begin(300, 120)
    paint.dab(300, 120, 45, "farbe", 1.0, target=0.9, same_color=25)
    paint.end()
    assert np.allclose(paint.near[102:138, 282:318], 0.9)
    assert np.allclose(paint.near[80:98, 270:330], 0.4)
    assert abs(paint.pick(300, 120) - 0.9) < 1e-6


def test_undo_redo_eraser_across_seam():
    paint = make()
    paint.begin(598, 150)
    paint.dab(598, 150, 12, "farbe", 1.0, target=1.0)
    paint.end()
    assert paint.near[150, 595] == 1 and paint.near[150, 5] == 1  # ueber die 360-Grad-Naht hinweg
    assert paint.undo() and not paint.changed
    assert paint.redo() and paint.changed and not paint.redo()
    paint.begin(598, 150)
    paint.dab(598, 150, 20, "original", 1.0)
    paint.end()
    assert np.allclose(paint.near, 0.4)


def test_edges_of_image_do_not_crash():
    paint = make()
    for x, y in ((0, 0), (599, 299), (-5, -3), (610, 320)):
        paint.begin(x, y)
        paint.dab(x, y, 30, "naeher", 0.3, same_color=20)
        paint.end()


def test_edit_file_roundtrip(tmp_path):
    paint = make()
    paint.begin(300, 120)
    paint.dab(300, 120, 5, "farbe", 1.0, target=0.9)
    paint.end()
    save_edit(tmp_path / "x.tiefe", paint.delta(), 3.5)
    delta, seconds = load_edit(tmp_path / "x.tiefe")
    assert seconds == 3.5 and np.allclose(delta, paint.delta(), atol=1e-3)


def test_video_edit_follows_motion_and_ignores_passing_person():
    from vr3d.depth import Depth
    from vr3d.edits import MovingEdits
    from vr3d.layers import Front

    h, w = 100, 200
    delta = np.zeros((h, w), np.float32)
    delta[40:60, 90:110] = 0.5
    edits = MovingEdits([(0.0, delta)], 30.0)

    def frame(motion=None, person=None):
        cover = np.zeros((h, w), np.float32)
        if person:
            cover[:, person[0]:person[1]] = 1
        return Depth(np.full((h, w), 0.2, np.float32), motion, None, cover if person else None,
                     Front(cover if person else None, np.full((h, w), 0.6, np.float32) if person else None))

    first = frame()
    edits(first)
    assert abs(first.near[50, 100] - 0.7) < 1e-6
    move = np.zeros((h, w, 2), np.float32)  # Person laeuft davor durch, Kamera steht still
    move[:, 95:105] = (4, 0)
    second = frame(move, (95, 105))
    edits(second)
    assert abs(second.near[50, 100] - 0.7) < 0.01 and abs(second.front.near[50, 100] - 0.6) < 1e-6
    third = frame(np.full((h, w, 2), (-10.0, 0.0), np.float32))  # Kameraschwenk um 10 Pixel
    edits(third)
    assert abs(third.near[50, 115] - 0.7) < 0.01 and abs(third.near[50, 95] - 0.2) < 0.01
    edits.cut()
    fourth = frame()
    edits(fourth)
    assert np.allclose(fourth.near, 0.2)


def test_editor_in_image_and_video_conversion(tmp_path, monkeypatch):
    import subprocess

    import convert_3d
    from vr3d.image import read_image, write_image
    from vr3d.video import find_tool

    monkeypatch.setattr(convert_3d, "REFINE_PEOPLE", False)
    monkeypatch.setattr(convert_3d, "ROOM_GEOMETRY", False)
    monkeypatch.setattr(convert_3d, "THIN_OBJECTS_IMAGE", False)
    monkeypatch.setattr(convert_3d, "IMAGE_DEPTH_DETAIL", 140)
    monkeypatch.setattr(convert_3d, "DEPTH_DETAIL", 140)
    monkeypatch.setattr(convert_3d, "CACHE", tmp_path / "cache")

    def model(view):
        return np.ones(view.shape[:2], np.float32)

    calls = []

    def editor(image, near, title, start=None, duration=0.0, save=None):
        calls.append((title, start is not None))
        assert image.shape[:2] == near.shape
        result = (near if start is None else start).copy()
        result[100:140, 200:260] += 0.5
        return result, 0.2 if duration and len(calls) == 3 else None

    picture = tmp_path / "bild.png"
    noise = np.random.default_rng(0).integers(0, 255, (256, 512, 3), np.uint8)
    write_image(picture, noise)
    first = read_image(convert_3d.convert(picture, model, edit=editor))
    again = read_image(convert_3d.convert(picture, model))  # ohne Editor: gespeicherte Korrektur gilt
    assert np.array_equal(first, again) and (tmp_path / "bild.png_tiefe.npz").exists()
    convert_3d.convert(picture, model, edit=editor)
    assert calls[1][1]  # zweites Mal: Korrektur ist im Editor schon da

    clip = tmp_path / "clip.mp4"
    subprocess.run([find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=512x256:r=10:d=0.5",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    assert convert_3d.convert(clip, model, edit=editor).exists()
    assert len(calls) == 4 and (tmp_path / "clip.mp4_tiefe_0.2s.npz").exists()


def test_small_pens_are_pixel_exact():
    for size, pixels in ((1, 1), (2, 4), (3, 9)):
        for x, y in ((300.1, 50.9), (300.5, 50.5), (299.99, 50.01)):
            paint = make()
            paint.begin(x, y)
            paint.dab(x, y, size / 2, "farbe", 1.0, target=1.0)
            paint.end()
            count = int((paint.near == 1).sum())
            assert (count == pixels) if size < 3 else 5 <= count <= pixels
    paint = make()
    paint.begin(300.7, 50.2)
    paint.dab(300.7, 50.2, 0.5, "farbe", 1.0, target=1.0)
    assert paint.near[50, 300] == 1


def test_single_painted_pixel_survives_rendering():
    from vr3d.still import render_pair

    image = np.full((200, 400, 3), 220, np.uint8)
    image[100, 200] = 0
    near, painted = np.full((200, 400), 0.1, np.float32), np.zeros((200, 400), bool)
    near[100, 200], painted[100, 200] = 4.0, True
    right = render_pair(image, near, painted=painted)[200:]
    dark = np.flatnonzero(right[100, :, 0] < 180)
    assert len(dark) and dark.min() < 198  # der Pixel ist mitgewandert


def test_heal_removes_steps_inside_surfaces_but_keeps_object_edges():
    from vr3d.fine import find_shifts, heal

    h, w = 1000, 2000
    frame, near = np.full((h, w, 3), 150, np.uint8), np.full((h, w), 0.6, np.float32)
    near[:400] = 0.75                      # Stufe mitten in einer glatten Wand: Fehler
    frame[450:600, 900:1000] = 30          # dunkles Objekt: echte Kante
    near[450:600, 900:1000] = 1.1
    assert find_shifts(frame, near)[0][395:405].any()
    healed = heal(frame, near)
    assert not find_shifts(frame, healed)[0].any()
    assert np.abs(np.diff(healed[380:420, 100])).max() < 0.05
    np.testing.assert_allclose(healed[460:590, 910:990], 1.1)
    np.testing.assert_allclose(healed[460:590, 850:890], 0.6)


def test_repair_restores_circled_area_from_its_surroundings():
    from vr3d.repair import repair

    h, w = 500, 1000
    image, near = np.full((h, w, 3), 200, np.uint8), np.full((h, w), 0.3, np.float32)
    image[:, 400:] = 60                       # links helle Wand, rechts dunkler Schrank davor
    near[:, 400:] = 0.8
    broken = near.copy()
    broken[220:280, 380:430] = 1.5
    angle = np.linspace(0, 2 * np.pi, 40)
    circle = np.c_[403 + 60 * np.cos(angle), 250 + 60 * np.sin(angle)]
    rows, cols, mask, results = repair(image, broken, circle)
    names = [name for name, _ in results]
    assert names == ["Umgebung", "Glatt"]     # ohne Modell keine KI-Variante
    wanted = near[np.ix_(rows, cols)]
    assert np.abs(results[0][1] - wanted).max(axis=0)[mask.any(axis=0)].mean() < 0.02
    paint = DepthPaint(image, broken)
    paint.replace(rows, cols, mask, results[0][1])
    assert np.abs(paint.near - near).mean() < 1e-3
    assert paint.undo() and np.array_equal(paint.near, broken)
    # Kreis ueber die Bildnaht, zu kleiner und zu grosser Kreis
    rows, cols, mask, results = repair(image, near, np.c_[40 * np.cos(angle), 250 + 40 * np.sin(angle)])
    assert {0, w - 1} <= set(cols)
    assert repair(image, near, [(5, 5), (6, 6)]) is None
    with pytest.raises(ValueError):
        repair(image, near, np.c_[500 + 450 * np.cos(angle), 250 + 100 * np.sin(angle)])


def test_repair_with_model_keeps_objects_inside_the_circle():
    from vr3d.repair import repair

    h, w = 1000, 2000
    image = np.full((h, w, 3), 190, np.uint8)
    cv2.circle(image, (1000, 500), 30, (30, 30, 30), -1)
    near = np.full((h, w), 0.5, np.float32)   # runde Wand, im Kreis fehlt die Kugel davor
    angle = np.linspace(0, 2 * np.pi, 40)

    def model(view):                          # Entfernung ohne festen Massstab
        xx = np.arange(view.shape[1])[None]
        wall = 2 / np.hypot((xx - 378) / 378 * np.tan(np.radians(12)), 1)
        return np.where(view.mean(axis=2) < 110, 1.0, wall).astype(np.float32) * 3

    rows, cols, mask, results = repair(image, near, np.c_[1000 + 60 * np.cos(angle), 500 + 60 * np.sin(angle)], model)
    assert results[0][0] == "KI 1"
    value = np.where(mask, results[0][1], 0.5)
    middle = value[len(rows) // 2, len(cols) // 2]
    assert middle > 0.8 and abs(value[5, 5] - 0.5) < 0.02


def test_repair_changes_only_the_wrong_object_and_stops_at_its_edges():
    """Wie beim Storen: Die Stoffbahn ist ausserhalb des Kreises richtig und wird im Kreis fortgesetzt.
    Die Baeume dahinter (weit weg) und ihre Farbkante bleiben unveraendert."""
    from vr3d.repair import repair

    h, w = 1000, 2000
    image = np.full((h, w, 3), 60, np.uint8)            # dunkle Baeume
    image[:, :, 1] = 90
    image[300:520] = (215, 220, 225)                    # helle Stoffbahn quer durchs Bild
    near = np.full((h, w), 0.05, np.float32)            # Baeume: weit weg
    near[300:520] = 0.3
    broken = near.copy()
    broken[420:520, 950:1100] = 0.05                    # unterer Teil fehlt, wirkt wie Aussicht
    angle = np.linspace(0, 2 * np.pi, 60)
    circle = np.c_[1025 + 160 * np.cos(angle), 470 + 120 * np.sin(angle)]

    def classes(view):                                  # Erkennung: Stoff = Decke (5), Rest = Baum (4)
        return np.where(view.mean(axis=2) > 150, 5, 4).astype(np.int16)

    rows, cols, mask, results = repair(image, broken, circle, classes=classes)
    fixed = dict(results)["Umgebung"]
    wanted = near[np.ix_(rows, cols)]
    cloth = (wanted > 0.2) & mask
    trees = cv2.erode(((wanted < 0.1) & mask).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # ohne Kantenpixel
    assert np.abs(fixed[cloth] - 0.3).mean() < 0.02
    assert np.abs(fixed[trees] - 0.05).max() < 0.01      # Baeume wie vorher (weniger als ein Pixel Versatz)


def test_rough_stroke_snaps_to_the_object_edges():
    """Grob gemalt: Der ganze Gegenstand wird geaendert, auch wo der Strich nicht hinkam, der Hintergrund nicht."""
    h, w = 400, 800
    image = np.zeros((h, w, 3), np.uint8)
    image[:] = (40, 120, 60)                                 # Hintergrund mit Struktur
    image[::7] = (60, 140, 80)
    image[150:250, 300:500] = (210, 215, 220)                # heller Gegenstand
    near = np.full((h, w), 0.2, np.float32)
    paint = DepthPaint(image, near)
    paint.begin(330, 200)
    for x in range(330, 471, 4):                             # Strich nur durch die Mitte, rechts ueber die Kante
        paint.dab(x, 200 + (x % 30) - 15, 24, "farbe", 1.0, 0.6)
    for x in range(470, 530, 4):
        paint.dab(x, 200, 24, "farbe", 1.0, 0.6)
    paint.snap()
    paint.end()
    inside = paint.near[155:245, 305:495]
    assert (np.abs(inside - 0.6) < 0.02).mean() > 0.97      # bis zur Kante aufgefuellt
    assert np.abs(paint.near[150:250, 510:600] - 0.2).max() < 0.02  # Uebermaltes zurueckgenommen
    assert np.abs(paint.near[:140] - 0.2).max() < 0.02
    assert paint.undo() and np.array_equal(paint.near, near)


def test_anaglyph_puts_left_eye_into_the_right_colour():
    from vr3d.still import anaglyph

    left = np.full((4, 4, 3), (10, 20, 200), np.uint8)
    right = np.full((4, 4, 3), (50, 60, 70), np.uint8)
    red = anaglyph(left, right, "rot-cyan")
    assert red[0, 0, 2] == cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)[0, 0] and tuple(red[0, 0, :2]) == (50, 60)
    green = anaglyph(left, right, "gruen-magenta")
    assert green[0, 0, 1] == red[0, 0, 2] and (green[0, 0, 0], green[0, 0, 2]) == (50, 70)
