"""Tests ohne KI-Download: python -m pytest tests"""
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import convert_3d
from vr3d import details

convert_3d.THIN_OBJECTS_IMAGE = False
convert_3d.REFINE_PEOPLE = False  # Tests ohne Download
from vr3d.depth import Depth, DepthEstimator, PanoramaViews
from vr3d.inpaint import behind_edges
from vr3d.image import read_image, write_image
from vr3d.layers import Front, cut_out
from vr3d.people import People
from vr3d.stereo import StereoRenderer, _render_eye
from vr3d.video import ConvertError, _frame_rate, find_tool


def eyes(img, shift):
    left, right = np.empty_like(img), np.empty_like(img)
    _render_eye(img, shift.astype(np.float32), left, False, 255.0)
    _render_eye(img, shift.astype(np.float32), right, True, 255.0)
    return left, right


def noise(h=8, w=400):
    return np.random.default_rng(1).integers(0, 120, (h, w, 3), np.uint8)


def test_zero_parallax_keeps_original():
    img = noise()
    left, right = eyes(img, np.zeros(img.shape[:2]))
    assert (left == img).all() and (right == img).all()


@pytest.mark.parametrize("x", [100, 390])  # 390: Objekt liegt auf der 360-Grad-Naht
def test_near_object_moves_and_gap_is_background(x):
    img, shift = noise(), np.zeros((8, 400))
    columns = np.arange(x, x + 30) % 400
    img[:, columns], shift[:, columns] = 255, 10
    left, right = eyes(img, shift)
    # Linkes Auge sieht Nahes weiter rechts, rechtes Auge weiter links.
    for eye, offset in ((left, 10), (right, -10)):
        white = (eye == 255).all(axis=(0, 2))
        assert set(np.flatnonzero(white)) == set((columns + offset) % 400)  # kein Geisterbild


def test_whole_ring_shift_wraps():
    img = noise()
    left, right = eyes(img, np.full((8, 400), 7.0))
    assert (left == np.roll(img, 7, 1)).all() and (right == np.roll(img, -7, 1)).all()


def test_views_give_vertical_objects_constant_depth_without_seam():
    """Synthetischer Boden + Saeulen, jede Ansicht mit eigenem Massstab wie bei der KI."""
    views = PanoramaViews(224)
    height = 1.5

    def depth_seen_by(k):
        lon = views.centers[k] + views.side[None]
        ground = np.tan(np.maximum(-views.latitude, 0)) / height
        pillar = np.where(np.cos(lon * 5) > 0.8, 0.25, 0.0) * (views.latitude < 0.6)
        return (np.maximum(ground, pillar) / np.cos(views.side) * (0.7 + 0.1 * k)).astype(np.float32)

    merged = views.merge([depth_seen_by(k) for k in range(views.COUNT)])
    row = lambda degrees: int((90 - degrees) / 180 * views.height)
    columns = [round((math.radians(a) + math.pi) / (2 * math.pi) * views.width) % views.width
               for a in range(-180, 180, 72)] + [round((a + 180) / 360 * views.width) for a in (0, 72, 144)]
    inside = [c for c in columns if math.cos(5 * ((c + 0.5) / views.width * 2 * math.pi - math.pi)) > 0.9]
    for c in inside:
        assert merged[row(25), c] == pytest.approx(merged[row(-5), c], rel=0.03)  # oben = unten
    floor = merged[row(-35)]
    assert floor.std() / floor.mean() < 0.05 and abs(floor[0] - floor[-1]) / floor.mean() < 0.02


def test_ground_is_flat_and_at_eye_height():
    """Boden mit Massstab und Versatz der KI plus Hindernisse: geeicht muss tan(w) herauskommen."""
    estimator = DepthEstimator(None, 224, 0)
    h, w = estimator.views.height, estimator.views.width
    angle = (np.arange(h) + 0.5) / h * math.pi - math.pi / 2
    raw = np.repeat(np.where(angle > 0, 5 * np.tan(np.clip(angle, 0, 1.3)) + 0.2, 0)[:, None], w, axis=1)
    raw[h // 2 - 20:h * 2 // 3, :w // 5] = 4.0
    near = estimator._normalize(raw.astype(np.float32))
    for degrees in (10, 15, 30, 44):
        row = int((90 + degrees) / 180 * h)
        assert near[row, w // 2] == pytest.approx(math.tan(angle[row]), rel=0.05)
    assert near[h // 4, 0] == 0


def test_poles_untouched():
    img = np.random.default_rng(2).integers(0, 255, (256, 512, 3), np.uint8)
    renderer = StereoRenderer(512, 256, ipd_mm=64, eye_height=0.3, factor=1, fade_start=50,
                              fade_end=80)
    out = renderer.render(img, Depth(np.ones((64, 128), np.float32)))
    for rows in (slice(0, 14), slice(-14, None)):
        assert (out[:256][rows] == img[rows]).all() and (out[256:][rows] == img[rows]).all()
    assert (out[128] != img[128]).any()


def fake_model(bgr):
    """Heller = naeher, plus Flackern zwischen den Frames."""
    fake_model.calls += 1
    flicker = np.random.default_rng(fake_model.calls).normal(0, 12, (bgr.shape[0] // 14, bgr.shape[1] // 14))
    return bgr.mean(axis=2) + np.kron(flicker, np.ones((14, 14)))


def test_smoothing_reduces_flicker():
    frame = np.tile(np.linspace(0, 255, 256, dtype=np.uint8)[:, None, None], (1, 512, 3))

    def flicker(smoothing):
        fake_model.calls = 0
        estimator = DepthEstimator(fake_model, 224, smoothing)
        maps = [estimator(frame).near for _ in range(12)]
        return np.mean([np.abs(a - b).mean() for a, b in zip(maps[4:], maps[5:])])

    assert flicker(0.6) < 0.6 * flicker(0.0)


@pytest.mark.parametrize("codec, pix_fmt, expected", [
    ("h264", "yuv420p", ("h264", "yuv420p")),
    ("h264", "yuv420p10le", ("h264", "yuv420p")),
    ("h265", "yuv420p10le", ("hevc", "yuv420p10le")),
])
def test_full_conversion(tmp_path, codec, pix_fmt, expected):
    source = tmp_path / "Mein Vidéo (1).mp4"
    subprocess.run([find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1024x512:r=30000/1001",
                    "-f", "lavfi", "-i", "sine", "-t", "1", "-c:v", "libx265", "-x265-params", "log-level=error",
                    "-pix_fmt", pix_fmt, "-c:a", "aac", str(source)], check=True)
    fake_model.calls, progress = 0, []
    target = convert_3d.convert(source, fake_model, codec=codec, on_progress=lambda *p: progress.append(p))
    assert target.name == "Mein Vidéo (1)_3D_TB_1024x1024.mp4"
    assert progress[-1][0] == progress[-1][1]
    data = json.loads(subprocess.check_output(
        [find_tool("ffprobe"), "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(target)]))
    [video] = data["streams"]  # genau eine Spur: kein Ton
    assert (video["width"], video["height"]) == (1024, 1024)
    assert (video["codec_name"], video["pix_fmt"]) == expected
    assert video["nb_read_frames"] == "30" and video["r_frame_rate"] == "30000/1001"
    side = {k: v for entry in video["side_data_list"] for k, v in entry.items()}
    assert side["projection"] == "equirectangular" and side["type"] == "top and bottom"
    assert len(list(tmp_path.iterdir())) == 2  # keine Reste


@pytest.mark.parametrize("suffix, dtype", [(".jpg", np.uint8), (".png", np.uint16)])
def test_image(tmp_path, monkeypatch, suffix, dtype):
    monkeypatch.setattr(convert_3d, "IMAGE_DEPTH_DETAIL", 224)
    source = tmp_path / f"Küche 1{suffix}"
    write_image(source, np.full((512, 1024, 3), np.iinfo(dtype).max // 2, dtype))
    fake_model.calls = 0
    target = convert_3d.convert(source, fake_model)
    assert target.name == f"Küche 1_3D_TB_1024x1024{suffix}"
    result = read_image(target)
    assert result.shape == (1024, 1024, 3) and result.dtype == dtype


def test_pico_profile_limits_size(tmp_path, monkeypatch):
    monkeypatch.setattr(convert_3d, "PICO_MAX_WIDTH", 768)
    source = tmp_path / "a.mp4"
    subprocess.run([find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1024x512:r=30",
                    "-t", "0.1", str(source)], check=True)
    fake_model.calls = 0
    assert convert_3d.convert(source, fake_model, codec="pico").name == "a_3D_TB_768x768.mp4"


def test_person_gets_head_back_and_poster_is_ignored():
    """Panorama-Tiefe ohne Kopf, herangezoomte Tiefe mit Kopf; die Person steht auf der Naht."""
    near = np.full((1000, 2000), 0.05, np.float32)
    near[480:580, np.arange(-10, 10)] = 0.2              # Koerper, Kopf (450-480) fehlt
    box = np.array([-2.7, 81.0, 5.4, 23.4])

    def zoomed(crop):
        assert crop.shape == (420, 336, 3)
        depth = np.full((420, 336), 1.0, np.float32)
        depth[55:365, 130:206] = 3.0
        return depth

    people = People(lambda frame: [(box, 0.9)], zoomed)
    behind, value, cover, zone, fade = people(np.zeros((1000, 2000, 3), np.uint8), near)
    assert value[465, 0] == pytest.approx(0.2, abs=0.01) and cover[465, -2] > 0.9 and fade[465, 0] == 1
    assert behind[500, 0] == pytest.approx(0.05, abs=0.01)    # der Hintergrund behaelt seine Tiefe
    assert cover[465, 60] == 0

    flat = np.full_like(near, 0.05)
    people = People(lambda frame: [(box, 0.9)], zoomed)
    result = people(np.zeros((1000, 2000, 3), np.uint8), flat)
    assert (result[0] == flat).all() and result[2].max() == 0


def test_layer_moves_without_dragging_background():
    """Rote Person vor gestreifter Wand: nur Rot wandert, die Streifen bleiben exakt stehen."""
    h, w = 256, 512
    wall = np.zeros((h, w, 3), np.uint8)
    wall[:, ::8] = wall[:, 1::8] = 200
    frame = wall.copy()
    frame[100:160, 200:240] = (0, 0, 255)
    cover = np.zeros((h, w), np.float32)
    cover[99:161, 198:242] = 1                        # grober Umriss, 1 bis 2 Pixel zu gross
    near = np.zeros((h, w), np.float32)
    renderer = StereoRenderer(w, h, ipd_mm=64, eye_height=0.3, factor=1, fade_start=60, fade_end=80)
    front = Front(cover, np.full_like(near, 0.6), np.ones_like(near))
    renderer.backdrop.prior = (wall.copy(), np.ones((h, w), bool))
    left = renderer.render(frame, Depth(near, front=front))[:h]
    red = (left[130, :, 2] > 150) & (left[130, :, 0] < 60)
    assert 38 <= red.sum() <= 43 and 203 <= np.flatnonzero(red)[0] <= 206
    outside = np.r_[0:202, 250:w]
    wrong = outside[(left[130, outside] != wall[130, outside]).any(axis=1)]
    assert not len(wrong), wrong


def test_hanging_lamp_rod_bar_and_hairline_wire():
    """Raum mit Decke und Rueckwand. Die Lampe fehlt im Panorama; der Zoom sieht nur die
    Stange und einen Teil des Balkens, das Seil (1 Pixel) gar nicht."""
    h, w = 1000, 2000
    lat = (0.5 - (np.arange(h) + 0.5) / h) * math.pi
    wall = np.maximum(np.maximum(0.08, 0.4 * np.tan(np.clip(lat, 0, 1.3))), np.tan(np.clip(-lat, 0, 1.3)))
    near = np.repeat(wall[:, None], w, axis=1).astype(np.float32)
    attach = int(np.argmin(np.abs(lat - math.atan(0.15 / 0.4))))
    frame = np.full((2 * h, 2 * w, 3), 200, np.uint8)
    frame[2 * attach:980, 2000:2010] = 20    # Stange
    frame[2 * attach:980, 2201] = 185        # Seil, kaum sichtbar
    frame[980:992, 1900:2210] = 255          # Balken
    truth = near.copy()
    truth[attach:490, 1000:1005] = truth[490:496, 955:1060] = 0.15
    tiles = iter(list(details._tiles()))

    def zoomed(crop):
        lon, latitude, scale = details._rays(*next(tiles))
        return details._sample(truth, lon, latitude) / scale * 7

    result, patches = details.add_thin_objects(zoomed, frame, near)
    assert (result[:, 1200:] == near[:, 1200:]).all()
    alpha, shift, _ = cut_out(Front(patches=patches), frame, lambda near: near)
    rows = slice(2 * attach + 10, 970)
    assert alpha[rows, 2000:2010].min() > 0.9 and alpha[rows, 1995:1999].max() == 0     # Stange, ohne Rand
    assert alpha[rows, 2201].min() > 0.9 and alpha[rows, 2199].max() == 0               # Seil, 1 Pixel breit
    assert alpha[982:990, 1902:2208].min() > 0.9 and alpha[995:, :].max() == 0          # Balken, ganze Laenge
    for area in (shift[rows, 2000:2010], shift[rows, 2201], shift[985, 1902:2208]):
        assert area == pytest.approx(0.15, abs=0.01)


def test_frame_rate_prefers_clean_nominal_value():
    assert _frame_rate("25688000/857123", "30000/1001") == Fraction(30000, 1001)
    assert _frame_rate("24/1", "90000/1") == 24
    assert _frame_rate("0/0", "25/1") == 25


def test_output_name_and_bad_input(tmp_path):
    source = tmp_path / "a.mp4"
    assert convert_3d.output_path(source, 7680, 3840, False).name == "a_3D_TB_8K.mp4"
    (tmp_path / "a_3D_TB_8K.mp4").touch()
    assert convert_3d.output_path(source, 7680, 3840, False).name == "a_3D_TB_8K_2.mp4"
    with pytest.raises(ConvertError, match="Insta360 Studio"):
        convert_3d.check_input(tmp_path / "x.insv")


def _box_room(views, gains=(1, 1.2, 0.9, 1.1, 1, 0.8), missing=0.2, wall=0.6):
    """KI-Ausgabe fuer ein Zimmer: Waende bei Naehe 0.6, Decke 1.3-mal so nah wie der Boden."""
    lat = views.latitude
    near = np.maximum(wall, np.where(lat < 0, np.tan(-lat), 1.3 * np.tan(lat)))
    return [((near / np.cos(views.side) - missing) * g * 5).astype(np.float32) for g in gains]


def test_room_is_calibrated_by_its_floor():
    from vr3d import room

    views = PanoramaViews(350)
    layers = views.layers(_box_room(views))
    fit = room.calibrate(views, layers, *views._match(layers))
    n = views.COUNT
    near = sum((a * g + o * c) * w for a, g, o, c, w
               in zip(layers, fit[:n], fit[n:], views.cosines, views.weights)).astype(np.float32)
    assert fit[n:].mean() > 0.1
    horizon = near[views.height // 2 - 5]
    assert np.all(np.abs(horizon - 0.6) < 0.05)
    assert abs(room.find_ceiling(near) - 1.3) < 0.08
    flat = room.extend_down(room.flatten(near, 1.3))
    for degrees in (40, 60, 75):
        row = int((90 + degrees) / 180 * views.height)
        assert np.allclose(flat[row], math.tan(-room.latitudes(views.height)[row, 0]), rtol=0.05)


def test_segmented_floor_calibrates_room():
    from vr3d import room

    views = PanoramaViews(350)
    layers = views.layers(_box_room(views, wall=0.3))
    lat = room.latitudes(views.height)
    floor = np.repeat((np.tan(-lat) > 0.31).astype(np.float32), views.width, axis=1)
    ceiling = np.repeat((1.3 * np.tan(lat) > 0.31).astype(np.float32), views.width, axis=1)
    fit = room.calibrate_seen(views, layers, *views._match(layers), floor, ceiling)
    n = views.COUNT
    near = sum((a * g + o * c) * w for a, g, o, c, w
               in zip(layers, fit[:n], fit[n:], views.cosines, views.weights))
    assert np.all(np.abs(near[views.height // 2 - 5] - 0.3) < 0.05)


def test_leaves_are_cut_out_individually():
    from vr3d.scene import cut_leaves

    color = np.full((200, 200, 3), 215, np.uint8)
    leaves = np.zeros((200, 200), np.uint8)
    for x, y in ((70, 60), (100, 55), (130, 65), (85, 95), (115, 100), (100, 135)):
        cv2.ellipse(leaves, (x, y), (12, 5), 40, 0, 360, 1, -1)
    color[leaves > 0] = (40, 90, 50)
    chance = cv2.GaussianBlur(cv2.dilate(leaves.astype(np.float32), np.ones((15, 15))), (0, 0), 4)
    alpha = cut_leaves(color, chance, 22)
    assert alpha[leaves > 0].mean() > 0.85
    assert alpha[cv2.dilate(leaves, np.ones((5, 5), np.uint8)) == 0].mean() < 0.02


def test_inpainting_covers_whole_gap_without_displacing():
    img = np.tile(np.arange(400, dtype=np.uint8)[None, :, None] % 200, (4, 1, 3))
    shift = np.zeros((4, 400), np.float32)
    shift[:, 150:200] = 12
    depth, out = np.empty((4, 400), np.float32), np.empty_like(img)
    _render_eye(img, shift, out, False, 255.0, depth, False)
    hole, hide = behind_edges(depth)
    assert 12 <= hole[1].sum() <= 13 and hole[1, 151:161].all()
    assert np.array_equal(out[1, 100:150], img[1, 100:150])
    assert hide[1, 163:165].all()


def test_user_fixes_are_read_and_applied(tmp_path):
    from vr3d.scene import _twigs, read_fixes

    picture = tmp_path / "Küche.png"
    assert read_fixes(picture) == []
    fix = {"art": "aeste", "meter": 6.4, "ecken": [[10, 10], [40, 10], [40, 60], [10, 60]]}
    (tmp_path / "Küche_korrektur.json").write_text(json.dumps([fix]), encoding="utf-8")
    assert read_fixes(picture) == [fix]
    frame = np.full((200, 400, 3), 215, np.uint8)
    frame[60:64, 60:140] = (90, 120, 190)
    patch = _twigs(frame, fix)
    assert (patch.x, patch.y) == (40, 20) and abs(patch.near[0, 0] - 0.25) < 0.001
    assert patch.alpha[41:43, 30:90].min() > 0.8 and patch.alpha[70:].max() == 0


def test_floor_lamp_is_upright():
    from vr3d.scene import _upright_lamps

    lamps, depth = np.zeros((400, 800), np.float32), np.full((400, 800), 0.1, np.float32)
    lamps[160:260, 300:330] = 1
    depth[160:260, 300:330] = np.linspace(0.45, 0.35, 100)[:, None]
    depth[230:260, 300:330] = 0.35
    result = _upright_lamps(lamps, depth)
    assert np.all(np.abs(result[165:255, 305:325] - 0.35) < 0.015)
    assert np.array_equal(result[:, :290], depth[:, :290])
