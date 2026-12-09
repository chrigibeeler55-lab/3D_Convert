import numpy as np
from pathlib import Path
from vr3d.learn import collect, count


def test_collect_only_real_corrections(tmp_path):
    image = np.random.randint(0, 255, (400, 800, 3), np.uint8)
    auto = np.full((400, 800), 0.5, np.float32)
    folder = tmp_path / "Lernen"
    assert not collect(folder, Path("a.jpg"), image, auto, auto + 0.001)
    assert count(folder) == 0
    corrected = auto.copy()
    corrected[100:200, 100:300] = 1.0
    assert collect(folder, Path("a.jpg"), image, auto, corrected)
    assert collect(folder, Path("a.jpg"), image, auto, corrected)  # gleiches Bild ersetzt sich
    assert count(folder) == 1
    data = np.load(next(folder.glob("*.npz")))
    assert data["corrected"].shape == (1024, 2048) and data["changed"].any()
