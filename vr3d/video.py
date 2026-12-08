"""Videos lesen und schreiben ueber FFmpeg-Pipes (keine Zwischenbilder auf der Platte)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

# Ohne das blitzt unter Windows fuer jeden FFmpeg-Aufruf ein schwarzes Fenster auf
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ConvertError(RuntimeError):
    """Fehler mit einer Meldung, die der Benutzer direkt verstehen soll."""


def find_tool(name: str) -> str:
    """Sucht ffmpeg/ffprobe im PATH und an den ueblichen Installationsorten."""
    found = shutil.which(name)
    if found:
        return found
    root = Path(__file__).resolve().parent.parent
    places = [root, root / "ffmpeg" / "bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    if os.environ.get("LOCALAPPDATA"):
        winget = Path(os.environ["LOCALAPPDATA"]) / "Microsoft/WinGet"
        places += [winget / "Links", *winget.glob("Packages/Gyan.FFmpeg*/*/bin")]
    for place in places:
        for candidate in (place / name, place / f"{name}.exe"):
            if candidate.is_file():
                return str(candidate)
    raise ConvertError(f"{name} wurde nicht gefunden. Bitte zuerst das Installations-Skript starten.")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    duration: float
    ten_bit: bool
    matrix: str
    primaries: str
    transfer: str
    full_range: bool

    @property
    def frames(self) -> int:
        return max(1, round(self.duration * self.fps))


def _frame_rate(average: str | None, nominal: str | None) -> Fraction:
    """Nimmt die saubere Nennrate (z. B. 30000/1001), wenn sie zum Durchschnitt passt."""
    def parse(text):
        top, _, bottom = (text or "0/0").partition("/")
        return Fraction(int(top), int(bottom)) if int(bottom or 0) and int(top) else None

    average, nominal = parse(average), parse(nominal)
    if average and nominal and abs(nominal / average - 1) > 0.005:
        return average
    return nominal or average or Fraction(30)


def probe(path: Path) -> VideoInfo:
    result = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_HIDDEN)
    if result.returncode:
        raise ConvertError(f"Datei ist nicht lesbar: {result.stderr.strip()[-300:]}")
    data = json.loads(result.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ConvertError("Die Datei enthaelt kein Video.")
    fps = _frame_rate(video.get("avg_frame_rate"), video.get("r_frame_rate"))
    pix_fmt = video.get("pix_fmt", "yuv420p")

    def color(key: str) -> str:
        value = video.get(key, "unknown")
        return "bt709" if value in ("unknown", "unspecified", "reserved") else value

    return VideoInfo(
        width=video["width"], height=video["height"], fps=fps,
        duration=float(video.get("duration") or data["format"].get("duration") or 0),
        ten_bit="10" in pix_fmt or "12" in pix_fmt,
        matrix=color("color_space"), primaries=color("color_primaries"),
        transfer=color("color_transfer"),
        full_range=video.get("color_range") == "pc" or pix_fmt.startswith("yuvj"))


def _scale_matrix(info: VideoInfo) -> str:
    """Name der Farbmatrix in der Schreibweise des FFmpeg-Filters 'scale'."""
    return {"bt2020nc": "bt2020", "bt2020c": "bt2020"}.get(info.matrix, info.matrix)


# Nur Farbumrechnung mit hoher Genauigkeit, die Bildgroesse bleibt unveraendert.
_FLAGS = "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"


class _Process:
    """FFmpeg-Prozess; Fehlermeldungen landen in einer Datei, damit nichts blockiert."""

    def __init__(self, args: list[str], **pipes):
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(args, stderr=self.log, creationflags=_HIDDEN, **pipes)

    def error_text(self) -> str:
        self.log.seek(0)
        return self.log.read().decode("utf-8", "replace").strip()[-1500:]

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


def sample_frames(path: Path, info: VideoInfo, count: int, within: float) -> list[np.ndarray]:
    """Einzelbilder, gleichmaessig verteilt ueber die ersten Sekunden des Videos."""
    frames = []
    for k in range(count):
        reader = Reader(path, info, 1.0, start=min(info.duration, within) * (k + 0.5) / count)
        try:
            frame = next(iter(reader), None)
        finally:
            reader.kill()
        if frame is not None:
            frames.append(frame)
    return frames


class Reader(_Process):
    def __init__(self, path: Path, info: VideoInfo, seconds: float | None, start: float = 0.0):
        self.shape = (info.height, info.width, 3)
        self.dtype = np.uint16 if info.ten_bit else np.uint8
        limit = ["-t", str(seconds)] if seconds else []
        source_range = "pc" if info.full_range else "tv"
        super().__init__(
            [find_tool("ffmpeg"), "-v", "error", "-nostdin", "-noautorotate",
             *(["-ss", f"{start:.3f}"] if start else []), "-i", str(path),
             "-map", "0:v:0", *limit,
             "-vf", f"scale=in_color_matrix={_scale_matrix(info)}:in_range={source_range}:out_range=pc:{_FLAGS}",
             "-fps_mode", "cfr", "-r", str(info.fps),
             "-f", "rawvideo", "-pix_fmt", "bgr48le" if info.ten_bit else "bgr24", "-"],
            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)

    def __iter__(self):
        while True:
            frame = np.empty(self.shape, self.dtype)
            view, filled = memoryview(frame).cast("B"), 0
            while filled < len(view):
                count = self.proc.stdout.readinto(view[filled:])
                if not count:
                    break
                filled += count
            if filled < len(view):
                break
            yield frame
        if self.proc.wait():
            raise ConvertError(f"FFmpeg konnte das Video nicht lesen:\n{self.error_text()}")


# Reihenfolge = Vorliebe: NVIDIA, Apple, Intel, AMD, zuletzt CPU (laeuft ueberall).
ENCODERS = {
    "h264": {
        "h264_nvenc": ["-preset", "p5", "-tune", "hq", "-rc", "vbr"],
        "h264_videotoolbox": [],
        "h264_qsv": ["-preset", "slow"],
        "h264_amf": ["-quality", "quality", "-rc", "vbr_peak"],
        # Wenig Vorausschau: Jedes Bild belegt rund 90 MB Arbeitsspeicher.
        "libx264": ["-preset", "fast", "-rc-lookahead", "10"],
    },
    "h265": {
        "hevc_nvenc": ["-preset", "p5", "-tune", "hq", "-rc", "vbr"],
        "hevc_videotoolbox": [],
        "hevc_qsv": ["-preset", "slow"],
        "hevc_amf": ["-quality", "quality", "-rc", "vbr_peak"],
        "libx265": ["-preset", "fast", "-x265-params", "log-level=error"],
    },
}


def choose_encoder(codec: str, width: int, height: int, ten_bit: bool) -> str:
    """Nimmt den ersten Encoder, der die Zielgroesse auf diesem PC wirklich schafft.

    Viele Grafikchips koennen das Format, aber nicht in 7680x7680. Deshalb wird
    jeder Kandidat kurz mit der echten Groesse ausprobiert.
    """
    if codec not in ENCODERS:
        raise ConvertError(f"Unbekannter CODEC '{codec}'. Moeglich: {', '.join(ENCODERS)}")
    errors = []
    for name, options in ENCODERS[codec].items():
        test = subprocess.run(
            [find_tool("ffmpeg"), "-v", "error", "-nostdin", "-f", "lavfi",
             "-i", f"color=gray:s={width}x{height}:r=30", "-frames:v", "2",
             "-pix_fmt", _pixel_format(name, ten_bit), "-c:v", name, *options,
             "-b:v", "50M", "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_HIDDEN)
        if test.returncode == 0:
            return name
        errors.append(f"{name}: {test.stderr.strip().splitlines()[0] if test.stderr.strip() else 'Fehler'}")
    raise ConvertError(f"Kein Encoder schafft {width}x{height}:\n" + "\n".join(errors))


def _pixel_format(encoder: str, ten_bit: bool) -> str:
    """H.264 immer mit 8 Bit: 10-Bit-H.264 koennen die meisten Geraete nicht abspielen."""
    if ten_bit and encoder in ENCODERS["h265"]:
        return "yuv420p10le" if encoder == "libx265" else "p010le"
    return "nv12" if encoder.endswith("_qsv") else "yuv420p"


class Writer(_Process):
    """Schreibt das stumme 3D-Video (der Ton wird separat aufgenommen)."""

    def __init__(self, path: Path, info: VideoInfo, encoder: str,
                 bitrate: int, max_bitrate: int, size: tuple[int, int]):
        options = {**ENCODERS["h264"], **ENCODERS["h265"]}[encoder]
        tag = "hvc1" if encoder in ENCODERS["h265"] else "avc1"
        target_range = "pc" if info.full_range else "tv"
        pixel_format = _pixel_format(encoder, info.ten_bit)
        super().__init__(
            [find_tool("ffmpeg"), "-v", "error", "-nostdin", "-y",
             "-f", "rawvideo", "-pix_fmt", "bgr48le" if info.ten_bit else "bgr24",
             "-s", f"{info.width}x{info.height * 2}", "-r", str(info.fps), "-i", "-", "-an",
             "-vf", f"scale={size[0]}:{size[1]}:in_range=pc:out_color_matrix={_scale_matrix(info)}:"
                    f"out_range={target_range}:{_FLAGS.replace("bicubic", "lanczos")},format={pixel_format}",
             "-c:v", encoder, *options,
             "-b:v", f"{bitrate}M", "-maxrate", f"{max_bitrate}M", "-bufsize", f"{max_bitrate * 2}M",
             "-g", str(max(1, round(info.fps))), "-tag:v", tag,
             "-colorspace", info.matrix, "-color_primaries", info.primaries,
             "-color_trc", info.transfer, "-color_range", target_range,
             "-f", "mp4", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)

    def write(self, frame: np.ndarray) -> None:
        try:
            self.proc.stdin.write(memoryview(frame).cast("B"))
        except OSError:
            self.proc.wait()
            raise ConvertError(f"FFmpeg konnte das Video nicht schreiben:\n{self.error_text()}") from None

    def finish(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.wait():
            raise ConvertError(f"FFmpeg konnte das Video nicht abschliessen:\n{self.error_text()}")
