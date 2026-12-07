"""Schreibt Google-Spatial-Media-Metadaten (360 Grad + Top-Bottom) in eine MP4.

Es werden beide Varianten des offiziellen Standards geschrieben:
  V1: XML in einer "uuid"-Box (YouTube, aeltere Player)
  V2: "st3d"- und "sv3d"-Boxen (moderne Player, ffprobe)

Die Videodaten werden dabei weder kopiert noch neu kodiert: Die erweiterte
"moov"-Box wird ans Dateiende gehaengt, die alte als "free" markiert. Dadurch
bleiben alle Sprungadressen gueltig, und auch 50-GB-Dateien sind sofort fertig.
"""
from __future__ import annotations

import os
import struct
import uuid

_UUID_V1 = uuid.UUID("ffcc8263-f855-4a93-8814-587a02521fdd").bytes
_XML_V1 = (
    '<?xml version="1.0"?>'
    '<rdf:SphericalVideo xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
    'xmlns:GSpherical="http://ns.google.com/videos/1.0/spherical/">'
    "<GSpherical:Spherical>true</GSpherical:Spherical>"
    "<GSpherical:Stitched>true</GSpherical:Stitched>"
    "<GSpherical:StitchingSoftware>3D_Convert</GSpherical:StitchingSoftware>"
    "<GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>"
    "<GSpherical:StereoMode>top-bottom</GSpherical:StereoMode>"
    "</rdf:SphericalVideo>"
).encode("utf-8")


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


def _full_box(kind: bytes, payload: bytes) -> bytes:
    return _box(kind, b"\0\0\0\0" + payload)  # Version 0, Flags 0


def _children(data: bytes):
    """Zerlegt den Inhalt einer Box in (Typ, Nutzdaten)."""
    pos = 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        head = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            head = 16
        elif size == 0:
            size = len(data) - pos
        if size < head or pos + size > len(data):
            raise ValueError("Beschaedigte MP4-Struktur")
        yield kind, data[pos + head:pos + size]
        pos += size


def _v2_boxes() -> bytes:
    st3d = _full_box(b"st3d", b"\x01")  # 1 = Top-Bottom, linkes Auge oben
    projection = _box(
        b"proj",
        _full_box(b"prhd", struct.pack(">iii", 0, 0, 0))
        + _full_box(b"equi", struct.pack(">IIII", 0, 0, 0, 0)),
    )
    return st3d + _box(b"sv3d", _full_box(b"svhd", b"3D_Convert\0") + projection)


def _patch_stsd(payload: bytes) -> bytes:
    entries = b"".join(
        _box(kind, body + _v2_boxes()) for kind, body in _children(payload[8:])
    )
    return payload[:8] + entries


def _patch_path(payload: bytes, path: tuple[bytes, ...]) -> bytes:
    """Baut verschachtelte Boxen entlang von path neu auf."""
    if not path:
        return _patch_stsd(payload)
    return b"".join(
        _box(kind, _patch_path(body, path[1:]) if kind == path[0] else body)
        for kind, body in _children(payload)
    )


def _is_video_track(trak: bytes) -> bool:
    mdia = dict(_children(trak)).get(b"mdia", b"")
    return dict(_children(mdia)).get(b"hdlr", b"")[8:12] == b"vide"


def _patch_moov(moov: bytes) -> bytes:
    result, found = b"", False
    for kind, body in _children(moov):
        if kind == b"trak" and _is_video_track(body):
            if _UUID_V1 in body:
                raise ValueError("Die Datei enthaelt bereits 360-Grad-Metadaten")
            body = _patch_path(body, (b"mdia", b"minf", b"stbl", b"stsd"))
            body += _box(b"uuid", _UUID_V1 + _XML_V1)
            found = True
        result += _box(kind, body)
    if not found:
        raise ValueError("Keine Videospur gefunden")
    return result


def inject_360_top_bottom(path: str | os.PathLike) -> None:
    """Markiert eine fertige MP4-Datei als 360 Grad / 3D / Top-Bottom."""
    with open(path, "r+b") as f:
        end = f.seek(0, os.SEEK_END)
        pos = 0
        while pos + 8 <= end:
            f.seek(pos)
            size, kind = struct.unpack(">I4s", f.read(8))
            head = 8
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
                head = 16
            elif size == 0:
                size = end - pos
            if size < head:
                break
            if kind == b"moov":
                f.seek(pos + head)
                new_moov = _box(b"moov", _patch_moov(f.read(size - head)))
                f.seek(end)
                f.write(new_moov)
                f.flush()
                f.seek(pos + 4)
                f.write(b"free")
                return
            pos += size
    raise ValueError("Keine gueltige MP4-Datei (moov-Box fehlt)")
