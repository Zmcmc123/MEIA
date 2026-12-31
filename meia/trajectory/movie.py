"""Bounded desktop animation jobs. One source frame and one RGBA buffer at a time."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ase.geometry import find_mic
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from ..i18n import LocalizedError
from ..interface_surface import build_surface
from ..renderer import _ProjectionAxes, render_2d
from ..render_topology import build_render_topology, compose_render_context
from ..view_state import Viewport
from .motion import selected_members


_CODECS = {
    "mp4": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-movflags", "+faststart"],
    "webm": ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-deadline", "realtime", "-cpu-used", "5",
             "-crf", "29", "-b:v", "0"],
    "gif": ["-vf", "split[a][b];[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1", "-loop", "0"],
}
MAX_BYTES = 512 * 1024**2


def _surface(atoms, settings):
    try:
        return build_surface(atoms, settings, preview=True)
    except LocalizedError:
        return None


def _primary(context, index):
    if index is None or index in context.hidden_atom_indices:
        return None
    first = None
    for item in context.periodic_display.atom_instances:
        if item.source_atom_index == index:
            if not any(item.replica_translation):
                return item.position
            if first is None:
                first = item.position
    return first


class ProjectionSequence:
    """Use the same applied styles and clipping as the static 2D projection."""
    def __init__(self, active, state, tracking, smooth, spec):
        self.active = replace(active, trajectory=active.trajectory.fork())
        self.state = state
        self.tracking = tracking
        self.surface = (lambda *_: None) if smooth else _surface
        self.viewport = Viewport.from_mapping(spec["viewport"])
        self.matrix = np.asarray(spec["matrix"], dtype=float).reshape(3, 3)
        if (not np.allclose(self.matrix.T @ self.matrix, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(self.matrix), 1.)):
            raise ValueError("Invalid camera")
        self.paths = {i: deque(maxlen=tracking.length) for i in tracking.trails}

    def render(self, index, width, height):
        atoms = self.active.at_frame(index).atoms
        topology = build_render_topology(atoms, self.state, playback=True)
        context = compose_render_context(
            atoms, self.state, topology, surface_builder=self.surface, fixed_instances=True,
        )
        focus = _primary(context, self.tracking.follow)
        viewport = self.viewport if focus is None else replace(self.viewport, origin=focus.tolist(), pan=(0., 0.))
        config = replace(context.config, viewport=viewport, rotation_matrix=self.matrix, dpi=100)
        selected = selected_members(atoms, topology.periodic_topology_bonds, self.tracking.species)
        for i, path in self.paths.items():
            point = _primary(context, i)
            if point is None:
                continue
            jump = False
            if path and atoms.pbc.any():
                d = point-path[-1][0]
                jump = np.linalg.norm(find_mic(d, atoms.cell, atoms.pbc)[0]-d) > 1e-6
            path.append((point, jump))
        # Avoid pyplot's global registry, and fractional pixel truncation in Agg.
        fig = Figure(figsize=((width+.01)/100, (height+.01)/100), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111, axes_class=_ProjectionAxes)
        render_2d(atoms, replace(context, config=config), fig=fig, ax=ax,
                  motion_selection=selected, motion_paths=self.paths.values())
        canvas.draw()
        pixels = bytes(canvas.buffer_rgba())
        fig.clear()
        return pixels


class MovieWriter:
    def __init__(self, active, state, tracking, smooth, spec):
        w, h, fps = spec["width"], spec["height"], spec["fps"]
        self.indices = spec["indices"]
        self.fmt = spec["format"]
        if (not all(type(v) is int for v in (w, h, fps))
                or not 64 <= w <= 1920 or not 64 <= h <= 1920 or w % 2 or h % 2
                or w*h > 2_400_000 or not 1 <= fps <= 60
                or not isinstance(self.indices, list) or not 1 <= len(self.indices) <= 20000
                or any(type(i) is not int or not 0 <= i < len(active.trajectory.frames) for i in self.indices)
                or spec["dimension"] not in ("2d", "3d") or self.fmt not in (*_CODECS, "png", "preview")
                or self.fmt == "preview" and spec["dimension"] != "2d"):
            raise ValueError("Invalid movie settings")
        self.size = (w, h)
        self.position = 0
        self.projection = (ProjectionSequence(active, state, tracking, smooth, spec)
                           if spec["dimension"] == "2d" else None)
        self.process = self.archive = None
        self.tmp = TemporaryDirectory(prefix="meia-movie-")
        self.path = Path(self.tmp.name) / ("meia." + self.fmt)
        try:
            if self.fmt == "png":
                self.archive = ZipFile(self.path, "w")
            elif self.fmt != "preview":
                encoder = shutil.which("ffmpeg")
                if encoder is None:
                    raise FileNotFoundError("ffmpeg")
                command = [encoder, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-an",
                           *_CODECS[self.fmt], str(self.path)]
                self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except Exception:
            self.close()
            raise

    @property
    def done(self):
        return self.position == len(self.indices)

    def add(self, message):
        index = self.indices[self.position]
        w, h = self.size
        if self.projection:
            if message != "next":
                raise ValueError("Expected frame request")
            message = self.projection.render(index, w, h)
        if not isinstance(message, bytes) or len(message) != w*h*4:
            raise ValueError("Invalid RGBA frame")
        self.position += 1
        if self.process:
            self.process.stdin.write(message)
        else:
            png = BytesIO()
            Image.frombytes("RGBA", self.size, message).save(png, format="PNG", compress_level=3)
            if self.fmt == "preview":
                return png.getvalue()
            self.archive.writestr(f"meia_{self.position:06}_frame{index+1:06}.png", png.getvalue())
        if self.done:
            if self.process:
                self.process.stdin.close()
                if self.process.wait(timeout=90):
                    raise RuntimeError("Encoding failed")
            else:
                self.archive.close()
        if self.path.exists() and self.path.stat().st_size > MAX_BYTES:
            raise OverflowError("Animation too large")

    def close(self):
        if self.process:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        if self.archive:
            self.archive.close()
        self.tmp.cleanup()
