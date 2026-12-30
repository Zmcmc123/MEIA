"""One consistent frame order for 2D projection, raw browser frames and local codecs."""
from io import BytesIO
import json
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from meia.presets import load_default_style
from meia.state import initial_state
from meia.trajectory.movie import MovieWriter
from meia.trajectory.motion import Tracking
from meia.trajectory.readers import Trajectory
from meia.workspace import ActiveWorkspace


@pytest.fixture
def movie():
    data = b"2\nfirst\nO 0 0 0\nH 1 0 0\n2\nnext\nO 1 0 0\nH 1 1 0\n"
    source = Trajectory("pair.xyz", data)
    active = ActiveWorkspace(source.raw(0), source.name, "upload", source)
    state = initial_state(active.atoms, load_default_style())
    tracking = Tracking(("OH-",), (1,), 5, 0)

    def create(**kwargs):
        spec = dict(width=320, height=192, fps=5, indices=[1,0], dimension="2d", format="png",
                    matrix=np.eye(3).ravel().tolist(),
                    viewport=dict(origin=[0,0,0], pan=[0,0], width=6, height=3.6))
        return MovieWriter(active, state, tracking, False, {**spec, **kwargs})
    return create


def test_2d_preview_and_png_archive_have_correct_pixels_and_frame_order(movie):
    preview = movie(format="preview")
    writer = movie()
    try:
        first = preview.add("next")
        writer.add("next")
        writer.add("next")
        assert writer.done
        with ZipFile(writer.path) as z:
            assert z.namelist() == ["meia_000001_frame000002.png", "meia_000002_frame000001.png"]
            assert z.read(z.namelist()[0]) == first
            assert z.read(z.namelist()[1]) != first
            image = Image.open(BytesIO(first))
            assert image.size == (320,192)
            assert np.asarray(image).min() < 128
    finally:
        writer.close()
        preview.close()
    assert not writer.path.exists()


def test_invalid_movie_settings_and_packets(movie):
    for bad in (dict(indices=[2]), dict(indices=[True]), dict(width=99), dict(height=0), dict(fps=120),
                dict(format="other"), dict(matrix=[0]*9), dict(dimension="3d", format="preview")):
        with pytest.raises(ValueError):
            movie(**bad)
    writer = movie(dimension="3d")
    try:
        with pytest.raises(ValueError):
            writer.add(b"short")
    finally:
        writer.close()


@pytest.mark.parametrize("fmt,codec", [("mp4","h264"), ("webm","vp9"), ("gif","gif")])
@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="optional desktop codecs")
def test_encoded_browser_frames_decode(movie, fmt, codec):
    writer = movie(format=fmt, dimension="3d")
    try:
        for color in (b"\xff\x00\x00\xff", b"\x00\x00\xff\xff"):
            writer.add(color*(320*192))
        output = subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-of", "json", "-show_entries",
            "stream=codec_name,width,height,nb_read_frames", str(writer.path)])
        assert json.loads(output)["streams"] == [
            dict(codec_name=codec, width=320, height=192, nb_read_frames="2")]
    finally:
        writer.close()
