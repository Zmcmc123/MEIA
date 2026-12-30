"""Test the same HTTP frame packet and session restrictions used by the desktop player."""
from dataclasses import replace
from functools import partial
import json
from unittest.mock import patch

from tornado.testing import AsyncHTTPTestCase
from tornado.web import Application

from meia.presets import load_default_style
from meia.state import initial_state
from meia.trajectory import channel
from meia.trajectory.playback import coordinate_window
from meia.trajectory.readers import Trajectory
from meia.workspace import ActiveWorkspace


class TestFrameChannel(AsyncHTTPTestCase):
    def get_app(self):
        app = Application()
        tr = Trajectory("small.xyz", b"1\nfirst\nH 0 0 0\n1\nnext\nH 0 0 2\n")
        active = ActiveWorkspace(tr.raw(0), tr.name, "upload", trajectory=tr)
        self.original = tr
        state = initial_state(active.atoms, load_default_style())
        read = partial(coordinate_window, replace(active, trajectory=tr.fork()), timestep=0., state=state)
        self.reader = channel.WindowChannel("test", "/_meia/frames", read)
        channel._register(app, self.reader)
        return app

    def test_bound_binary_window(self):
        url = self.reader.options["url"]
        headers = {"X-Meia-Key": self.reader.options["key"], "X-Meia-Indices": "[1]"}
        with patch.object(channel.runtime, "get_instance") as runtime:
            client = runtime.return_value.get_client
            result = self.fetch(url, headers=headers)
            assert result.code == 200 and result.headers["Cache-Control"] == "no-store"
            client.assert_called_with("test")
            size = int.from_bytes(result.body[:4], "little")
            meta, data = self.reader.read([1])
            assert size % 4 == 0 and json.loads(result.body[4:4+size]) == meta
            assert result.body[4+size:] == data
            assert list(self.original._cache) == [0]
            assert self.fetch(url).code == 404
            assert self.fetch(url, headers={**headers, "Forwarded": "for=localhost"}).code == 404
            for indices in ("[2]", "[false]", "[]", json.dumps([0] * 65)):
                assert self.fetch(url, headers={**headers, "X-Meia-Indices": indices}).code == 400
            client.return_value = None
            assert self.fetch(url, headers=headers).code == 404
