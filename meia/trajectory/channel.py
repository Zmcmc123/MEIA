"""Same-origin, bounded desktop frame reads without rerunning Streamlit."""
from __future__ import annotations

import asyncio
import json
import re
from uuid import uuid4
from weakref import WeakSet, WeakValueDictionary

from streamlit import config, runtime
from streamlit.runtime.scriptrunner import get_script_run_ctx
from tornado.web import RequestHandler

from .picker import _direct_request


# Only the current viewer fragment owns a channel. The server must not keep a
# closed workspace or an old trajectory alive. Registry access is on the IOLoop.
_channels = WeakValueDictionary()
_apps = WeakSet()


class WindowChannel:
    def __init__(self, session, url, read):
        self.session = session
        self.options = dict(url=url, key=uuid4().hex)
        self.read = read
        self.lock = asyncio.Lock()

    def packet(self, indices):
        meta, data = self.read(indices)
        header = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * (-len(header) % 4)
        return len(header).to_bytes(4, "little") + header + data


class _FrameHandler(RequestHandler):
    async def get(self):
        channel = _channels.get(self.request.headers.get("X-Meia-Key", ""))
        if (channel is None or not _direct_request(self.request)
                or runtime.get_instance().get_client(channel.session) is None):
            self.send_error(404)
            return
        self.set_header("Cache-Control", "no-store")
        self.set_header("Cross-Origin-Resource-Policy", "same-origin")
        # No file names, paths or rendering parameters come from this request.
        # The same coordinate_window validator bounds frame indices and size.
        raw = self.request.headers.get("X-Meia-Indices", "")
        try:
            if len(raw) > 2048:
                raise ValueError
            indices = json.loads(raw)
            if not isinstance(indices, list) or len(indices) > 64:
                raise ValueError
            async with channel.lock:
                packet = await asyncio.to_thread(channel.packet, indices)
        except (OSError, ValueError, RecursionError):
            # The component fallback reports the normal, localized reader error.
            self.send_error(400)
            return
        self.set_header("Content-Type", "application/octet-stream")
        self.finish(packet)


def _register(app, channel):
    if app not in _apps:
        app.add_handlers(r".*", [(re.escape(channel.options["url"]), _FrameHandler)])
        _apps.add(app)
    _channels[channel.options["key"]] = channel


def local_channel(read):
    """Reuse the app's existing port. Other hosts/transports use component events."""
    ctx = get_script_run_ctx()
    if ctx is None or not runtime.exists():
        return None
    client = runtime.get_instance().get_client(ctx.session_id)
    if not _direct_request(getattr(client, "request", None)):
        return None
    try:
        loop = client.ws_connection.stream.io_loop
        base = config.get_option("server.baseUrlPath").strip("/")
        url = "/" + (base + "/" if base else "") + "_meia/frames"
        channel = WindowChannel(ctx.session_id, url, read)
        loop.add_callback(_register, client.application, channel)
    except (AttributeError, RuntimeError):
        return None
    return channel
