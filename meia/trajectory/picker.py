"""Pick a trajectory on the local desktop. Never accept server paths from a browser."""

from __future__ import annotations

from ipaddress import ip_address
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

import streamlit as st
from streamlit import runtime
from streamlit.runtime.scriptrunner import get_script_run_ctx

from .readers import FORMATS


def _direct_request(request):
    try:
        host = urlsplit("//" + request.host).hostname
        return (ip_address(request.remote_ip).is_loopback
                and host in {"localhost", "127.0.0.1", "::1"}
                and not any(k.lower() == "forwarded" or k.lower().startswith("x-forwarded-")
                            for k in request.headers))
    except (AttributeError, TypeError, ValueError):
        return False


def local_desktop():
    if sys.platform not in ("darwin", "win32") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return False
    ctx = get_script_run_ctx()
    if ctx is None or not runtime.exists():
        return False
    client = runtime.get_instance().get_client(ctx.session_id)
    return _direct_request(getattr(client, "request", None))


# Run on a separate main thread/process. Tk and AppKit cannot be called on
# Streamlit's script thread. The only input is a translated, fixed prompt.
_MAC_DIALOG = """
on run argv
    try
        return POSIX path of (choose file with prompt (item 1 of argv))
    on error number -128
        return ""
    end try
end run
"""
_TK_DIALOG = """
import sys
from tkinter import Tk, filedialog
root = Tk()
root.withdraw()
root.attributes("-topmost", True)
print(filedialog.askopenfilename(parent=root, title=sys.argv[1],
      filetypes=[("MD", sys.argv[2]), ("*", "*")]))
root.destroy()
"""


def choose_file(title):
    if not local_desktop():
        raise PermissionError("Local desktop required")
    if sys.platform == "darwin":
        command = ["/usr/bin/osascript", "-e", _MAC_DIALOG, title]
    else:
        patterns = " ".join("*" + suffix for suffix in FORMATS)
        command = [sys.executable, "-X", "utf8", "-c", _TK_DIALOG, title, patterns]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True, timeout=300)
    name = result.stdout.rstrip("\r\n")
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute() or path.suffix.lower() not in FORMATS or not path.is_file() or path.is_symlink():
        raise ValueError("Unsupported trajectory")
    return path


def trajectory_picker(i18n, key, *, relink=False):
    """Keep only the user's explicit selection, scoped to this Streamlit session."""
    if not local_desktop():
        return None
    t = i18n.text
    path_key = key + "_path"
    label = t("md.choose_original" if relink else "md.choose_local")
    if st.button(label, key=key, use_container_width=True, help=t("md.local_hint")):
        try:
            with st.spinner(t("md.picker_wait")):
                path = choose_file(label)
            if path is not None:
                st.session_state[path_key] = path
        except ValueError:
            st.error(t("md.local_format"))
        except (OSError, subprocess.SubprocessError):
            st.error(t("md.local_unavailable"))
    selected = st.session_state.get(path_key)
    if selected:
        st.text(selected.name)
        if st.button(t("md.clear_local"), key=key + "_clear"):
            del st.session_state[path_key]
            st.rerun()
    return selected
