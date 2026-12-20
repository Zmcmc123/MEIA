"""MEIA 双语词典、格式化与界面语言会话状态。"""

from __future__ import annotations

import ast
from functools import partial
from pathlib import Path

import pytest

from meia.i18n import (
    APP_LOCALE_KEY,
    APP_LOCALE_SOURCE_KEY,
    I18n,
    Locale,
    LocalizedError,
    initialize_locale,
    locale_cookie_markup,
    load_locale,
    restore_locale_drafts,
    set_manual_locale,
    snapshot_locale_drafts,
    validate_catalog_pair,
    LOCALE_DRAFT_SNAPSHOT_KEY,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_catalogs_have_identical_keys_and_placeholders():
    assert validate_catalog_pair() is None


def test_plural_forms_and_bundles_follow_the_active_locale():
    count = partial(I18n(Locale.ZH_CN).text, "viewer.selection.count", pending="")
    assert count(count=1) == "临时选择 1 个原子"
    english = partial(I18n(Locale.EN).text, "viewer.selection.count", pending="")
    assert english(count=1) == "Temporary selection: 1 atom"
    assert english(count=2) == "Temporary selection: 2 atoms"
    bundle = I18n(Locale.EN).bundle("viewer")
    assert bundle["camera.apply"] == "Apply Current View"
    assert all(not key.startswith("viewer.") for key in bundle)


def test_error_text_prefers_stable_keys_and_keeps_diagnostics():
    error = LocalizedError(
        "radius must be positive",
        message_key="atom.invalid_radius",
        message_params={"symbol": "O", "value": -0.1},
    )
    assert I18n(Locale.EN).error_text(error, "export.generation_failed") == (
        "O display radius must be greater than 0 Å; received -0.1."
    )
    assert I18n(Locale.EN).error_text(
        ValueError("无法读取 /tmp/中文构型.xyz：ASE parser failed"),
        "export.generation_failed",
    ) == "Export file generation failed: ValueError: 无法读取 /tmp/中文构型.xyz：ASE parser failed"


def test_missing_translation_key_fails_loudly():
    with pytest.raises(KeyError, match="missing.key"):
        I18n(Locale.EN).text("missing.key")


def test_literal_catalog_calls_exist_in_both_locales():
    keys = set()
    for path in (PROJECT_ROOT / "app.py", *sorted((PROJECT_ROOT / "meia").rglob("*.py"))):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == "text" and node.args:
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    keys.add(argument.value)
    assert keys
    for locale in Locale:
        assert sorted(keys - set(I18n(locale)._catalog)) == []


def test_streamlit_surface_strings_are_catalog_owned():
    """界面文案只能来自词典，不得在页面代码中硬编码中文。"""
    violations = []
    for relative_path in ("app.py", "meia/preview.py", "meia/sidebar.py", "meia/viewer.py"):
        tree = ast.parse((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
        docstrings = set()
        for owner in [tree, *ast.walk(tree)]:
            body = getattr(owner, "body", None)
            if (
                isinstance(body, list)
                and body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstrings.add(id(body[0].value))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and any("\u3400" <= char <= "\u9fff" for char in node.value)
            ):
                violations.append((relative_path, node.lineno, node.value))
    assert violations == []


@pytest.mark.parametrize(
    ("accept_language", "expected"),
    [
        ("en-US,en;q=0.9", Locale.EN),
        ("zh-TW,zh;q=0.9,en;q=0.8", Locale.ZH_CN),
        ("en;q=0,zh-CN;q=1", Locale.ZH_CN),
        (None, Locale.ZH_CN),
    ],
)
def test_browser_language_initializes_locale_with_chinese_fallback(accept_language, expected):
    session = {"meia_visual_state": "untouched"}

    assert initialize_locale(session, stored_locale=None, accept_language=accept_language) is expected

    assert session[APP_LOCALE_SOURCE_KEY] == "browser"
    assert session["meia_visual_state"] == "untouched"


def test_stored_or_manual_locale_wins_and_is_persisted_as_cookie():
    session = {}
    assert initialize_locale(session, stored_locale="en", accept_language="zh-CN") is Locale.EN
    assert session[APP_LOCALE_SOURCE_KEY] == "manual"
    assert set_manual_locale(session, Locale.ZH_CN) is Locale.ZH_CN
    assert initialize_locale(session, stored_locale=None, accept_language="en") is Locale.ZH_CN
    assert locale_cookie_markup(Locale.EN) == (
        '<script>document.cookie = "meia.locale=en; Path=/; '
        'Max-Age=31536000; SameSite=Lax";</script>'
    )
    session[APP_LOCALE_KEY] = "fr"
    assert load_locale(session) is None
    assert APP_LOCALE_KEY not in session


def test_locale_draft_snapshot_round_trips_only_form_widgets():
    """切换语言只暂存指定控件的草稿，并在下一轮原样写回。"""
    session = {"meia_bond_form_draw": False, "meia_surface_mode": "fit", "meia_preset_name": "draft", "meia_visual_state": "keep"}
    snapshot_locale_drafts(session, ("meia_bond_form_", "meia_surface_"), keys=("meia_preset_name",))
    assert session[LOCALE_DRAFT_SNAPSHOT_KEY] == {
        "meia_bond_form_draw": False, "meia_surface_mode": "fit", "meia_preset_name": "draft"
    }
    del session["meia_preset_name"]
    restore_locale_drafts(session)
    assert session == {
        "meia_bond_form_draw": False, "meia_surface_mode": "fit", "meia_visual_state": "keep", "meia_preset_name": "draft"
    }
    restore_locale_drafts(session)  # 没有快照时静默
