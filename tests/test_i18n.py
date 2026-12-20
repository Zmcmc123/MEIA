"""MEIA 双语词典、格式化与界面语言会话状态。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from meia.i18n import I18n, Locale, LocalizedError, validate_catalog_pair

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_catalogs_have_identical_keys_and_placeholders():
    assert validate_catalog_pair() is None


def test_plural_forms_and_bundles_follow_the_active_locale():
    assert I18n(Locale.ZH_CN).text("viewer.selection.count", count=1, pending="") == "临时选择 1 个原子"
    assert I18n(Locale.EN).text("viewer.selection.count", count=1, pending="") == "Temporary selection: 1 atom"
    assert I18n(Locale.EN).text("viewer.selection.count", count=2, pending="") == "Temporary selection: 2 atoms"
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
