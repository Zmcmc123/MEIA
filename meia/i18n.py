"""MEIA 的集中式翻译、复数格式化、本地化错误与界面语言会话状态。"""

from __future__ import annotations

from enum import Enum
from importlib.resources import files
import json
from string import Formatter
from types import MappingProxyType
from typing import Mapping, MutableMapping

from . import LOCALE_STORAGE_KEY


APP_LOCALE_KEY = "meia_app_locale"
APP_LOCALE_SOURCE_KEY = "meia_app_locale_source"
APP_LOCALE_WIDGET_KEY = "meia_app_locale_widget"
LOCALE_COOKIE_MAX_AGE_SECONDS = 365 * 24 * 60 * 60


class Locale(str, Enum):
    """MEIA 当前支持的界面语言。"""

    ZH_CN = "zh-CN"
    EN = "en"


class LocalizedError(ValueError):
    """同时保留技术诊断与稳定翻译键的领域错误。"""

    def __init__(
        self,
        technical_message: str,
        *,
        message_key: str | None = None,
        message_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(technical_message)
        self.message_key = message_key
        self.message_params = MappingProxyType(dict(message_params or {}))


def _load_catalog(locale: Locale) -> Mapping[str, str]:
    resource = files("meia.locales").joinpath(f"{locale.value}.json")
    value = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(text, str)
        for key, text in value.items()
    ):
        raise ValueError(f"invalid locale catalog: {locale.value}")
    return MappingProxyType(dict(value))


_CATALOGS = MappingProxyType({locale: _load_catalog(locale) for locale in Locale})


def _placeholder_names(template: str) -> frozenset[str]:
    return frozenset(
        field_name
        for _, field_name, _, _ in Formatter().parse(template)
        if field_name is not None
    )


def validate_catalog_pair() -> None:
    """确保两份词典键集合和格式化参数完全相同。"""
    chinese = _CATALOGS[Locale.ZH_CN]
    english = _CATALOGS[Locale.EN]
    if set(chinese) != set(english):
        missing_en = sorted(set(chinese) - set(english))
        missing_zh = sorted(set(english) - set(chinese))
        raise ValueError(
            f"locale key mismatch: missing_en={missing_en}, missing_zh={missing_zh}"
        )
    mismatches = [
        key
        for key in chinese
        if _placeholder_names(chinese[key]) != _placeholder_names(english[key])
    ]
    if mismatches:
        raise ValueError(f"locale placeholder mismatch: {sorted(mismatches)}")


class I18n:
    """按显式 locale 读取和格式化 MEIA 用户可见词条。"""

    def __init__(self, locale: Locale | str) -> None:
        self.locale = Locale(locale)
        self._catalog = _CATALOGS[self.locale]

    def text(self, key: str, **params: object) -> str:
        resolved_key = key
        if resolved_key not in self._catalog and "count" in params:
            if self.locale is Locale.EN and params["count"] == 1:
                resolved_key = f"{key}.one"
            else:
                resolved_key = f"{key}.other"
        try:
            template = self._catalog[resolved_key]
        except KeyError as exc:
            raise KeyError(key) from exc
        return template.format(**params)

    def bundle(self, prefix: str) -> dict[str, str]:
        namespace = prefix.rstrip(".") + "."
        return {
            key[len(namespace) :]: value
            for key, value in self._catalog.items()
            if key.startswith(namespace)
        }

    def error_text(self, error: BaseException, fallback_key: str) -> str:
        if isinstance(error, LocalizedError) and error.message_key:
            return self.text(error.message_key, **error.message_params)
        detail = f"{type(error).__name__}: {error}"
        return self.text(fallback_key, detail=detail)


def locale_cookie_markup(locale: Locale | str) -> str:
    """生成无外部静态资源依赖的语言 Cookie 写入脚本。"""
    value = Locale(locale).value
    cookie = (
        f"{LOCALE_STORAGE_KEY}={value}; Path=/; "
        f"Max-Age={LOCALE_COOKIE_MAX_AGE_SECONDS}; SameSite=Lax"
    )
    return f"<script>document.cookie = {json.dumps(cookie)};</script>"


def _locale_from_accept_language(value: object) -> Locale:
    if not isinstance(value, str) or not value.strip():
        return Locale.ZH_CN
    candidates: list[tuple[float, int, str]] = []
    for order, item in enumerate(value.split(",")):
        language, *parameters = item.split(";")
        language = language.strip().lower()
        if not language or language == "*":
            continue
        quality = 1.0
        valid = True
        for parameter in parameters:
            name, separator, raw_value = parameter.partition("=")
            if name.strip().lower() != "q":
                continue
            if not separator:
                valid = False
                break
            try:
                quality = float(raw_value.strip())
            except ValueError:
                valid = False
                break
            if not 0.0 <= quality <= 1.0:
                valid = False
                break
        if valid and quality > 0.0:
            candidates.append((quality, -order, language))
    if not candidates:
        return Locale.ZH_CN
    _, _, browser_language = max(candidates)
    return Locale.ZH_CN if browser_language.startswith("zh") else Locale.EN


def load_locale(session_state: MutableMapping[str, object]) -> Locale | None:
    value = session_state.get(APP_LOCALE_KEY)
    if value is None:
        return None
    try:
        return Locale(value)
    except (TypeError, ValueError):
        session_state.pop(APP_LOCALE_KEY, None)
        session_state.pop(APP_LOCALE_SOURCE_KEY, None)
        return None


def initialize_locale(
    session_state: MutableMapping[str, object],
    *,
    stored_locale: object = None,
    accept_language: object = None,
) -> Locale:
    """从已保存偏好初始化与可视化状态隔离的界面语言。"""
    current = load_locale(session_state)
    if current is not None:
        return current
    try:
        resolved = Locale(stored_locale)
    except (TypeError, ValueError):
        resolved = _locale_from_accept_language(accept_language)
        source = "browser"
    else:
        source = "manual"
    session_state[APP_LOCALE_KEY] = resolved.value
    session_state[APP_LOCALE_SOURCE_KEY] = source
    return resolved


def set_manual_locale(
    session_state: MutableMapping[str, object],
    locale: Locale | str,
) -> Locale:
    resolved = Locale(locale)
    session_state[APP_LOCALE_KEY] = resolved.value
    session_state[APP_LOCALE_SOURCE_KEY] = "manual"
    return resolved


LOCALE_DRAFT_SNAPSHOT_KEY = "meia_locale_draft_snapshot"


def snapshot_locale_drafts(
    session_state: MutableMapping[str, object],
    prefixes: tuple[str, ...],
    *,
    keys: tuple[str, ...] = (),
) -> None:
    """切换语言前暂存表单草稿，避免控件按新文案重建时丢失未提交的输入。"""
    session_state[LOCALE_DRAFT_SNAPSHOT_KEY] = {
        key: value
        for key, value in session_state.items()
        if key.startswith(prefixes) or key in keys
    }


def restore_locale_drafts(session_state: MutableMapping[str, object]) -> None:
    """语言切换后的首次运行写回暂存草稿；必须在对应控件实例化之前调用。"""
    snapshot = session_state.pop(LOCALE_DRAFT_SNAPSHOT_KEY, None)
    if isinstance(snapshot, dict):
        session_state.update(snapshot)


validate_catalog_pair()
