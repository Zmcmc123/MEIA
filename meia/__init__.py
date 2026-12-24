"""MEIA — Molecular and Extended-system Illustration Assistant。

包顶层只保留版本与产品命名常量，不在导入期拉入 NumPy、Matplotlib、
Streamlit 等依赖；具体功能请从对应的 ``meia.<module>`` 导入，例如::

    from meia.io import read_structure
    from meia.presets import load_default_style, parse_preset
    from meia.renderer import render_2d
"""

MEIA_VERSION = "0.13.0"
__version__ = MEIA_VERSION

PRODUCT_NAME = "MEIA"
PRODUCT_FULL_NAME = "Molecular and Extended-system Illustration Assistant"
LOCALE_STORAGE_KEY = "meia.locale"
STYLE_JSON_SUFFIX = ".style.meia.json"
WORKSPACE_JSON_SUFFIX = ".workspace.meia.json"
DEFAULT_EXPORT_STEM = "meia-visual-state"
