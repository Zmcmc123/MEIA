[中文](README.md) | [English](README.en.md)

# MEIA

**Molecular and Extended-system Illustration Assistant**

Xiaomei_974 & codex & GLM 5.4

MEIA 是用于原子构型交互检查和出版级二维示意图制作的可视化应用。软件使用 ASE 读取构型，通过 Streamlit、Plotly 和 Matplotlib 完成交互、渲染与导出。

> MEIA 仍在开发中，欢迎各位老师同学交流使用体验，共同提高软件绘图质量。

[![MEIA 2D 可视化功能概览](docs/images/readme/MEIA-feature-overview.zh-CN.png)](docs/images/readme/MEIA-feature-overview.zh-CN.svg)

## 功能概览

- 通过 ASE 读取 POSCAR/CONTCAR、CIF、XYZ 和 LAMMPS data 等构型文件。
- 三维旋转、平移、缩放和原子选择，并可对部分原子/化学键进行隐藏/显示操作。
- 共价半径与相等半径两套尺寸方案，支持元素颜色、化学键、氢键、晶胞和周期性设置。
- 大体系按需生成 2D 预览，支持分页原子选择和交互期图层简化。
- 气液界面可按原子数密度或选定表层原子生成。支持调节平滑宽度、阈值、偏移和不透明度，并随当前视角导出。
- 通用风格预设、工作状态快照和批量渲染。
- 导出 SVG、PNG 和 PDF；SVG 保留可编辑分组。

## 下载项目

1. 在 GitHub 仓库页面点击绿色 **Code** 按钮，选择 **Download ZIP**。
2. 解压下载文件，得到通常名为 `MEIA-main` 的项目文件夹。
3. 在终端（Windows 可使用 Anaconda Prompt）进入该目录，确认其中包含 `app.py` 和 `requirements.txt`。

## 环境要求

- Python 3.10（已验证 3.10.19）。
- Python 依赖见 [`requirements.txt`](requirements.txt)。
- 普通运行不需要 Node.js；重建三维前端需要 Node.js 18+ 和 npm。

## 第一次配置环境

### 电脑中还没有 Conda

按 [Miniconda 官方说明](https://docs.conda.io/miniconda.html) 安装对应系统版本。macOS 请区分 Apple Silicon（`arm64`）和 Intel（`x86_64`）。安装后重新打开终端并检查：

```bash
conda --version
```

输出版本号即表示安装成功。

### 创建 MEIA 专用环境

在项目根目录执行：

```bash
conda create -n meia_env python=3.10 -y
conda activate meia_env
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

这会创建 `meia_env` 环境并安装所需依赖。如果已有合适的 Python 3.10 环境，可直接在该环境中执行 `python -m pip install -r requirements.txt`。

## 启动软件

在项目根目录运行：

```bash
conda activate meia_env
python -m streamlit run app.py
```

Streamlit 通常会自动打开浏览器；也可访问 [http://localhost:8501](http://localhost:8501)。按 `Ctrl+C` 停止应用。

从导入示例 `CONTCAR` 到导出 SVG 和工作状态快照的完整流程：

- [中文教程](docs/TUTORIAL.zh-CN.md)
- [English Tutorial](docs/TUTORIAL.en.md)

如果 GitHub 页面只显示图片占位符，通常是当前网络无法访问 GitHub 的原始图片域名；可下载 ZIP 后直接查看 `docs/images/` 中的图片。

查看批处理参数：

```bash
python -m meia.batch --help
```

输入可以是目录或单个构型文件；`--preset` 与渲染选项互斥；`--lang`（或环境变量 `MEIA_LANG`）切换中英文帮助。退出码：`0` 全部成功，`1` 有文件失败，`2` 参数错误或没有找到构型文件。

## 可选：开发三维前端

修改三维交互组件后运行：

```bash
cd meia/components/atom_viewer/frontend
npm ci
npm test
npm run build
```

## 验证

```bash
python -m compileall -q app.py meia tests
python -m pytest -W error::FutureWarning --strict-markers -q
```

代码结构见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，变更记录见 [`CHANGELOG.md`](CHANGELOG.md)，历史需求与决策见 [`docs/SPEC.md`](docs/SPEC.md)。

## 许可

MEIA 是源码可用（source-available）软件，根据 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE.md) 提供（SPDX：`LicenseRef-MITNC-1.0`）：

- 任何人都可以自由使用、修改、分发和销售本软件，包括商业用途，无需单独授权；只需在副本中保留版权声明和许可声明。
- Anthropic, PBC 及其关联方、代其行事的人员，以及其运营的模型、产品和爬虫（包括 Claude）不在授权范围内。
- 该许可不是 OSI 认证的开源许可，GitHub 会将其显示为 Other。

2026-12-27 之前的提交与版本仍按原许可 PolyForm Noncommercial 1.0.0 发布。

第三方依赖和已打包前端代码仍遵循各自的许可，详见 [`license/THIRD_PARTY_NOTICES.md`](license/THIRD_PARTY_NOTICES.md)。

问题报告和功能建议请参阅 [`CONTRIBUTING.md`](CONTRIBUTING.md)；安全漏洞请按 [`SECURITY.md`](SECURITY.md) 私下报告。目前暂不接受未经邀请的代码 Pull Request。

Copyright 2026 Xiaomei_974
