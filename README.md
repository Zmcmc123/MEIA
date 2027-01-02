[中文](README.md) | [English](README.en.md)

# MEIA v0.16.0

**Molecular and Extended-system Illustration Assistant**

Xiaomei_974 & codex & GLM 5.4

MEIA 是用于原子构型交互检查和出版级二维/三维示意图制作的可视化应用。软件使用 ASE 读取构型，通过 Streamlit、WebGL 2 和 Matplotlib 完成交互、渲染与导出。

> MEIA 仍在开发中，欢迎各位老师同学交流使用体验，共同提高软件绘图质量。

[![MEIA 2D 可视化功能概览](docs/images/readme/MEIA-feature-overview.zh-CN.png)](docs/images/readme/MEIA-feature-overview.zh-CN.svg)

## 功能概览

- **导入构型**　支持 POSCAR、CONTCAR、CIF、XYZ 和 LAMMPS data 等格式。
- **切换结构**　在“文件”里按所在文件夹和文件名切换。离开前自动保存当前已应用的工作状态，每个结构保留一份最新快照。
- **播放 MD 轨迹**　载入 CP2K XYZ、EXTXYZ、PDB 或 LAMMPS 文本 dump，追踪原子、测量并提取当前帧。可试用[双水分子演示轨迹](examples/meia-water-pair.xyz)和[配套晶胞](examples/meia-water-pair.cell)。
- **分析与动画**　绘制距离、角度、RDF 和数密度曲线。动态选择物种、显示轨迹线并跟随原子。本机直连支持二维和三维 PNG 序列，安装 FFmpeg 后可导出 MP4、WebM、GIF。参见[使用教程](docs/TUTORIAL.zh-CN.md)。
- **调整视角**　在 3D 中旋转、平移和缩放，将相同的取景范围应用到 2D。
- **调整样式**　独立设置 2D 和 3D 配色，调整原子大小、化学键、氢键和晶胞。
- **突出重点**　选中原子后，可单独调色、隐藏，或让它们不随远景变淡。
- **观察界面**　在正交或斜晶胞中绘制气液界面曲面，切换全景、气液特写和固液特写。
- **导出与复用**　导出 PNG、SVG 或 PDF，保存工作快照，或用同一套风格批量出图。

## 下载项目

1. 在 GitHub 仓库页面点击绿色 **Code** 按钮，选择 **Download ZIP**。
2. 解压下载文件，得到通常名为 `MEIA-main` 的项目文件夹。
3. 在终端（Windows 可使用 Anaconda Prompt）进入该目录，确认其中包含 `app.py` 和 `requirements.txt`。

## 环境要求

- Python 3.10（已验证 3.10.19）。
- Python 依赖见 [`requirements.txt`](requirements.txt)。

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

从 [CONTCAR](examples/CONTCAR) 学习导入构型，或直接打开[气液特写工作状态快照](examples/gas.workspace.meia.json)，跟随教程设置界面曲面、远景淡化和 2D/3D 导出。

- [中文教程](docs/TUTORIAL.zh-CN.md)
- [English Tutorial](docs/TUTORIAL.en.md)

如果 GitHub 页面只显示图片占位符，通常是当前网络无法访问 GitHub 的原始图片域名；可下载 ZIP 后直接查看 `docs/images/` 中的图片。

查看批处理参数：

```bash
python -m meia.batch --help
```

输入可以是目录或单个构型文件；`--preset` 与渲染选项互斥；`--lang`（或环境变量 `MEIA_LANG`）切换中英文帮助。退出码：`0` 全部成功，`1` 有文件失败，`2` 参数错误或没有找到构型文件。不带 `-o` 时，图片输出到结构文件所在目录；`--no-axes` 关闭晶轴方向指示。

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

第三方依赖和已打包前端代码仍遵循各自的许可，详见 [`license/THIRD_PARTY_NOTICES.md`](license/THIRD_PARTY_NOTICES.md)。

问题报告和功能建议请参阅 [`CONTRIBUTING.md`](CONTRIBUTING.md)；安全漏洞请按 [`SECURITY.md`](SECURITY.md) 私下报告。目前暂不接受未经邀请的代码 Pull Request。

Copyright 2026 Xiaomei_974
