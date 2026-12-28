[中文](README.md) | [English](README.en.md)

# MEIA

**Molecular and Extended-system Illustration Assistant**

Xiaomei_974 & codex & GLM 5.4

MEIA 是用于原子构型交互检查和出版级二维/三维示意图制作的可视化应用。软件使用 ASE 读取构型，通过 Streamlit、WebGL 2 和 Matplotlib 完成交互、渲染与导出。

> MEIA 仍在开发中，欢迎各位老师同学交流使用体验，共同提高软件绘图质量。

[![MEIA 2D 可视化功能概览](docs/images/readme/MEIA-feature-overview.zh-CN.png)](docs/images/readme/MEIA-feature-overview.zh-CN.svg)

## 功能概览

- 通过 ASE 读取 POSCAR/CONTCAR、CIF、XYZ 和 LAMMPS data 等构型文件。
- 三维旋转、平移、缩放和原子选择，并可对部分原子/化学键进行隐藏/显示操作。
- 共价半径与相等半径两套尺寸方案，支持元素颜色、化学键、氢键、晶胞和周期性设置。
- 3D 使用带阴影、描边和双色键的球棍模型。拖动旋转，Shift 加拖动平移，滚轮缩放。点击“应用当前视角”将方向、缩放和平移同步到 2D 预览与导出。点击“全景”再应用可恢复完整构型。工作状态快照保存取景范围。
- 在原子设置中并排编辑 2D 和 3D 元素颜色，明度仅用于 3D。2D 与 3D 共用“远景淡化”滑块，设为 0% 可关闭。点击“应用原子设置”后生效。手动改色和降低色彩强度的原子及对应半键跳过远景淡化。
- 在 3D 中确认选择，或在左栏“原子选择”里指定原子。将“所选原子的远景淡化（2D 和 3D）”设为“免远景淡化”，点击“应用原子操作”。清空选择后，这些原子、周期副本及对应半键仍保留指定色彩强度。再次选择并应用“取消免淡化”可移出名单。名单随工作状态快照保存。
- 深色主题下，2D 预览也使用白色画布，导出仍遵循透明背景设置。
- 元素图例与 a/b/c 晶轴指示在图内同排显示，分别通过原子设置和晶胞设置开关。红、绿、蓝分别对应 a、b、c。正轴接近视线方向时，⊙ 表示朝向观察者，⊗ 表示背向观察者。
- 2D 和 3D 图中的晶轴字母和元素符号使用 Arial Bold。缺少 Arial 的环境优先使用 Liberation Sans Bold，再回退到 DejaVu Sans Bold。
- 大体系按需生成 2D 预览，支持分页原子选择和交互期图层简化。
- 气液界面可按原子数密度或选定表层原子生成。支持调节平滑宽度、阈值、偏移和不透明度，并随当前视角导出。
- 曲面精度提供精简、精细和原始网格三档。点击“应用曲面设置”后，2D、3D 和导出共用同一份网格。精简档适合在 Illustrator 中编辑 SVG。
- 在“原子选择”中可按元素追加原子，也可勾选“仅选这些元素，替换当前选区”，再点击“应用原子操作”。在曲面设置中选择“自定义原子”后，可用“使用当前三维选区”复制这些原子的编号。
- 通用风格预设、工作状态快照和批量渲染。
- “全景”显示整个结构。正交晶胞中，程序沿 c 轴估计水层与基底的位置，识别成功时可点击“气液特写”和“固液特写”。这两个按钮只改变取景。
- 在导出区选择 PNG、SVG 或 PDF，点击“应用导出设置”后再点“下载图片”。默认勾选 3D 和 2D，两份图片打包为 ZIP。只勾选一个视图时直接下载单张图片。各视图下方的快捷按钮可以单独下载三种格式，不改变左侧选择。
- 3D 导出当前视窗，2D 导出已应用的视角。PNG 使用指定的 DPI。3D PDF 嵌入同一分辨率的 WebGL 图像，保留屏幕光影，3D 图片长边为 8 英寸。2D PDF 和 2D SVG 保留矢量。3D SVG 将原子的矢量底色与透明高光、阴影和轮廓按原子编组，键和曲面单独保存为透明位图，晶轴和图例仍可编辑。位图分辨率使用左侧 DPI。需要保留屏幕光影时建议导出 PDF 或 PNG。特写 SVG 会移除画外路径并裁切跨边界对象。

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

输入可以是目录或单个构型文件；`--preset` 与渲染选项互斥；`--lang`（或环境变量 `MEIA_LANG`）切换中英文帮助。退出码：`0` 全部成功，`1` 有文件失败，`2` 参数错误或没有找到构型文件。不带 `-o` 时，图片输出到结构文件所在目录；`--no-axes` 关闭晶轴方向指示。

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

第三方依赖和已打包前端代码仍遵循各自的许可，详见 [`license/THIRD_PARTY_NOTICES.md`](license/THIRD_PARTY_NOTICES.md)。

问题报告和功能建议请参阅 [`CONTRIBUTING.md`](CONTRIBUTING.md)；安全漏洞请按 [`SECURITY.md`](SECURITY.md) 私下报告。目前暂不接受未经邀请的代码 Pull Request。

Copyright 2026 Xiaomei_974
