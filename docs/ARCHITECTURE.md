# MEIA 代码结构（0.12）

MEIA 用 ASE 读取原子构型，在 Streamlit 中提供三维交互，并把当前视角渲染为二维扁平风格图形（SVG / PNG / PDF）。应用、批处理命令行和测试共用同一条渲染路径：

```
构型文件 ──io.read_structure（格式、坐标、元素校验）──► ASE Atoms

meia.style / meia.state  ◄── meia.presets（.meia.json 严格读写）──► 默认风格、预设、工作状态快照
        │  initial_state → merge_portable_style_for_structure → resolve_render_context
        ▼
meia.render_topology   成键（bond_rules）、周期展开（periodic_display）、氢键候选（hydrogen_bonds）
        │               会话内按 TopologyKey 缓存；颜色、半径、隐藏原子、相机变化不触发重建
        ▼  compose_render_context
RenderContext ──► meia.renderer.render_2d（projection → geometry → Matplotlib）
               └─► meia.viewer.create_3d_figure（Plotly）→ components/atom_viewer（iframe 前端）
               └─► meia.export（导出与 SVG 分组）/ meia.preview（2D 预览与大体系策略）
```

## 模块

| 模块 | 职责 |
| --- | --- |
| `app.py` | Streamlit 页面：上传与导入、侧栏、三维组件、二维预览与下载 |
| `meia/io.py` | 读取构型（ASE + LAMMPS 原子风格识别），校验坐标有限性与元素 |
| `meia/style.py` | 风格与设置模型：通用风格、尺寸档案、原子选择、数值边界 `LIMITS` |
| `meia/state.py` | 可视化状态、渲染上下文与渲染配置的解析 |
| `meia/presets.py` | `.meia.json` 严格读写（声明式编解码）、默认风格加载 |
| `meia/workspace.py` | 活动结构、快照导入状态 |
| `meia/bond_rules.py` | 普通键：元素对距离规则、具体原子例外、周期偏移 |
| `meia/hydrogen_bonds.py` | O–H···O 氢键候选与显示实例 |
| `meia/periodic_display.py` | 周期显示：商图展开、副本实例、诊断提示 |
| `meia/interface_surface.py` | 气液界面表面（数密度等值面或表层原子拟合） |
| `meia/render_topology.py` | 拓扑缓存：只随影响连接性的输入重建 |
| `meia/projection.py` | 正交投影与深度排序 |
| `meia/renderer.py` | 二维扁平风格的 Matplotlib 渲染 |
| `meia/viewer.py`、`meia/view_state.py` | 三维 Plotly 图、组件桥、相机状态与事件校验 |
| `meia/export.py`、`meia/preview.py` | 图形导出（可编辑 SVG 分组）、二维预览与大体系策略 |
| `meia/sidebar.py` | 侧栏表单 |
| `meia/i18n.py`、`meia/locales/` | `zh-CN` 与 `en` 文案 |
| `meia/batch.py` | 命令行批处理 |
| `meia/components/atom_viewer/` | 三维交互前端（Vite 构建，`dist/` 随仓库分发） |

## 约定

- **JSON 契约**：`.meia.json` 使用 `schema_version: 7`，未知键、缺失键、重复键、类型错误、非有限数值一律拒绝；`meia_version` 记录生成版本，格式为 `X.Y.Z`，与运行版本不一致时只在界面提示。
- **界面语言**只支持 `zh-CN` 与 `en`，语言状态不进入可视化状态 JSON、还原或工作状态。
- **渲染路径唯一**：`render_2d` 与 `create_3d_figure` 只接受已解析的 `RenderContext`。
- **大体系**：拓扑按会话缓存，下载用的 JSON 按状态指纹缓存；二维预览在大体系下改为手动刷新。
- **验证**：`python -m compileall -q app.py meia tests && python -m pytest -q`；前端改动后运行 `npm test && npm run build` 并提交 `dist/`。
