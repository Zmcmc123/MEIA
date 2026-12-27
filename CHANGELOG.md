# Changelog

## 许可变更（2026-12-27）

- 许可证由 PolyForm Noncommercial 1.0.0 改为 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE.md)（SPDX：`LicenseRef-MITNC-1.0`）：任何人都可以自由使用、修改、分发和销售，包括商业用途，无需单独授权；Anthropic, PBC 及其关联方、代其行事的人员与其运营的模型和爬虫（包括 Claude）不在授权范围内。
- 删除商业授权说明（`license/COMMERCIAL.md`）与商业授权 Issue 模板。此前的提交与版本仍按原许可发布。

## 0.12.0（2026-12-20）

以“通用的扁平化风格原子构型可视化软件”为目标做的一次精简重构：在保持 `.meia.json`（schema v7）契约与渲染输出不变的前提下减少代码与测试，并修复代码审查发现的问题。JSON 文件与导出图形无需迁移。

### 性能

- 周期展开与连通分量改为线性实现：4000 原子非周期链 6.0 s → 0.11 s，4 万原子周期链 697 s → 1.2 s，2 万个孤立原子 5.1 s → 0.2 s。
- 隐藏原子、修改氢键例外不再触发拓扑重建；原子半径按唯一元素解析。
- 风格预设与工作状态快照的下载内容按状态指纹缓存，不再每次界面刷新都重建（15 万原子每次约 1.5 s）。
- “还原到最近应用的风格”不再做一次随即丢弃的全量解析（1.9 万原子约 7.5 s）。
- `python -m meia.batch --help` 约 3.6 s → 0.08 s，且不再输出 Streamlit 警告。

### 修复

- 平移三维视角后，二维投影方向与三维画面不一致。
- 不可转换的相机（如 eye 为原点、up 与视线平行）现在在导入时拒绝，不再让页面持续报错。
- 预设里合法但超出控件范围的取值（如 `dpi: 2400`）不再让侧栏每次刷新都崩溃；清空数字输入框不再报错。
- 还原后旧的框选事件不再被重放；应用预设后预设视角不再被上一次的相机事件覆盖。
- 应用快照后可通过“返回本会话上传的构型”回到原构型；取消导入后重选同一文件有明确反馈与重试入口。
- 导出失败时保留二维预览、显示真实原因并提供重试，不再每次刷新都重新渲染。
- 读取阶段校验坐标与晶胞的有限性，拒绝虚拟原子 `X`，LAMMPS `charge` 与 `molecular` 风格按 `Masses` 段判别，并修正 ASE 3.22 不读 `Masses` 导致元素错位的问题。
- 零长度晶胞矢量按非周期处理并提示；多个周期块时桥键不再被静默切断。
- 氢键供体改用独立的几何判据（O–H ≤ 1.3 Å），不再因 O–H 稍长或调整普通键规则而消失。
- 多层站点的“表层原子拟合”表面直接拒绝并提示改用其他分组，不再产生数百 Å 的假表面。
- 预设元数据：`created_at` 接受 `Z` 后缀，`color_strengths` 重复原子报错，`source_name` 限定为普通文件名，`meia_version` 校验为 `X.Y.Z`。
- 化学键设置错误显示具体原因；导出 SVG 的内部 id 稳定，同一输入的文件字节一致。
- 批处理：空目录退出码为 2，`--preset` 与渲染选项冲突时报错，非法 `--rotation` 给出含原始值的提示。

### 变更

- 公开入口签名：`render_2d(atoms, render_context, *, fig=None, ax=None)`、`create_3d_figure(atoms, render_context, *, camera, uirevision, selected_atom_indices, figure_messages)`；`batch_process` 不再接受 `config`。
- 删除旧的简单渲染接口（`find_bonds`、`initialize_bond_settings`、`pipeline` 模块）与包内开发脚本（`benchmark_large_system`、`generate_default_style`、`regenerate_visualization_example`、`check_public_docs`）。
- 侧栏按钮“一键还原初始配置”改名为“还原到最近应用的风格”，还原基准包含工作状态快照。
- 批处理命令行支持单个构型文件、`--lang` / `MEIA_LANG` 中英文帮助；退出码 0 全部成功、1 有文件失败、2 参数错误或没有构型文件。
- SciPy 成为直接声明的依赖（此前只作为 ASE 的依赖被间接使用）。

## 0.11.0 及更早

见 [`docs/SPEC.md`](docs/SPEC.md) 的决策记录与 Git 历史。
