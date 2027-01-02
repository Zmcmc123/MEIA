# MEIA 代码结构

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
               └─► meia.viewer.create_3d_figure → components/atom_viewer（WebGL 2 实例化绘制）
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
| `meia/workspace.py` | 活动结构、已上传和待确认的构型、快照导入状态 |
| `meia/workspace_cache.py` | 每个结构最新的工作状态 JSON、缓存目录和来源标签、会话内的轨迹索引引用 |
| `meia/bond_rules.py` | 普通键：元素对距离规则、具体原子例外、周期偏移 |
| `meia/hydrogen_bonds.py` | O–H···O 氢键候选与显示实例 |
| `meia/periodic_display.py` | 周期显示：商图展开、副本实例、诊断提示 |
| `meia/species.py` | 对有限成键分量匹配分子与离子模板，按类别保存每个成员的源原子编号 |
| `meia/interface_surface.py` | 气液界面表面（数密度等值面或表层原子拟合） |
| `meia/render_topology.py` | 拓扑缓存：只随影响连接性的输入重建 |
| `meia/projection.py` | 正交投影与深度排序 |
| `meia/renderer.py` | 二维扁平风格的 Matplotlib 渲染 |
| `meia/viewer.py`、`meia/view_state.py` | 三维实例数据、组件桥、相机状态与事件校验 |
| `meia/export.py`、`meia/preview.py` | 图形导出（可编辑 SVG 分组）、二维预览与大体系策略 |
| `meia/sidebar.py` | 侧栏表单 |
| `meia/i18n.py`、`meia/locales/` | `zh-CN` 与 `en` 文案 |
| `meia/batch.py` | 命令行批处理 |
| `meia/components/atom_viewer/` | 三维交互前端（Vite 构建，`dist/` 随仓库分发） |

## 约定

- **JSON 契约**：`.meia.json` 使用 `schema_version: 7`，未知键、缺失键、重复键、类型错误、非有限数值一律拒绝；`meia_version` 记录生成版本，格式为 `X.Y.Z`，与运行版本不一致时只在界面提示。
- “文件”在确认导入结构或快照、选择缓存时先校验目标，再用 `cached_download_bytes` 序列化旧工作区。缓存沿用 v7，`name` 保存显示标签，`structure.source_name` 仍为文件名。临时文件写入、同步后在同一目录用 `os.replace` 替换，失败时不激活目标。下拉切换从磁盘重新解析目标 JSON，复用快照校验和激活流程。
- 缓存文件名由本机选择的文件路径摘要生成。普通上传使用源文件名与初始构型身份或整条轨迹内容摘要，手填文件夹名只用于显示。编辑晶胞、切帧和从缓存恢复沿用该键。完整路径不写入快照。仅直连本机的桌面会话使用系统用户缓存目录，可用 `MEIA_CACHE_DIR` 指定根目录，工作快照放在其 `workspaces` 子目录。其他会话各用独立临时目录。轨迹索引只在当前会话内复用。
- **界面语言**只支持 `zh-CN` 与 `en`，语言状态不进入可视化状态 JSON、还原或工作状态。
- **渲染路径唯一**：`render_2d` 与 `create_3d_figure` 只接受已解析的 `RenderContext`。
- 静态构型的 `compose_render_context` 在氢键实例化后调用 `complete_forced_bonds`，为尚无显示实例的局部强制显示键补入缺失的周期镜像。镜像仅进入当前上下文的 `PeriodicDisplay`，不改变缓存的拓扑、物种或氢键。轨迹查看与动画导出使用固定的实例行序，跳过此步骤。
- `cell_periodic.wrap_into_cell` 和 `unwrap_bonded_groups` 独立进入拓扑缓存键。移回主晶胞时，原子 i 的初始晶格平移为 wᵢ，拓扑边 i→j 的偏移 O 换算成 O + wᵢ − wⱼ。展开后将额外位移与 wᵢ 相加得到 `base_image_shifts`。普通键与氢键的实例仍按源偏移匹配，工作状态快照保留源坐标。
- `RenderTopology.species` 从 `periodic_topology_bonds` 派生。沿闭合路径传播晶格位移后出现非零残差的连通分量属于周期网络。剩余分量按元素及各原子的直接邻居匹配模板。侧栏取当前拓扑缓存，按类别将成员展开为源索引后复用原子操作。工作状态快照只保存选中的源索引，类别按构型和成键规则重新计算。界面曲面的水氧筛选仍采用它自己的几何条件。
- **大体系**：拓扑按会话缓存，下载用的 JSON 按状态指纹缓存；二维预览在大体系下改为手动刷新。
- **验证**：`python -m compileall -q app.py meia tests && python -m pytest -q`；前端改动后运行 `npm test && npm run build` 并提交 `dist/`。

## 三维显示和导出

- 晶轴指示使用原子的旋转矩阵。面内投影长度低于轴长的 12% 时，旋转后的深度正值画 ⊙，负值画 ⊗。晶轴和元素图例统一使用正体 Arial Bold。2D 由 `meia/renderer.py` 生成可编辑的 `meia-lattice-axes` 矢量分组，3D 的屏幕和 PNG 由 `annotations.mjs` 使用相同的标记和配色。
- `interface_surface.build_surface` 对源晶胞中的参与原子计算高度场。保留 v7 字段 `svg_detail`，由它决定 `RenderContext.surface` 的网格精度。2D、WebGL 和导出共用这份网格，简化时保留穿点位置和等密度面空洞边界。覆盖率和穿点残差按简化前的高度场计算。
- Python 的 `create_3d_figure` 保留图对象接口。组件从同一份 `RenderContext` 取得原子副本、源编号、球面裁剪后的键中点、氢键、晶胞与曲面。只向前端发送绘制需要的数据。浏览器使用 WebGL 2 的实例球、分色圆柱和按深度排序的半透明网格。
- `meia/measurements.py` 用 ASE 约化周期晶格并传递周期子空间的对偶基。`measurement.mjs` 对可见实例的三维坐标求距离和夹角，最小镜像模式下比较约化晶格的相邻平移。`measurement-tools.mjs` 在当前浏览器会话中按构型保存记录编号、有序源索引与晶胞偏移、最小镜像开关和显示状态。`measurement-marks.mjs` 共用一套 3D 屏幕和导出标注布局。
- “应用当前视角”将相机、取景和当前可见的完整测量记录一并提交。Python 先校验事件身份、实例与几何，再把标注保存在当前构型的会话中。实例暂时不可见时，2D 跳过相关记录。预览与导出共用 `render_2d`，先计算三维几何，再投影到已应用视角。
- “导出图片时包含可见的测量标注”仅作用于图片下载。带标注的 2D 请求按一次性请求 ID 取得下载时的可见记录，校验预览指纹和原子实例。双图下载使用同一份记录。预览与下载分别按各自的测量记录匹配缓存，标注一致时可共用一次渲染。测量与导出开关不进入 v7 JSON。
- 3D 基础色与 2D 分开。具体原子颜色在两套元素色之上生效。着色完成后，原子及其半键只进行一次向白色的混合。已降低强度的原子使用其绝对强度，手动改色或选中时保留原色，其余按相机深度淡化。氢键有手动强度时沿用参与原子的最小强度。2D 预览缓存忽略仅影响 3D 的字段。
- `meia/depth_fade.py` 提供共同的场景边界和淡化曲线。两种视图都沿相机深度按原子中心取值，轴向厚度小于 3 Å 时逐步降低淡化量。WebGL 对键和曲面逐片元着色，2D 按相连原子为半键着色，按氢键中点和三角形重心淡化氢键与曲面，以保留可编辑的矢量分组。
- 点选和框选使用源索引与 `replica_translation` 标识副本，独立于可见行号。组件事件 `atom_replicas` 与工作快照 `atom_selection.selected_replicas` 只为选中了镜像的源原子附加 `[index, a, b, c]` 列表，同时选中主副本时也列出其零偏移。未列出的已选编号指向主副本。
- `hidden_atoms[].replica` 记录相对周期整理后基础像的整数平移，缺省时沿用旧快照的全副本隐藏语义。渲染在拓扑缓存之外过滤对应原子、普通键和氢键，补齐强制键时跳过已隐藏的端点。侧栏按当前分数坐标与基础像平移计算所在晶胞，轨迹切帧时保留副本身份。
- 工作状态快照的可选字段 `atom_selection.fade_exempt_indices` 使用零基源原子索引，独立于当前选区，不进入风格预设。渲染时映射到所有可见周期副本及对应半键。免淡化只关闭随深度增加的白色混合，保留手动强度和光照。
- 2D 预览在 HTML 图片元素上设置白色底，不改动 PNG 的透明通道或导出画布。
- `interface_surface._Slab` 处理 a、b 周期的满秩晶胞。以朝向 c 的 ab 面单位法向 n 定义高度，面内面积为 |a × b|，法向周期为 c · n。取景和曲面共用这套几何约定。气液特写优先使用已显示曲面的中位高度，否则按水层分位数与气侧空隙估计。固液特写查找水层下方密集的基底原子。`viewReasons` 向特写按钮传递不可用的原因。估算仅用于取景。
- 生成曲面时，跨 c 边界的原子沿完整的 c 矢量展开。面内网格使用沿 a、b 的分数坐标乘以对应边长。等密度计算按实际网格体积归一化，以倒空间度量做各向同性高斯平滑。c 倾斜且周期时，逆变换中逐层校正面内相位，沿法向寻找气侧交点。穿点模式在周期核中计入面内夹角。曲面顶点回到笛卡尔坐标后参与着色、显示和导出。
- 左侧下载按已应用格式和视图开关发出一次性请求。单视图下载原文件，双视图通过 `fflate` 打包。快捷按钮明确指定格式，保留表单值。2D 在请求时按预览键与格式缓存一份 Matplotlib 导出结果，通过组件传递二进制数据。
- 3D PNG 与 PDF 使用 `image-export.mjs` 分块渲染当前视窗，长边像素为 8 × DPI。PNG 写入 pHYs，PDF 按物理尺寸嵌入 WebGL 位图。2D 由 `svg_clip.py` 在语义分组后裁切缩放视窗中的路径。
- 3D SVG 共用相机、分块尺寸和 WebGL 着色器。`webgl.mjs` 依次读取原子、键与曲面，层间仅清空颜色缓冲，保留深度测试。`svg-lighting.mjs` 从近到远分配球体可见像素，按透明度合成公式拆出高光、阴影和轮廓。`svg-export.mjs` 将这些局部 PNG 与对应的矢量底色编组，键与曲面以透明 PNG 单独叠放，晶轴和图例仍是矢量。位图按已应用 DPI 渲染，所有结构层裁至取景窗口。
- 相机确认事件向 2D 同步方向与可选的取景窗口。工作状态快照的 `viewport` 记录世界坐标原点、相机平面平移及宽高（Å），风格预设不携带构型专属的裁切。2D 保持等比例，按同一窗口裁切结构图层，图例和晶轴独立排版。全景恢复自动取景。图例和晶轴使用与预览相同的布局，临时选区轮廓不写入文件。
- 风格和快照沿用 schema v7。可选的 `atoms.element_colors_3d` 只记录颜色覆盖，`atoms.brightness_3d`、`atoms.depth_fade` 和 `atoms.show_legend` 默认分别为 0.97、0.93 和 true。导出目标开关仅属于当前页面。

## MD 轨迹

- `meia/trajectory/picker.py` 仅为本机回环地址直接连接的桌面会话打开系统文件窗口。由系统对话框返回文件，浏览器或 JSON 不能指定服务器路径。可选共享目录仍由 `MEIA_TRAJECTORY_DIR` 指定。
- `meia/trajectory/snapshot.py` 定义工作状态快照可选的 `trajectory` 字段。保存文件名、SHA-256、帧总数、当前帧、按类型编号升序的元素、时间步、晶胞覆盖和播放设置。帧号与区间内部从 0 开始。导入时复用已匹配的索引，或请用户重新选择原文件。确认后检查原文件、晶胞步数和恢复帧的结构身份，再用新的会话令牌激活。单帧恢复仅使用内嵌的 `structure`。
- 启用曲面且未勾选流畅播放时，播放窗口最多 48 帧。读取旧快照时仅校验并忽略原有布尔字段 `interface_surface.animate`。流畅播放跳过网格计算、传输和显示。切换导致网格有无变化时重新预取，避免混用缓存。复用 `build_surface`，等密度网格上限为 32 × 32 × 96，输出网格最长边目标为 12 段。保留缺口边界和穿点拟合站点。坐标块后按帧存储普通键端点、float32 曲面顶点和 int32 三角面。没有有效曲面的帧会清除网格，暂停和导出静态图仍使用静态精度。

- `meia/trajectory/readers.py` 建立文本帧的字节范围及元数据索引。扫描时增量计算 SHA-256。上传内容由会话保留，本地文件按索引定位读取。每个读取器最多缓存 12 个解码帧，随原子数降低上限。XYZ 以行序为默认身份，PDB 和 LAMMPS 按编号排序，读取时验证原子数、编号集合及元素。LAMMPS 保留盒原点并把坐标相对化。
- `meia/trajectory/mapping.py` 在本机直连时读取所选轨迹同目录的小型 LAMMPS 输入文件，只识别字面元素列表，跳过符号链接。手动上传的 data 文件优先于输入文件，输入文件冲突时不回填会话默认值。只有用户确认后才应用映射。
- `meia/trajectory/controls.py` 提供映射、晶胞和提取。静态结构与轨迹共用 `CellOptions` 及现有的周期显示表单。源原子保持不变，晶胞转换作用于副本。工作状态快照嵌入当前帧的元素、坐标、晶胞和周期性，沿用 schema v7。批处理仍通过 `read_structure` 读取单个构型。
- `ActiveWorkspace.view_id` 在同一条轨迹内稳定，`structure_id` 继续按实际坐标、元素、晶胞和周期性区分拓扑与预览缓存。组件修订附带帧号与结构身份。切帧后按源编号和所选晶胞副本更新测量镜像。过期请求和旧组件事件按令牌或修订拒绝。
- `meia/trajectory/channel.py` 在本机直连时复用 Streamlit 的 Tornado 端口。组件按临时令牌和帧号请求窗口，服务端核对会话、直连地址和窗口大小。工作线程使用独立的解码缓存和相同的 `coordinate_window`，不读取 Streamlit 会话状态。响应为 4 字节小端头长度、对齐的 JSON 元数据和原始二进制窗口。读取器由当前组件持有，服务端仅弱引用。远程连接或通道不可用时回退到组件事件。
- `meia/trajectory/playback.py` 用 Streamlit fragment 隔离回退帧请求和当前帧输出。播放从浏览器启动，释放滑块或暂停后提交帧号，更新完整的 `RenderContext` 和提取入口。二维预览按请求生成。侧栏显示统计所用的帧号，暂停后可单独发起侧栏刷新。
- 初次加载和侧栏设置生效时，暂停画面直接使用当前帧的 `RenderContext`。拖动时按需读取目标帧。播放时按方向和步长预取，前方没有缓存时先请求最多 4 帧，继续播放时按可用缓存和每帧耗时调整批量，每批最多 64 帧。
- 拖动预览和两种播放模式共用小端 float32 源坐标，复用当前渲染上下文的可见行、源编号、晶胞副本和样式。按需附加周期像偏移和 int32 键端点行号，各帧共用相同的晶胞几何与测量基。一个窗口最多 512 帧和 256,000 个原子位置，单帧超过预算时仅取一帧。浏览器额外保留至多 128 帧，且不超过另一个窗口。完整构型和文件导出始终回到原始精度。
- `meia/trajectory/motion.py` 复用普通键距离搜索和周期组中心算法，沿用已应用的规则，处理大小分子与跨边界链。新匹配的元素对若最短距离超过默认长键阈值，按现有规则跳过绘制和周期整理。其余新匹配、原子例外、多个副本或周期环冲突仍走完整的普通键拓扑。播放和拖动均跳过氢键搜索，保留所有可见原子。仅在动态选择物种时计算物种成员。暂停或松手后按已应用设置解析当前帧的氢键与曲面。
- `trajectory-player.mjs` 用 requestAnimationFrame 合并拖动和控制播放节奏。整批数据的到达时间用于平滑调整帧间隔，不跳过所选步长对应的帧。`webgl.mjs` 请求高性能 WebGL2 上下文，仅在流畅模式下为每个原子绘制两个三角形，在片元着色器计算轮廓和球面深度，原子与普通键采用无实时光照的纯色。默认以 30 FPS 为目标，播放、静止和导出共用球体和圆柱网格、邻接遮蔽与光照着色器。设备名称来自浏览器公开的 WebGL 渲染器信息。
- 普通键与氢键的候选搜索复用 `distance_neighbors`。64 个原子以上的非周期构型和满足唯一镜像条件的正交盒用 SciPy cKDTree 生成候选，并用源坐标复算距离及周期偏移。小体系、斜晶胞和可能命中多个镜像的盒子使用 ASE。

### 轨迹分析和动画

- `trajectory/panels.py` 在独立 fragment 中按需计算曲线和打包 EXTXYZ。跟踪参数和最新曲线按工作区区分，保持 v7 工作状态和语言契约。分析使用 `trajectory/analysis.py`，直接读取源原子和每帧应用的 CellOptions，忽略显示用的平移、隐藏和副本。
- 距离与角度可用 ASE 最小镜像。RDF 统计半开球壳中的有向原子对，每帧以 `V / [N_A (N_B − δ_AB) ΔV_shell]` 乘以配对数再等权平均。正交轴对齐盒使用 cKDTree，斜晶胞分行计算最小镜像。数密度按分数坐标分箱，以各帧层体积归一化。无完整晶胞时两次顺序扫描确定共同范围并计算线密度。
- `trajectory/motion.py` 从普通键搜索中提取带偏移的 PeriodicLink，复杂体系复用完整拓扑。两者调用同一个有限连通分量识别器。坐标窗口只附加匹配的源原子编号。`tracking.mjs` 记录有限长度的轨迹线，使用测量模块的最小镜像判断跨界。相机跟随只改变当前绘制的取景中心。
- `movie.mjs` 在本机直连时使用同端口 WebSocket。每个任务校验会话、令牌、回环地址、帧号和尺寸，每个会话同时只接受一个任务。逐帧应答限制待处理帧数。三维帧由现有 WebGL 播放器合成，二维帧由 `trajectory/movie.py` 复用 RenderContext 和 render_2d 绘制。按需预览回传 PNG。动画使用固定参数调用 FFmpeg，PNG 序列直接打包。任务结束或断开后清理临时目录。下载按块返回，浏览器保留已编码的文件直至替换。
