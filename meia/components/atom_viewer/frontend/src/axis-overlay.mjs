// 3D 查看器晶轴方向叠加层：几何部分是纯函数，不读取相机也不访问 Plotly。
//
// 输入是 axis-indicator.mjs 中 axisDirections() 的结果（屏幕坐标：x 向右、
// y 向上），输出是局部像素坐标的 SVG 图元（原点在面板左上角，y 向下）。
// 晶轴沿视线时绘制带深度符号的端视标记。布局与 Python renderer.lattice_axes_paths 一致。

export const OVERLAY_SIZE = Object.freeze({ width: 88, height: 92 })

const LABEL_MARGIN = 4
// 标签占位框（14px Arial Bold 小写字母）及其与箭头尖端/标记外缘的间隙。
const LABEL_HALF_WIDTH = 4.5
const LABEL_HALF_HEIGHT = 6
const LABEL_GAP = 4
const HEAD_LENGTH = 8
const HEAD_HALF_WIDTH = 4.9
const END_ON_RING_RADIUS = 8

const SVG_NAMESPACE = "http://www.w3.org/2000/svg"


function isFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value)
}


function isSize(size) {
  return (
    size !== null
    && typeof size === "object"
    && isFiniteNumber(size.width)
    && isFiniteNumber(size.height)
    && size.width > 0
    && size.height > 0
  )
}


// 面板尺寸决定的布局。箭头长度按最坏情况（标签正对箭头方向）推出：
// 尖端 + 间隙 + 标签全高 + 留白 ≤ 面板最短半边，因此任何方向的标签都留在面板内。
export function axisOverlayLayout(size = OVERLAY_SIZE) {
  if (!isSize(size)) {
    throw new TypeError("size must be a {width, height} of positive finite numbers")
  }
  const arrowLength = (
    Math.min(size.width, size.height) / 2
    - LABEL_GAP
    - 2 * LABEL_HALF_HEIGHT
    - LABEL_MARGIN
  )
  return {
    width: size.width,
    height: size.height,
    origin: { x: size.width / 2, y: size.height / 2 },
    arrowLength,
    labelHalfWidth: LABEL_HALF_WIDTH,
    labelHalfHeight: LABEL_HALF_HEIGHT,
    labelGap: LABEL_GAP,
    scale: Math.min(1, arrowLength / 24),
  }
}


// 只接受 axisDirections() 的两种条目；箭头方向归一成单位向量。
function normalizeAxis(direction) {
  if (direction === null || typeof direction !== "object") {
    return null
  }
  const { label } = direction
  if (typeof label !== "string" || label === "") {
    return null
  }
  if (direction.kind === "normal") {
    if (direction.facing !== "toward" && direction.facing !== "away") return null
    return { label, kind: "normal", facing: direction.facing }
  }
  const { dx, dy } = direction
  if (direction.kind !== "arrow" || !isFiniteNumber(dx) || !isFiniteNumber(dy)) {
    return null
  }
  const length = Math.hypot(dx, dy)
  if (length === 0) {
    return null
  }
  return { label, kind: "arrow", dx: dx / length, dy: dy / length }
}


function circle(part, center, radius) {
  return { type: "circle", part, cx: center.x, cy: center.y, r: radius }
}


// 箭杆从原点画到箭头底部，三角箭头收于尖端；局部坐标 y 向下。
function arrowPrimitives(axis, layout) {
  const { origin, arrowLength } = layout
  const ux = axis.dx
  const uy = -axis.dy
  const shaftLength = arrowLength - HEAD_LENGTH
  const tip = {
    x: origin.x + ux * arrowLength,
    y: origin.y + uy * arrowLength,
  }
  const base = { x: origin.x + ux * shaftLength, y: origin.y + uy * shaftLength }
  const nx = -uy
  const ny = ux
  return [
    { type: "line", part: "shaft", x1: origin.x, y1: origin.y, x2: base.x, y2: base.y },
    {
      type: "polygon",
      part: "head",
      points: [
        [tip.x, tip.y],
        [base.x + nx * HEAD_HALF_WIDTH, base.y + ny * HEAD_HALF_WIDTH],
        [base.x - nx * HEAD_HALF_WIDTH, base.y - ny * HEAD_HALF_WIDTH],
      ],
    },
  ]
}


// 标签中心在尖端（或标记外缘）之外，沿方向留出间隙；support 让标签的
// 占位框而不是中心点离开间隙，与二维版 _label_center 相同。
function labelPrimitive(text, [ux, uy], reach, layout) {
  const { origin, labelHalfWidth, labelHalfHeight, labelGap } = layout
  const support = Math.abs(ux) * labelHalfWidth + Math.abs(uy) * labelHalfHeight
  const distance = reach + labelGap + support
  return {
    type: "text",
    part: "label",
    text,
    x: origin.x + ux * distance,
    y: origin.y - uy * distance,
  }
}


// Keep the end-on label on the open side of the triad. A skew cell can have
// more than one end-on axis, in which case each needs its own signed marker.
function normalUnits(arrows, count) {
  const sx = -arrows.reduce((sum, axis) => sum + axis.dx, 0)
  const sy = -arrows.reduce((sum, axis) => sum + axis.dy, 0)
  const length = Math.hypot(sx, sy)
  if (count === 1 && length > 1e-8) return [[sx / length, sy / length]]
  const angle = arrows.length ? Math.atan2(arrows[0].dy, arrows[0].dx) : 0
  return Array.from({length: count}, (_, i) => {
    const theta = angle + Math.PI / 2 + 2 * Math.PI * i / count
    return [Math.cos(theta), Math.sin(theta)]
  })
}

function arrowLabel(axis, arrows, layout) {
  const {dx, dy} = axis
  const label = labelPrimitive(axis.label, [dx, dy], layout.arrowLength, layout)
  // Separate labels tangentially without changing the projected arrow directions.
  for (const other of arrows) {
    if (other === axis || dx * other.dx + dy * other.dy <= 0) continue
    const separation = dx * other.dy - dy * other.dx
    const side = Math.abs(separation) > 1e-8 ? Math.sign(separation) : (other.label > axis.label ? 1 : -1)
    const shift = side * Math.max(0, 7.2 - 16.4 * Math.abs(separation)) * layout.scale
    label.x += dy * shift
    label.y += dx * shift
  }
  return label
}

function normalMark(axis, center, scale) {
  const ring = circle("ring", center, END_ON_RING_RADIUS * scale)
  if (axis.facing === "toward") return [ring, circle("dot", center, 2.85 * scale)]
  const points = [[0,-1.5], [2.4,-3.9], [3.9,-2.4], [1.5,0], [3.9,2.4], [2.4,3.9],
    [0,1.5], [-2.4,3.9], [-3.9,2.4], [-1.5,0], [-3.9,-2.4], [-2.4,-3.9]]
  return [ring, {type: "polygon", part: "cross",
    points: points.map(([x, y]) => [center.x + scale * x, center.y + scale * y])}]
}

// The opaque hub covers the shaft ends, so the front/back mark stays legible.
export function axisOverlayPrimitives(directions, size = OVERLAY_SIZE) {
  if (!Array.isArray(directions)) return []
  const layout = axisOverlayLayout(size)
  if (layout.arrowLength <= HEAD_LENGTH) return []
  const axes = directions.map(normalizeAxis).filter(Boolean)
  if (!axes.length) return []

  const {origin, scale} = layout
  const arrows = axes.filter(axis => axis.kind === "arrow")
  const normals = axes.filter(axis => axis.kind === "normal")
  const primitives = []
  const labels = new Map()
  for (const axis of arrows) {
    for (const part of arrowPrimitives(axis, layout)) {
      primitives.push({...part, axis: axis.label})
    }
    labels.set(axis, arrowLabel(axis, arrows, layout))
  }
  if (!normals.length) primitives.push(circle("origin", origin, 4.6 * scale))
  const units = normalUnits(arrows, normals.length)
  normals.forEach((axis, index) => {
    const [ux, uy] = units[index]
    const offset = normals.length > 1 ? 10 * scale : 0
    const center = {x: origin.x + ux * offset, y: origin.y - uy * offset}
    for (const part of normalMark(axis, center, scale)) {
      primitives.push({...part, axis: axis.label})
    }
    labels.set(axis, {type: "text", part: "label", text: axis.label,
      x: center.x + 16.8 * scale * ux, y: center.y - 16.8 * scale * uy})
  })
  return [...primitives, ...axes.map(axis => labels.get(axis))]
}


// DOM 部分：把图元写进 SVG。只用 createElementNS 与 textContent，类名
// axis-overlay-<part> 交给 styles.css 上色；每次调用都整体替换内容。
export function writeAxisOverlay(svg, primitives, doc = globalThis.document) {
  const fragment = doc.createDocumentFragment()
  for (const primitive of primitives) {
    const element = doc.createElementNS(SVG_NAMESPACE, primitive.type)
    if (primitive.type === "line") {
      element.setAttribute("x1", primitive.x1)
      element.setAttribute("y1", primitive.y1)
      element.setAttribute("x2", primitive.x2)
      element.setAttribute("y2", primitive.y2)
    } else if (primitive.type === "circle") {
      element.setAttribute("cx", primitive.cx)
      element.setAttribute("cy", primitive.cy)
      element.setAttribute("r", primitive.r)
    } else if (primitive.type === "polygon") {
      element.setAttribute(
        "points",
        primitive.points.map(([x, y]) => `${x},${y}`).join(" "),
      )
    } else if (primitive.type === "text") {
      element.setAttribute("x", primitive.x)
      element.setAttribute("y", primitive.y)
      element.textContent = primitive.text
    }
    element.setAttribute("class", `axis-overlay-${primitive.part}`)
    fragment.append(element)
  }
  svg.replaceChildren(fragment)
}
