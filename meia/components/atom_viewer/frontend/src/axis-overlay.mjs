// 3D 查看器晶轴方向叠加层：几何部分是纯函数，不读取相机也不访问 Plotly。
//
// 输入是 axis-indicator.mjs 中 axisDirections() 的结果（屏幕坐标：x 向右、
// y 向上），输出是局部像素坐标的 SVG 图元（原点在面板左上角，y 向下）。
// 画法与 Python 二维指示 renderer.lattice_axes_paths 一致：三个箭头等长、
// 共用原点；存在退化轴时原点画“指向观察者”标记（圆圈内一个点），退化轴
// 的标签沿斜向排在圆圈之外，否则原点只是一个圆点；标签为斜体 a、b、c。

export const OVERLAY_SIZE = Object.freeze({ width: 88, height: 92 })

const LABEL_MARGIN = 4
// 标签保守占位框（12px 斜体字母）及其与箭头尖端/标记外缘的间隙。
const LABEL_HALF_WIDTH = 4.5
const LABEL_HALF_HEIGHT = 6
const LABEL_GAP = 4
const HEAD_LENGTH = 6
const HEAD_HALF_WIDTH = 2.4
const ORIGIN_RADIUS = 1.5
const END_ON_RING_RADIUS = 3.4
const END_ON_RING_STROKE = 1.2
const END_ON_DOT_RADIUS = 0.9
const END_ON_LABEL_DEGREES = [45, 135, -45]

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
    endOnRadius: END_ON_RING_RADIUS + END_ON_RING_STROKE / 2,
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
    return { label, kind: "normal" }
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


// 返回按绘制顺序排列的图元：原点标记、箭杆与箭头、最后是标签。
// 没有可用方向、输入非法或面板小到画不下箭头时返回空数组（叠加层隐藏）。
export function axisOverlayPrimitives(directions, size = OVERLAY_SIZE) {
  if (!Array.isArray(directions)) {
    return []
  }
  const layout = axisOverlayLayout(size)
  if (layout.arrowLength <= HEAD_LENGTH) {
    return []
  }
  const axes = directions.map(normalizeAxis).filter(Boolean)
  if (axes.length === 0) {
    return []
  }

  const { origin, arrowLength, endOnRadius } = layout
  const endOn = axes.filter(axis => axis.kind === "normal")
  const primitives = []
  if (endOn.length === 0) {
    primitives.push(circle("origin", origin, ORIGIN_RADIUS))
  } else {
    primitives.push(circle("ring", origin, END_ON_RING_RADIUS))
    primitives.push(circle("dot", origin, END_ON_DOT_RADIUS))
  }
  for (const axis of axes) {
    if (axis.kind === "arrow") {
      primitives.push(...arrowPrimitives(axis, layout))
    }
  }
  let endOnSlot = 0
  // 标签最后画且按轴序排列：退化轴标签沿 45°、135°、-45° 排在标记外缘之外。
  for (const axis of axes) {
    if (axis.kind === "arrow") {
      primitives.push(labelPrimitive(axis.label, [axis.dx, axis.dy], arrowLength, layout))
    } else {
      const degrees = END_ON_LABEL_DEGREES[endOnSlot % END_ON_LABEL_DEGREES.length]
      endOnSlot += 1
      const angle = (degrees * Math.PI) / 180
      primitives.push(
        labelPrimitive(axis.label, [Math.cos(angle), Math.sin(angle)], endOnRadius, layout),
      )
    }
  }
  return primitives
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
