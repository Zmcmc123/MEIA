import { axisDirections } from "./axis-indicator.mjs"
import { axisOverlayPrimitives, OVERLAY_SIZE } from "./axis-overlay.mjs"
import { cameraToRotationMatrix } from "./camera-state.mjs"

const FIGURE_FONT = '700 14px Arial, "Liberation Sans", "DejaVu Sans", sans-serif'

function circle(ctx, x, y, radius) {
  ctx.beginPath()
  ctx.arc(x, y, radius, 0, 2 * Math.PI)
}

export function annotationLayout(width, axes, count) {
  const available = Math.max(1, width - (axes ? OVERLAY_SIZE.width + 12 : 0) - 24)
  const cols = Math.max(1, Math.floor(available / 64))
  const rows = Math.ceil(count / cols)
  const height = Math.max(axes ? OVERLAY_SIZE.height : 0, rows ? 34*rows + 12 : 0)
  return {height, cols, rows}
}

// Match the fill and ink of the editable 2D triad. Use the same lighting
// direction as the molecular scene for the central sphere.
export const axisColors = {
  a: ["#E88678", "#A63D39"],
  b: ["#60B79E", "#186D5C"],
  c: ["#75A6E3", "#305E9E"],
}

function drawAxes(ctx, primitives) {
  ctx.save()
  ctx.textAlign = "center"
  ctx.textBaseline = "middle"
  ctx.font = FIGURE_FONT
  ctx.lineJoin = "round"
  for (const p of primitives) {
    if (p.part === "origin") {
      const light = ctx.createRadialGradient(p.cx - 1.5, p.cy - 1.7, 0, p.cx, p.cy, p.r)
      light.addColorStop(0, "#FFFFFF")
      light.addColorStop(.45, "#C1D0E0")
      light.addColorStop(1, "#8395AE")
      circle(ctx, p.cx, p.cy, p.r)
      ctx.fillStyle = light
      ctx.fill()
      ctx.strokeStyle = "#344154"
      ctx.lineWidth = 1
      ctx.stroke()
      continue
    }
    const [fill, ink] = axisColors[p.axis ?? p.text]
    if (p.part === "shaft") {
      ctx.beginPath()
      ctx.moveTo(p.x1, p.y1)
      ctx.lineTo(p.x2, p.y2)
      ctx.lineWidth = 4
      ctx.strokeStyle = ink
      ctx.stroke()
      ctx.lineWidth = 2.5
      ctx.strokeStyle = fill
      ctx.stroke()
    } else if (p.type === "polygon") {
      ctx.beginPath()
      for (const [x, y] of p.points) ctx.lineTo(x, y)
      ctx.closePath()
      ctx.fillStyle = ink
      if (p.part === "head") {
        ctx.strokeStyle = ink
        ctx.lineWidth = 1
        ctx.stroke()
        ctx.fillStyle = fill
      }
      ctx.fill()
    } else if (p.part === "ring") {
      circle(ctx, p.cx, p.cy, p.r)
      ctx.fillStyle = ink
      ctx.fill()
      circle(ctx, p.cx, p.cy, p.r * .77)
      ctx.fillStyle = "#FFF"
      ctx.fill()
    } else if (p.part === "dot") {
      circle(ctx, p.cx, p.cy, p.r)
      ctx.fillStyle = ink
      ctx.fill()
    } else {
      ctx.fillStyle = ink
      ctx.fillText(p.text, p.x, p.y)
    }
  }
  ctx.restore()
}

// Share placement with the vector writer, including multi-row legends.
export function annotationGeometry(width, top, camera, axes, legend) {
  const {height, rows, cols} = annotationLayout(width, axes, legend.length)
  const largest = Math.max(.01, ...legend.map(item => item.radius))
  const x0 = axes ? OVERLAY_SIZE.width + 28 : 24
  const y0 = top + (height - rows*34)/2 + 17
  return {
    origin: [8, top + (height - OVERLAY_SIZE.height)/2],
    primitives: axes ? axisOverlayPrimitives(axisDirections(cameraToRotationMatrix(camera), axes)) : [],
    items: legend.map(({radius, symbol, color}, i) => ({
      symbol, color, x: x0 + 64 * (i % cols), y: y0 + 34 * Math.floor(i / cols),
      r: Math.max(1.5, 13 * radius / largest),
    })),
  }
}

// The same routine paints the screen and high-resolution export. The key sits
// in a reserved band, so neither axes nor symbols obscure the molecular scene.
export function drawAnnotations(ctx, width, top, camera, axes, scene, projected, selected) {
  ctx.save()
  ctx.beginPath()
  ctx.rect(0, 0, width, top)
  ctx.clip()
  const marks = new Set(scene.marks)
  for (const p of projected) {
    const picked = selected.has(p.selectionKey ?? p.atomIndex)
    if (!picked && !marks.has(p.row)) continue
    circle(ctx, p.x, p.y, Math.max(5, p.radius + 2.5))
    ctx.strokeStyle = "rgba(255,255,255,.9)"
    ctx.lineWidth = 4
    ctx.stroke()
    ctx.strokeStyle = picked ? "#eb9604" : "#a65e13"
    ctx.lineWidth = 2
    ctx.stroke()
  }
  ctx.restore()
  const {origin, primitives, items} = annotationGeometry(width, top, camera, axes, scene.legend)
  if (axes) {
    ctx.save()
    ctx.translate(...origin)
    drawAxes(ctx, primitives)
    ctx.restore()
  }
  ctx.save()
  ctx.font = FIGURE_FONT
  ctx.textBaseline = "middle"
  items.forEach(({x, y, r, symbol, color}) => {
    circle(ctx, x, y, r)
    const gradient = ctx.createRadialGradient(x-.34*r, y-.36*r, 0, x, y, r)
    gradient.addColorStop(0, "#ffffff")
    gradient.addColorStop(.32, color)
    gradient.addColorStop(1, color)
    ctx.fillStyle = gradient
    ctx.fill()
    ctx.fillStyle = `rgba(0,0,0,${Math.max(0, 1-scene.brightness)})`
    ctx.fill()
    ctx.strokeStyle = "#535965"
    ctx.lineWidth = .85
    ctx.stroke()
    ctx.fillStyle = "#283449"
    ctx.fillText(symbol, x + 18, y)
  })
  ctx.restore()
}
