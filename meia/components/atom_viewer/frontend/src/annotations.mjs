import { axisDirections } from "./axis-indicator.mjs"
import { axisOverlayPrimitives, OVERLAY_SIZE } from "./axis-overlay.mjs"
import { cameraToRotationMatrix } from "./camera-state.mjs"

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

function drawAxes(ctx, directions) {
  ctx.save()
  ctx.fillStyle = ctx.strokeStyle = "#303747"
  ctx.textAlign = "center"
  ctx.textBaseline = "middle"
  ctx.font = "italic 13px sans-serif"
  for (const p of axisOverlayPrimitives(directions)) {
    if (p.type === "line") {
      ctx.beginPath()
      ctx.moveTo(p.x1, p.y1)
      ctx.lineTo(p.x2, p.y2)
      ctx.lineWidth = 1.5
      ctx.stroke()
    } else if (p.type === "polygon") {
      ctx.beginPath()
      p.points.forEach(([x,y]) => ctx.lineTo(x,y))
      ctx.fill()
    } else if (p.type === "circle") {
      circle(ctx, p.cx, p.cy, p.r)
      ctx.lineWidth = 1.2
      if (p.part === "ring") ctx.stroke()
      else ctx.fill()
    } else ctx.fillText(p.text, p.x, p.y)
  }
  ctx.restore()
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
    const picked = selected.has(p.atomIndex)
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
  const {height, rows, cols} = annotationLayout(width, axes, scene.legend.length)
  if (axes) {
    ctx.save()
    ctx.translate(8, top + (height - OVERLAY_SIZE.height)/2)
    drawAxes(ctx, axisDirections(cameraToRotationMatrix(camera), axes))
    ctx.restore()
  }
  ctx.save()
  ctx.translate(axes ? OVERLAY_SIZE.width + 28 : 24, top + (height - rows*34)/2 + 17)
  ctx.font = "500 14px sans-serif"
  ctx.textBaseline = "middle"
  const largest = Math.max(.01, ...scene.legend.map(item => item.radius))
  scene.legend.forEach(({radius, symbol, color}, i) => {
    const x = 64 * (i % cols), y = 34 * Math.floor(i / cols)
    const r = Math.max(1.5, 13 * radius / largest)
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
