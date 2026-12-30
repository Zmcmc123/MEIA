import {minus, projectPoint} from "./scene.mjs"
import {minimumImage} from "./measurement.mjs"

export function primaryPoint(scene, index) {
  if (index == null) return null
  let first = null
  for (let row = 0; row < scene.source.length; row++) {
    if (scene.source[row] !== index) continue
    first ??= scene.points[row]
    if (!scene.replicas[row].some(Boolean)) return scene.points[row]
  }
  return first
}

export class TrackingHistory {
  paths = new Map()
  record(scene, md, item) {
    const {tracking, token} = md ?? {}
    const index = item?.index
    const delta = index-this.last
    if (!tracking?.trails.length || token !== this.token || (delta && delta !== item.stepBy)) {
      this.paths.clear()
    }
    this.token = token
    this.last = index
    this.origin = primaryPoint(scene, tracking?.follow)
    for (const atom of tracking?.trails ?? []) {
      const point = primaryPoint(scene, atom)
      if (!point) continue
      const path = this.paths.get(atom) ?? []
      if (delta === 0) path.pop()
      const previous = path.at(-1)
      const d = previous && minus(point, previous.point)
      const jump = d && Math.hypot(...minus(d, minimumImage(d, scene.measurementCell))) > 1e-6
      path.push({point, jump})
      if (path.length > tracking.length) path.shift()
      this.paths.set(atom, path)
    }
  }

  draw(ctx, view, w, h) {
    if (!this.paths.size) return
    ctx.save()
    ctx.beginPath()
    ctx.rect(0, 0, w, h)
    ctx.clip()
    ctx.lineJoin = ctx.lineCap = "round"
    let n = 0
    for (const path of this.paths.values()) {
      ctx.beginPath()
      path.forEach(({point, jump}, i) => {
        const {x, y} = projectPoint(point, view, w, h)
        if (!i || jump) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      })
      ctx.strokeStyle = "rgba(255,255,255,.85)"
      ctx.lineWidth = 4
      ctx.stroke()
      ctx.strokeStyle = ["#087f85", "#c05224", "#7459bf", "#2473ba"][n++ % 4]
      ctx.lineWidth = 2
      ctx.stroke()
    }
    ctx.restore()
  }
}
