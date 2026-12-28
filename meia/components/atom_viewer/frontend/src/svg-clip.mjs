// Remove geometry outside the drawing area, including the legend band.
// A clipPath alone hides it on screen but keeps it selectable in editors.
export function clipPolygon(points, width, height) {
  let polygon = points
  for (const [axis, edge, sign] of [["x",0,1], ["x",width,-1], ["y",0,1], ["y",height,-1]]) {
    if (!polygon.length) return []
    const inside = p => (p[axis] - edge) * sign >= 0
    if (polygon.every(inside)) continue
    let a = polygon.at(-1)
    const next = []
    for (const b of polygon) {
      if (inside(a) !== inside(b)) {
        const t = (edge - a[axis])/(b[axis] - a[axis])
        next.push({x:a.x+t*(b.x-a.x), y:a.y+t*(b.y-a.y), [axis]:edge})
      }
      if (inside(b)) next.push(b)
      a = b
    }
    polygon = next
  }
  return polygon
}

// Parametric clipping preserves the dash phase of a partially visible line.
export function clipSegment(a, b, width, height) {
  const dx = b.x - a.x, dy = b.y - a.y
  let start = 0, end = 1
  for (const [x, delta, bound] of [[a.x,dx,width],[a.y,dy,height]]) {
    if (!delta) {
      if (x < 0 || x > bound) return null
      continue
    }
    const t0 = -x/delta, t1 = (bound-x)/delta
    start = Math.max(start, Math.min(t0,t1))
    end = Math.min(end, Math.max(t0,t1))
    if (start >= end) return null
  }
  const at = t => ({x:a.x + t*dx, y:a.y + t*dy})
  return {a:at(start), b:at(end), offset:start*Math.hypot(dx,dy)}
}

export function diskLocation({x,y}, r, w, h) {
  if (x-r >= 0 && y-r >= 0 && x+r <= w && y+r <= h) return "inside"
  const dx = Math.max(-x, 0, x-w), dy = Math.max(-y, 0, y-h)
  return dx*dx + dy*dy >= r*r ? "outside" : "crossing"
}

// Only boundary atoms need a path. Interior atoms remain native circles.
// Keep the maximum chord error below a small fraction of a display pixel.
export function clippedDisk({x,y}, r, w, h) {
  const count = Math.max(24, Math.ceil(Math.PI*Math.sqrt(r/.04)))
  const vertices = Array.from({length:count}, (_,i) => {
    const angle = 2*Math.PI*i/count
    return {x:x+r*Math.cos(angle), y:y+r*Math.sin(angle)}
  })
  return clipPolygon(vertices,w,h)
}
