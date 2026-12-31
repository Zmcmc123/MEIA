import { cameraToRotationMatrix, normalizeCamera } from "./camera-state.mjs"

export const plus = (a, b) => a.map((v, i) => v + b[i])
export const minus = (a, b) => a.map((v, i) => v - b[i])
export const mult = (a, k) => a.map(v => v * k)
export const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
export const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
export const unit = a => mult(a, 1 / (Math.hypot(...a) || 1))
const group = ([x, y, z]) => ({x, y, z})
const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)

export function closeupCamera(view) {
  return normalizeCamera({eye: group(view.eye), up: group(view.up)})
}

export function frame(bounds, camera, crop, w, h) {
  const rotation = cameraToRotationMatrix(camera)
  const [right, up, eye] = [0, 1, 2].map(j => rotation.map(row => row[j]))
  const size = axis => Math.max(.01, dot(bounds.span, axis.map(Math.abs)))
  const fullHeight = Math.max(size(up), size(right) * h / w) * 1.08
  const height = (crop.span || fullHeight) / crop.zoom
  const origin = crop.origin ?? bounds.origin
  const depthRange = Math.max(1, size(eye))
  return {
    matrix: rotation.flat(), right, up, eye, origin, pan: crop.pan, height,
    width: height * w / h, depthRange,
    clip: depthRange + Math.abs(dot(minus(origin, bounds.origin), eye)) + 2,
  }
}

// Physical units keep the same field of view at any image resolution.
// A null viewport restores automatic fitting for the full structure.
export function viewportForFrame(view, crop) {
  if (crop.span == null && crop.zoom === 1 && crop.pan.every(x => x === 0)) return null
  const {origin, pan, width, height} = view
  return {origin, pan, width, height}
}

export function viewportMatches(a, b) {
  if (!a || !b) return !a && !b
  const values = v => [...v.origin, ...v.pan, v.width, v.height]
  const right = values(b)
  return values(a).every((n, i) => Math.abs(n - right[i]) <= 1e-8)
}

export function projectPoint(p, view, w, h) {
  const scale = w / view.width
  const offset = minus(p, view.origin)
  return {
    x: w/2 + (dot(offset, view.right) + view.pan[0]) * scale,
    y: h/2 - (dot(offset, view.up) + view.pan[1]) * scale,
    depth: dot(offset, view.eye) * scale,
  }
}

export function projectAtoms(scene, view, w, h) {
  const scale = w / view.width
  return scene.points.map((p, i) => {
    const point = projectPoint(p, view, w, h)
    // Depth and sphere radius must share units for front-surface picking.
    point.radius = scene.radii[i] * scale
    point.atomIndex = scene.source[i]
    if (scene.selectionKeys) point.selectionKey = scene.selectionKeys[i]
    point.row = i
    return point
  })
}

// Hit-test the front surface, not a hidden atom whose projected centre is closer.
export function pickAtom(projected, x, y, padding = 4) {
  let hit = null, front = -Infinity
  for (const atom of projected) {
    const rr = atom.radius ** 2 - (atom.x-x)**2 - (atom.y-y)**2
    if (rr < 0 && rr < atom.radius ** 2 - (atom.radius + padding) ** 2) continue
    const z = atom.depth + (rr < 0 ? -1e10 + rr : Math.sqrt(rr))
    if (z > front) { front = z; hit = atom }
  }
  return hit
}

// A negative material value delegates fading to the camera. Otherwise the
// value is the user's absolute strength, applied exactly once after shading.
export function materialStrength(scene, i, selection) {
  const strength = scene.strengths[i]
  if (scene.protected[i] || strength < 1) return strength
  return selection.has(scene.selectionKeys?.[i] ?? scene.source[i]) ? 1 : -1
}

export function instanceBuffers(scene, selection) {
  const balls = [], rods = []
  const neighbours = new Map()
  const colors = scene.colors.map(rgb)
  const strengths = scene.points.map((_, i) => materialStrength(scene, i, selection))
  const zero = [0,0,0]
  function connect(i, j) {
    if (!neighbours.has(i)) neighbours.set(i, [])
    const directions = neighbours.get(i)
    if (directions.length < 2) directions.push(unit(minus(scene.points[j], scene.points[i])))
  }
  function bond(a, b, radius, color, strength) {
    const axis = minus(b, a)
    if (radius <= 0 || Math.hypot(...axis) < 1e-9) return
    const direction = unit(axis)
    const u = mult(unit(cross(direction, Math.abs(direction[2]) < .93 ? [0,0,1] : [0,1,0])), radius)
    const v = cross(direction, u)
    rods.push(...a, ...u, ...v, ...axis, ...color, strength, 0, ...zero, ...zero)
  }
  for (const [i, j, mid] of scene.bonds) {
    if (!scene.smoothPlayback) {
      connect(i, j)
      connect(j, i)
    }
    // Extend into the spheres to avoid cracks at oblique viewing angles.
    bond(scene.points[i], mid, scene.bondRadius, colors[i], strengths[i])
    bond(mid, scene.points[j], scene.bondRadius, colors[j], strengths[j])
  }
  scene.points.forEach((p, i) => {
    const r = scene.radii[i], [a = zero, b = zero] = neighbours.get(i) ?? []
    balls.push(...p, r,0,0, 0,r,0, 0,0,r, ...colors[i], strengths[i], 1, ...a, ...b)
  })
  const ordinary = rods.length / 23
  for (const [a, b, hex, strength] of scene.lines) {
    const hydrogen = strength !== null
    const axis = minus(b, a), color = rgb(hex)
    const count = Math.min(256, Math.ceil(Math.hypot(...axis) / (hydrogen ? .23 : .6)))
    for (let i = 0; i < count; i++) {
      bond(plus(a, mult(axis, i / count)), plus(a, mult(axis, (i+.53) / count)),
           hydrogen ? .018 : .014, color, hydrogen ? (strength < 1 ? strength : -1) : .85)
    }
  }
  return {balls: new Float32Array(balls), rods: new Float32Array(rods), ordinary}
}

// Accumulate area-weighted vertex normals on the actual (possibly clipped) mesh.
export function surfaceBuffers({vertices, faces}) {
  const points = new Float32Array(vertices.length * 6)
  vertices.forEach((p, i) => points.set(p, i*6))
  const indices = new Uint32Array(faces.length * 3)
  faces.forEach(([a,b,c], i) => {
    indices.set([a,b,c], i*3)
    const normal = cross(minus(vertices[b], vertices[a]), minus(vertices[c], vertices[a]))
    for (const j of [a,b,c]) {
      for (let k=0; k<3; k++) points[j*6+3+k] += normal[k]
    }
  })
  for (let i=3; i<points.length; i+=6) {
    points.set(unit(points.subarray(i, i+3)), i)
  }
  return {points, indices}
}
