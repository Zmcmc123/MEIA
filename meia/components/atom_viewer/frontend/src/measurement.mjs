import {cross, dot, minus, mult, plus, unit} from "./scene.mjs"

// ASE reduces the periodic subspace once. Search its neighbouring cells, since
// independently rounding fractional coordinates is insufficient for skew cells.
export function minimumImage(delta, cell) {
  if (!cell?.basis) return delta
  const {basis, dual} = cell
  const wrapped = basis.reduce((v, axis, i) =>
    minus(v, mult(axis, Math.round(dot(delta, dual[i])))), delta)
  let best = delta
  let best2 = dot(best, best)
  function search(i, vector) {
    if (i < basis.length) {
      search(i + 1, vector)
      search(i + 1, plus(vector, basis[i]))
      search(i + 1, minus(vector, basis[i]))
      return
    }
    const length2 = dot(vector, vector)
    // At a tie, prefer the displayed copy.
    if (length2 < best2) {
      best = vector
      best2 = length2
    }
  }
  search(0, wrapped)
  return best
}

// Work on instance rows in click order. Never sort or merge periodic copies.
export function measure(points, mode, cell) {
  if (points.length < 2) return {points}
  const center = mode === "distance" ? 0 : 1
  const origin = points[center]
  const arms = points.map(p => minimumImage(minus(p, origin), cell))
  const positions = arms.map(v => plus(origin, v))
  const shifted = positions.map((p, i) => Math.hypot(...minus(p, points[i])) > 1e-7)
  const length = Math.hypot(...arms[1 - center])
  const result = {points:positions, shifted, length}
  if (points.length === 3) {
    const a = arms[0], c = arms[2]
    result.second = Math.hypot(...c)
    if (length < 1e-10 || result.second < 1e-10) {
      result.degenerate = true
    } else {
      result.angle = Math.atan2(Math.hypot(...cross(a, c)), dot(a, c)) * 180 / Math.PI
    }
  }
  return result
}

export function rowsFromNumbers(input, sources, count) {
  const tokens = input.trim().split(/[\s,，]+/u)
  if (tokens.length !== count || tokens.some(t => !/^[1-9]\d*$/.test(t))) return null
  const rows = tokens.map(t => sources.indexOf(Number(t) - 1))
  return rows.includes(-1) || new Set(rows).size !== count ? null : rows
}

export function sameInstances(before, after, rows) {
  return rows.every(i => before.source[i] === after.source[i] &&
    before.points[i].every((x,j) => after.points[i][j] === x))
}

// A row can move when another atom is hidden. Keep the physical image, not the row.
export function instanceKey(scene, row) {
  return [scene.source[row], ...(scene.imageShifts?.[row] ?? [0,0,0])]
}

export function resolveHistory(records, scene) {
  if (!records.length) return []
  const index = new Map()
  scene.source.forEach((_,i) => index.set(instanceKey(scene,i).join(),i))
  return records.map(record => {
    const rows = record.keys.map(key => index.get(key.join()))
    const mode = rows.length === 3 ? "angle" : "distance"
    const current = rows.includes(undefined) ? null :
      measure(rows.map(i => scene.points[i]),mode,record.mic ? scene.measurementCell : null)
    return {...record,rows,current}
  })
}

export function measurementSpecs(records, atomNumbers = false, angleNumbers = false) {
  return records.filter(r => r.shown && r.current && !r.current.degenerate)
    .map(({id,keys,mic}) => (keys.length === 3 ? angleNumbers : atomNumbers)
      ? {id,keys,mic,atomNumbers:true} : {id,keys,mic})
}

// Only complete, visible records travel with the applied view. Compare their
// source and image identities even if the visible row order has changed.
export function sameMeasurementSpecs(draft, applied = []) {
  return draft.length === applied.length && draft.every(({id,keys,mic,atomNumbers}, i) => {
    const other = applied[i]
    return id === other.id && mic === other.mic && Boolean(atomNumbers) === Boolean(other.atomNumbers)
      && keys.length === other.keys.length
      && keys.every((key, j) => key.every((value, k) => value === other.keys[j][k]))
  })
}

// Construct the arc in the actual plane of the angle before projecting it.
export function angleArc({points:[a,b,c], angle, length, second}, unitsPerPixel) {
  if (angle == null || angle <= 0 || angle >= 180) return []
  const u = unit(minus(a,b))
  const v = unit(cross(cross(u, minus(c,b)), u))
  const radius = Math.min(32*unitsPerPixel, .38*length, .38*second)
  return Array.from({length:25}, (_, i) => {
    const t = i/24 * angle * Math.PI / 180
    return plus(b, plus(mult(u, radius*Math.cos(t)), mult(v, radius*Math.sin(t))))
  })
}

// A wrapped particle can change lattice image without changing its display copy.
export function followReplicas(records, before, after) {
  if (!records.length || !before?.replicas || !after?.replicas) return records
  const index = new Map(after.source.map((s,i) => [[s,...after.replicas[i]].join(),i]))
  return records.map(record => {
    const keys = record.keys.map((key,j) => {
      const replica = before.replicas[record.rows?.[j]]
      const row = replica && index.get([key[0],...replica].join())
      return row == null ? key : instanceKey(after,row)
    })
    return {...record,keys}
  })
}
