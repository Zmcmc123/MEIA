function nonEmptyString(value, name) {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`${name} must be a non-empty string`)
  }
  return value
}


function transformVector(matrix, vector) {
  if (!Array.isArray(matrix) || matrix.length !== 16) {
    throw new Error("camera matrix must contain 16 numbers")
  }
  const output = [0, 0, 0, 0]
  for (let i = 0; i < 4; i += 1) {
    for (let j = 0; j < 4; j += 1) {
      output[j] += matrix[4 * i + j] * vector[i]
    }
  }
  if (!output.every(Number.isFinite)) {
    throw new Error("camera projection produced a non-finite coordinate")
  }
  return output
}


function projectPoint(cameraParams, point) {
  const modelPoint = transformVector(
    cameraParams?.model,
    [point[0], point[1], point[2], 1],
  )
  const viewPoint = transformVector(cameraParams?.view, modelPoint)
  return transformVector(cameraParams?.projection, viewPoint)
}


export function normalizeAtomIndices(value) {
  if (!Array.isArray(value)) {
    throw new Error("atom indices must be an array")
  }
  if (value.some(index => !Number.isInteger(index) || index < 0)) {
    throw new Error("atom index must be a non-negative integer")
  }
  return [...new Set(value)].sort((left, right) => left - right)
}


// Keep primary picks numeric. A translated copy needs a stable key even
// when hiding other rows changes the WebGL buffer order.
export function selectionKey(index, replica) {
  return replica?.some(Boolean) ? [index, ...replica].join(",") : index
}

export function normalizeSelection(keys) {
  if (!Array.isArray(keys)) throw new Error("atom indices must be an array")
  const primary = [], images = new Set()
  for (const key of keys) {
    if (typeof key !== "string") primary.push(key)
    else {
      const [index, ...shift] = key.split(",").map(Number)
      if (!Number.isSafeInteger(index) || index < 0 || shift.length !== 3 ||
          !shift.every(Number.isSafeInteger) || selectionKey(index, shift) !== key) {
        throw new Error("invalid atom replica")
      }
      images.add(key)
    }
  }
  return [...normalizeAtomIndices(primary), ...[...images].sort()]
}

export function selectionFromPython(indices, replicas = []) {
  const explicit = new Set(replicas.map(row => row[0]))
  return normalizeSelection([
    ...indices.filter(i => !explicit.has(i)),
    ...replicas.map(([i, ...shift]) => selectionKey(i, shift)),
  ])
}

export function highlights(scene, selected) {
  const keys = new Set(selected)
  if (scene.dynamic?.length) {
    const tracked = new Set(scene.dynamic)
    scene.source.forEach((i, row) => {
      if (tracked.has(i)) keys.add(scene.selectionKeys?.[row] ?? i)
    })
  }
  return keys
}

export function toggleAtomIndex(current, atomIndex) {
  const selected = new Set(normalizeSelection(current))
  const [normalized] = normalizeSelection([atomIndex])
  if (selected.has(normalized)) {
    selected.delete(normalized)
  } else {
    selected.add(normalized)
  }
  return normalizeSelection([...selected])
}


export function addAtomIndices(current, additions) {
  return normalizeSelection([...current, ...additions])
}


export function projectAtomScreenPositions(graph, overlayBounds) {
  const scene = graph?._fullLayout?.scene?._scene
  const atomTrace = Object.values(scene?.traces ?? {}).find(
    trace => trace?.data?.meta?.meia_role === "atoms",
  )
  if (!scene || !atomTrace) {
    throw new Error("Plotly atom scene is unavailable")
  }
  const points = atomTrace.dataPoints
  const identities = atomTrace.data.customdata
  if (!Array.isArray(points) || !Array.isArray(identities)) {
    throw new Error("Plotly atom trace is incomplete")
  }
  const sceneBounds = scene.container.getBoundingClientRect()
  const projected = []
  for (let index = 0; index < points.length; index += 1) {
    const selection = atomSelectionFromPoint({
      data: { meta: { meia_role: "atoms" } },
      customdata: identities[index],
    })
    if (selection === null) {
      throw new Error("Plotly atom identity is invalid")
    }
    const clip = projectPoint(scene.glplot?.cameraParams, points[index])
    if (Math.abs(clip[3]) <= Number.EPSILON) {
      continue
    }
    const normalizedX = clip[0] / clip[3]
    const normalizedY = clip[1] / clip[3]
    projected.push({
      atomIndex: selection.atomIndex,
      atomSymbol: selection.atomSymbol,
      x: sceneBounds.left - overlayBounds.left
        + (0.5 + 0.5 * normalizedX) * sceneBounds.width,
      y: sceneBounds.top - overlayBounds.top
        + (0.5 - 0.5 * normalizedY) * sceneBounds.height,
      depth: clip[2] / clip[3],
    })
  }
  return projected
}


export function atomSelectionFromPoint(point) {
  if (point?.data?.meta?.meia_role !== "atoms") {
    return null
  }
  const customdata = point?.customdata
  if (!Array.isArray(customdata) || customdata.length < 2) {
    return null
  }
  const [atomIndex, atomSymbol] = customdata
  if (!Number.isInteger(atomIndex) || atomIndex < 0) {
    return null
  }
  if (typeof atomSymbol !== "string" || atomSymbol.trim().length === 0) {
    return null
  }
  return { atomIndex, atomSymbol }
}


export function makeAtomSelectionBatchEvent(
  structureId,
  atomIndices,
  eventId,
  viewRevision,
) {
  nonEmptyString(structureId, "structureId")
  nonEmptyString(eventId, "eventId")
  nonEmptyString(viewRevision, "viewRevision")
  const keys = normalizeSelection(atomIndices)
  const rows = keys.map(k => typeof k === "number" ? [k, 0, 0, 0] : k.split(",").map(Number))
  const explicit = new Set(rows.filter(row => row.slice(1).some(Boolean)).map(row => row[0]))
  return {
    event_type: "select_atoms",
    event_id: eventId,
    structure_id: structureId,
    view_revision: viewRevision,
    atom_indices: normalizeAtomIndices(rows.map(row => row[0])),
    ...(explicit.size ? {atom_replicas:rows.filter(row => explicit.has(row[0]))} : {}),
  }
}
