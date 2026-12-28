import { normalizeCamera } from "./camera-state.mjs"
import { normalizeAngleStep } from "./camera-controls.mjs"
import { normalizeAtomIndices } from "./selection-state.mjs"


const STORAGE_KEY = "meia.viewer.session.v2"


function normalizeIdentity(value, name) {
  if (typeof value !== "string" || value.length === 0) {
    throw new Error(`${name} must be a non-empty string`)
  }
  return value
}


function normalizeCrop(crop) {
  const vector = (p, size) => Array.isArray(p) && p.length === size && p.every(Number.isFinite)
  const positive = x => Number.isFinite(x) && x > 0
  if (!positive(crop?.zoom) || !vector(crop.pan, 2) ||
      !(crop.origin === null || vector(crop.origin, 3)) ||
      !(crop.span === null || positive(crop.span))) {
    throw new Error("invalid viewport crop")
  }
  const clean = {origin:crop.origin, span:crop.span, zoom:crop.zoom, pan:crop.pan}
  if (["full", "gas", "solid"].includes(crop.preset)) clean.preset = crop.preset
  return clean
}


function normalizeState(value) {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("viewer session state must be an object")
  }
  return {
    draftCamera: normalizeCamera(value.draftCamera),
    crop: normalizeCrop(value.crop),
    selectionModeActive: Boolean(value.selectionModeActive),
    pythonSelectedIndices: normalizeAtomIndices(value.pythonSelectedIndices),
    draftSelectedIndices: normalizeAtomIndices(value.draftSelectedIndices),
    angleStep: normalizeAngleStep(value.angleStep),
  }
}


export function reconcileViewerSessionState(
  cachedState,
  nextPythonSelectedIndices,
  waitingForSelection = false,
) {
  const state = normalizeState(cachedState)
  const nextSelection = normalizeAtomIndices(nextPythonSelectedIndices)
  const pythonSelectionChanged = (
    state.pythonSelectedIndices.length !== nextSelection.length
    || state.pythonSelectedIndices.some(
      (atomIndex, position) => atomIndex !== nextSelection[position],
    )
  )
  return {
    ...state,
    pythonSelectedIndices: nextSelection,
    draftSelectedIndices: pythonSelectionChanged || waitingForSelection
      ? nextSelection
      : state.draftSelectedIndices,
  }
}


export function loadViewerSessionState(storage, structureId, viewRevision, appliedEventId = null) {
  try {
    const payload = JSON.parse(storage.getItem(STORAGE_KEY))
    const expectedStructureId = normalizeIdentity(structureId, "structureId")
    const expectedViewRevision = normalizeIdentity(viewRevision, "viewRevision")
    // A camera confirmation changes the revision but must keep its local crop,
    // including when Streamlit has remounted the iframe between the two frames.
    const acknowledged = typeof appliedEventId === "string" && appliedEventId.length > 0
      && payload?.pendingCameraId === appliedEventId
    if (
      payload?.version !== 2
      || payload.structureId !== expectedStructureId
      || (!acknowledged && payload.viewRevision !== expectedViewRevision)
    ) {
      return null
    }
    return normalizeState(payload.state)
  } catch (_error) {
    return null
  }
}


export function saveViewerSessionState(
  storage,
  structureId,
  viewRevision,
  state,
  pendingCameraId = null,
) {
  try {
    const payload = {
      version: 2,
      pendingCameraId,
      structureId: normalizeIdentity(structureId, "structureId"),
      viewRevision: normalizeIdentity(viewRevision, "viewRevision"),
      state: normalizeState(state),
    }
    storage.setItem(STORAGE_KEY, JSON.stringify(payload))
  } catch (_error) {
    // Storage can be unavailable in privacy-restricted browser contexts.
  }
}
