import { Streamlit } from "streamlit-component-lib"
import { cameraApplyButtonState, camerasEqual, makeApplyCameraEvent, normalizeCamera } from "./camera-state.mjs"
import { cameraFromAxisPreset, normalizeAngleStep, orbitCamera, orbitFromArrow } from "./camera-controls.mjs"
import { installSelectionTouchGuard, isPrimarySelectionPointer, shouldBlockViewerGesture } from "./selection-interactions.mjs"
import { addAtomIndices, makeAtomSelectionBatchEvent, selectionKey, selectionFromPython, highlights, toggleAtomIndex } from "./selection-state.mjs"
import { SelectionSpatialIndex } from "./selection-spatial-index.mjs"
import { formatViewerMessage, normalizeViewerLocale, normalizeViewerMessages } from "./viewer-messages.mjs"
import { loadViewerSessionState, reconcileViewerSessionState, saveViewerSessionState } from "./viewer-session-state.mjs"
import { closeupCamera, frame, pickAtom, projectAtoms, viewportForFrame, viewportMatches } from "./scene.mjs"
import { annotationLayout, drawAnnotations } from "./annotations.mjs"
import { measurementTools } from "./measurement-tools.mjs"
import { drawMeasurementMarks } from "./measurement-marks.mjs"
import { resolveHistory, sameMeasurementSpecs } from "./measurement.mjs"
import { createRenderer } from "./webgl.mjs"
import {downloadFile, encodeRaster, packImages, printCanvas} from "./image-export.mjs"
import {svgImage} from "./svg-export.mjs"
import {movieControls} from "./movie.mjs"
import {TrackingHistory} from "./tracking.mjs"
import {trajectoryPlayer} from "./trajectory-player.mjs"
import "./styles.css"

const graph = document.querySelector("#viewer")
const viewerWrap = document.querySelector("#viewer-wrap")
const viewTools = document.querySelector("#view-tools")
const angleStepLabel = document.querySelector("#angle-step-label")
const orbitPad = document.querySelector("#orbit-pad")
const axisPresets = document.querySelector("#axis-presets")
const selectionTools = document.querySelector("#selection-tools")
const button = document.querySelector("#apply-camera")
const status = document.querySelector("#status")
const angleStepInput = document.querySelector("#angle-step")
const orbitButtons = [...document.querySelectorAll("[data-orbit]")]
const axisButtons = [...document.querySelectorAll("[data-axis]")]
const selectionModeButton = document.querySelector("#selection-mode")
const selectionHint = document.querySelector("#selection-hint")
const selectionCount = document.querySelector("#selection-count")
const clearSelectionButton = document.querySelector("#clear-selection")
const confirmSelectionButton = document.querySelector("#confirm-selection")
const selectionOverlay = document.querySelector("#selection-overlay")
const selectionBox = document.querySelector("#selection-box")
const annotations = document.querySelector("#annotations")
const hover = document.querySelector("#hover")
const downloads = [...document.querySelectorAll("button[data-format]")]
const presets = [...document.querySelectorAll("[data-preset]")]
const DRAG_THRESHOLD = 5
const defaultCrop = () => ({origin:null, pan:[0,0], span:null, zoom:1})
let crop = defaultCrop()
let historyLines = new TrackingHistory()
let renderer, scene, bounds, view, axes, axisCameras, activeArgs
let structureId, viewRevision, viewerLocale, viewerMessages
let appliedCamera, draftCamera, projectedAtoms = []
let waitingForPython = false, waitingForSelection = false, selectionModeActive = false
let pythonSelectedIndices = [], draftSelectedIndices = []
let selectionGesture = null, drag = null, scheduled = 0, restoreTimer, moving = false
let lastRequest = null, pendingCameraId = null

const measurements = measurementTools(text, () => {
  schedule()
  setDirtyState()
}, active => {
  if (active) {
    selectionModeActive = false
    selectionGesture = null
    hideSelectionBox()
  }
  updateSelectionControls()
})

function browserSessionStorage() {
  try {
    return globalThis.sessionStorage
  } catch (_error) {
    return null
  }
}


// Frame IDs reject stale events, but should never invalidate a draft camera.
const viewKey = revision => revision?.split(":frame")[0]

function persistViewerSession() {
  if (!structureId || !viewRevision) return
  saveViewerSessionState(browserSessionStorage(), structureId, viewKey(viewRevision), {
    draftCamera, crop,
    selectionModeActive, pythonSelectedIndices, draftSelectedIndices,
    angleStep: angleStepInput.value,
  }, pendingCameraId)
}

function text(key, params = {}) {
  return formatViewerMessage(viewerMessages, key, params, viewerLocale)
}


function applyViewerMessages(locale, messages) {
  viewerLocale = normalizeViewerLocale(locale)
  viewerMessages = normalizeViewerMessages(messages)
  for (const control of downloads) {
    control.textContent = text("download", {format:control.dataset.format.toUpperCase()})
    if (control.dataset.format === "svg") {
      control.title = text("download.svg_hint")
      control.setAttribute("aria-description", control.title)
    }
  }
  for (const control of presets) {
    control.textContent = text("preset." + control.dataset.preset)
  }
  document.documentElement.lang = viewerLocale
  viewTools.setAttribute("aria-label", text("controls.aria"))
  angleStepLabel.textContent = text("angle_step.label")
  orbitPad.setAttribute("aria-label", text("orbit.aria"))
  for (const control of orbitButtons) {
    control.setAttribute("aria-label", text(`orbit.${control.dataset.orbit}`))
  }
  axisPresets.setAttribute("aria-label", text("axis.aria"))
  selectionTools.setAttribute("aria-label", text("selection.tools_aria"))
  clearSelectionButton.textContent = text("selection.clear")
  graph.setAttribute("aria-label", text("canvas.aria"))
  selectionOverlay.setAttribute(
    "aria-label",
    text("selection.overlay_aria"),
  )
}


function draftViewport() {
  const {width, height} = layout()
  return viewportForFrame(frame(bounds, draftCamera, crop, width, height), crop)
}

function setDirtyState() {
  const state = cameraApplyButtonState(
    draftCamera,
    appliedCamera,
    waitingForPython,
    !viewportMatches(draftViewport(), scene.viewport),
    !sameMeasurementSpecs(measurements.specs(), activeArgs.applied_measurements),
  )
  button.disabled = state.disabled || player.busy
  button.textContent = text(
    state.state === "dirty" ? "camera.apply" : `camera.${state.state}`,
  )
  status.textContent = ""
  persistViewerSession()
}


function atomIndexSetsEqual(left, right) {
  return left.length === right.length
    && left.every((value, index) => value === right[index])
}


function selectionIsDirty() {
  return !atomIndexSetsEqual(draftSelectedIndices, pythonSelectedIndices)
}


function updateSelectionControls() {
  const dirty = selectionIsDirty()
  selectionModeButton.disabled = waitingForSelection
  selectionModeButton.setAttribute("aria-pressed", String(selectionModeActive))
  selectionModeButton.textContent = selectionModeActive
    ? text("selection.mode.on")
    : text("selection.mode.off")
  selectionOverlay.classList.toggle("active", selectionModeActive)
  viewerWrap.classList.toggle("selection-active", selectionModeActive)
  selectionOverlay.setAttribute("aria-hidden", String(!selectionModeActive))
  selectionHint.textContent = measurements.active
    ? text("measure.exit")
    : text(selectionModeActive ? "selection.hint.active" : "selection.hint.inactive")
  selectionCount.textContent = text("selection.count", {
    count: draftSelectedIndices.length,
    pending: dirty ? text("selection.pending") : "",
  })
  clearSelectionButton.disabled = (
    draftSelectedIndices.length === 0
    || waitingForSelection
  )
  confirmSelectionButton.disabled = !dirty || waitingForSelection || player.busy
  confirmSelectionButton.textContent = waitingForSelection
    ? text("selection.confirming")
    : text("selection.confirm")
  persistViewerSession()
}


function pointerPosition(event) {
  const bounds = selectionOverlay.getBoundingClientRect()
  return {
    x: Math.max(0, Math.min(bounds.width, event.clientX - bounds.left)),
    y: Math.max(0, Math.min(bounds.height, event.clientY - bounds.top)),
  }
}


function showSelectionBox(start, end) {
  selectionBox.style.display = "block"
  selectionBox.setAttribute("x", String(Math.min(start.x, end.x)))
  selectionBox.setAttribute("y", String(Math.min(start.y, end.y)))
  selectionBox.setAttribute("width", String(Math.abs(end.x - start.x)))
  selectionBox.setAttribute("height", String(Math.abs(end.y - start.y)))
}


function hideSelectionBox() {
  selectionBox.style.display = "none"
  selectionBox.setAttribute("width", "0")
  selectionBox.setAttribute("height", "0")
}


function nextEventId() {
  if (typeof crypto.randomUUID === "function") {
    return crypto.randomUUID()
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`
}


function setToolControlsEnabled(enabled) {
  measurements.enable(enabled)
  const controls = [
    ...orbitButtons,
    ...axisButtons,
    selectionModeButton,
    clearSelectionButton,
    confirmSelectionButton,
  ]
  for (const control of controls) {
    control.disabled = !enabled
  }
  angleStepInput.disabled = !enabled
}



function layout() {
  const width = Math.max(1, viewerWrap.clientWidth)
  const band = annotationLayout(width, axes, scene.legend.length).height
  const height = 470
  return {width, height, total:height + band}
}

function resizeCanvas(canvas, width, height, scale) {
  const w = Math.round(width*scale), h = Math.round(height*scale)
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w
    canvas.height = h
  }
}

function render(exporting = false, snapshot = null, capture = null) {
  if (!renderer || !scene) return
  const {width, height, total} = capture ?? layout()
  const reduce = (moving && activeArgs.extreme_3d_interaction) ||
    (scene.smoothPlayback && (renderer.software || scene.points.length >= 5000))
  const scale = capture?.scale ?? Math.min(reduce ? 1 : 2, window.devicePixelRatio || 1)
  // Resolve thin bonds and atom contours at up to 2x on hardware. Keep
  // overlay labels at screen density and cap the offscreen pixel budget.
  const sceneScale = !capture && scene.smoothPlayback && !reduce
    ? Math.max(1, Math.min(2, Math.sqrt(2500000 / (width * height)))) : scale
  if (viewerWrap.style.height !== total + "px") {
    viewerWrap.style.height = total + "px"
    graph.style.height = height + "px"
  }
  resizeCanvas(graph, width, height, sceneScale)
  const focus = historyLines.origin ? {...crop, origin:historyLines.origin, pan:[0,0]} : crop
  view = frame(bounds, draftCamera, focus, width, height)
  projectedAtoms = projectAtoms(scene, view, width, height)
  // A planar molecule has no distant layer. Do not fade the entire molecule.
  let near = -Infinity, far = Infinity
  for (const atom of projectedAtoms) {
    near = Math.max(near, atom.depth)
    far = Math.min(far, atom.depth)
  }
  view.fade = scene.fade * Math.max(0, Math.min(1, (near - far) * view.width / width / scene.fullDepth))
  let target = annotations
  if (exporting) {
    target = printCanvas(graph, renderer, scene, view, width, height, total, activeArgs.export_dpi)
  } else {
    renderer.draw(view, scene, width, false, !capture && moving && activeArgs.extreme_3d_interaction)
    resizeCanvas(target, width, total, scale)
    const ctx = target.getContext("2d")
    ctx.setTransform(scale, 0, 0, scale, 0, 0)
    ctx.clearRect(0, 0, width, total)
  }
  const ctx = target.getContext("2d")
  if (!exporting) historyLines.draw(ctx, view, width, height)
  drawAnnotations(ctx, width, height, draftCamera, axes, scene, projectedAtoms,
                  exporting ? new Set() : highlights(scene, draftSelectedIndices))
  if ((!exporting && !capture) || activeArgs.export_measurements) {
    const marks = measurements.marks(view, projectedAtoms, width, height, exporting, snapshot)
    drawMeasurementMarks(ctx, marks, width, height)
  }
  return target
}

function schedule() {
  if (!scheduled) scheduled = requestAnimationFrame(() => {
    scheduled = 0
    render()
  })
}

function cameraMotion() {
  moving = true
  clearTimeout(restoreTimer)
  restoreTimer = setTimeout(() => { moving = false; schedule(); persistViewerSession() }, 120)
  schedule()
}

async function image3d(format, snapshot) {
  if (format === "svg") {
    render()
    try {
      const size = layout()
      const marks = activeArgs.export_measurements
        ? measurements.marks(view,projectedAtoms,size.width,size.height,true,snapshot) : []
      const xml = svgImage({...size, view, scene, camera:draftCamera, axes, measurementMarks:marks,
        projected:projectedAtoms, selection:new Set(draftSelectedIndices),
        graph, renderer, dpi:activeArgs.export_dpi})
      return new TextEncoder().encode(xml)
    } finally {
      render()
    }
  }
  let canvas
  try {
    canvas = render(true, snapshot)
  } finally {
    render()
  }
  return encodeRaster(canvas, format, activeArgs.export_dpi)
}

async function saveImage(args, format, three, two = null, snapshot = null) {
  try {
    if (three && (!args.export_3d || !renderer)) throw new Error("WebGL")
    for (const control of downloads) control.disabled = true
    const data = three ? await image3d(format, snapshot) : null
    downloadFile(packImages(args.export_name, format, data, two))
  } catch (error) {
    status.textContent = text("error.export", {detail:error.message})
  } finally {
    for (const control of downloads) control.disabled = false
    Streamlit.setFrameHeight()
  }
}

function dispatchDownload(args) {
  const request = args.export_request
  if (!request || request.id === lastRequest) return
  lastRequest = request.id
  if (request.collect_measurements) {
    // Only a marked 2D export needs a round trip. Picking remains local.
    Streamlit.setComponentValue({event_type:"measurement_export", event_id:request.id,
      measurements:measurements.specs()})
    return
  }
  const snapshot = request.measurements
    ? resolveHistory(request.measurements.map(r => ({...r,shown:true})),args.figure) : null
  void saveImage(args, request.format, request.three_d, args.export_2d_bytes, snapshot)
}

function showDraftCamera(camera) {
  draftCamera = normalizeCamera(camera)
  setDirtyState()
  schedule()
}

function syncSelectionTrace() {
  renderer.setAtoms(scene, draftSelectedIndices)
  schedule()
}

let referenceBounds
function setPlaybackBusy(busy, hideSurface = false) {
  if (hideSurface && scene?.surface && renderer) {
    // Clear the paused mesh immediately, even when the next frame needs buffering.
    renderer.setSurface(null)
    schedule()
  }
  for (const control of downloads) control.disabled = busy
  if (busy) {
    button.disabled = true
    confirmSelectionButton.disabled = true
  }
}

function presentFrame(item, capture = null) {
  scene = {...activeArgs.figure, ...item.scene, smoothPlayback:item.smoothPlayback, marks:[],
    dynamic:item.selected}
  historyLines.record(scene, activeArgs.trajectory, item)
  axes = activeArgs.show_axes ? item.axes : null
  hover.hidden = true
  measurements.setScene(scene, structureId, activeArgs.export_measurements, true)
  if (!renderer) return
  renderer.setAtoms(scene, draftSelectedIndices)
  renderer.setSurface(scene.surface)
  render(false, null, capture)
}

function movieSetup(width, dimension) {
  const size = layout()
  const height = Math.max(64, 2*Math.round(width*size.total/size.width/2))
  if (height > 1920 || width*height > 2400000) throw new RangeError("Frame size")
  const viewport = {origin:view.origin, pan:view.pan, width:view.width, height:view.height}
  const parameters = {height, matrix:view.matrix, viewport}
  if (dimension === "2d") return parameters
  const original = {scene, axes, historyLines}
  historyLines = new TrackingHistory()
  const canvas = document.createElement("canvas")
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext("2d", {willReadFrequently:true})
  const scale = width/size.width
  return {...parameters,
    capture(item) {
      if (!renderer) throw new Error("WebGL")
      presentFrame(item, {...size, scale})
      ctx.fillStyle = "white"
      ctx.fillRect(0,0,width,height)
      ctx.drawImage(graph,0,0,width,Math.round(size.height*scale))
      ctx.drawImage(annotations,0,0,width,height)
      return ctx.getImageData(0,0,width,height).data.buffer
    },
    restore() {
      scene = original.scene
      axes = original.axes
      historyLines = original.historyLines
      measurements.setScene(scene, structureId, activeArgs.export_measurements, true)
      if (!renderer) return
      renderer.setAtoms(scene, draftSelectedIndices)
      renderer.setSurface(scene.surface)
      render()
    }}
}

const player = trajectoryPlayer(event => Streamlit.setComponentValue(event), presentFrame, setPlaybackBusy)

const movie = movieControls(player, movieSetup)

function onRender(event) {
  if (event.detail.args.md_chunk) return player.receive(event.detail.args)
  try {
    const args = event.detail.args
    if (player.obsolete(args.trajectory)) return
    movie.mount(args)
    applyViewerMessages(args.locale, args.messages)
    if (args.trajectory) args.figure.replicas = args.trajectory.replicas
    player.mount(args.structure_id,args.trajectory,args.figure.source,args.coordinates,args.figure.radii)
    setPlaybackBusy(player.busy)
    const next = normalizeCamera(args.applied_camera)
    const changed = args.structure_id !== structureId || viewKey(args.view_revision) !== viewKey(viewRevision)
    referenceBounds = player.fit(args.figure.bounds)
    const replicas = args.trajectory?.replicas ?? args.figure.selectionReplicas
    if (replicas) {
      args.figure.selectionKeys = replicas.map((shift, row) => selectionKey(args.figure.source[row], shift))
    }
    const selection = selectionFromPython(args.selected_atom_indices ?? [], args.figure.selectedReplicas)
    const confirmed = pendingCameraId && args.applied_event_id === pendingCameraId
      && args.structure_id === structureId && camerasEqual(next, draftCamera)
    if (changed && !confirmed) {
      const saved = loadViewerSessionState(
        browserSessionStorage(), args.structure_id, viewKey(args.view_revision), args.applied_event_id,
      )
      const state = saved && reconcileViewerSessionState(saved, selection, waitingForSelection)
      const viewport = args.figure.viewport
      crop = state?.crop ?? (viewport
        ? {origin:viewport.origin, pan:viewport.pan, span:viewport.height, zoom:1}
        : defaultCrop())
      highlightPreset(crop.preset ?? null)
      draftCamera = state?.draftCamera ?? next
      selectionModeActive = state?.selectionModeActive ?? false
      draftSelectedIndices = state?.draftSelectedIndices ?? selection
      angleStepInput.value = String(state?.angleStep ?? 90)
    } else if (waitingForSelection || !atomIndexSetsEqual(selection, pythonSelectedIndices)) {
      draftSelectedIndices = selection
    }
    measurements.setScene(args.figure, args.structure_id, args.export_measurements)
    // A 2D-only download does not need a working WebGL context.
    if (args.export_request && !args.export_request.three_d) dispatchDownload(args)
    if (selectionModeActive) measurements.close()
    activeArgs = args
    structureId = args.structure_id
    viewRevision = args.view_revision
    pythonSelectedIndices = selection
    if (changed) pendingCameraId = null
    waitingForPython = waitingForSelection = false
    appliedCamera = next
    axes = args.show_axes ? args.axis_vectors : null
    axisCameras = args.axis_cameras
    scene = {...args.figure, dynamic:args.trajectory?.selected}
    historyLines.record(scene, args.trajectory, args.trajectory)
    bounds = referenceBounds
    if (!renderer) renderer = createRenderer(graph, text("error.webgl"))
    if (args.trajectory) {
      const t = args.trajectory.messages
      const device = document.getElementById("md-gpu")
      device.textContent = renderer.software ? t.software + " · " + renderer.device : renderer.device || t.unknown
      device.parentElement.title = t.gpuHint
    }
    renderer.setAtoms(scene, draftSelectedIndices)
    renderer.setSurface(scene.surface)
    for (const control of downloads) control.hidden = !args.export_3d
    hover.hidden = true
    for (const control of presets) {
      const mode = control.dataset.preset
      control.disabled = mode !== "full" && !scene.views[mode]
      const reason = scene.viewReasons?.[mode] ?? "unavailable"
      control.title = control.disabled ? text("preset." + reason) : control.textContent
    }
    render()
    setDirtyState()
    setToolControlsEnabled(true)
    updateSelectionControls()
    if (!player.busy) dispatchDownload(args)
  } catch (error) {
    status.textContent = viewerMessages ? text("error.load", {detail:error.message}) : error.message
    setToolControlsEnabled(false)
    button.disabled = true
    for (const control of downloads) control.hidden = true
    for (const preset of presets) preset.disabled = true
  } finally {
    Streamlit.setFrameHeight()
  }
}

function highlightPreset(mode) {
  crop.preset = mode
  for (const p of presets) p.setAttribute("aria-pressed", String(p.dataset.preset === mode))
}

for (const preset of presets) {
  preset.addEventListener("click", () => {
    const mode = preset.dataset.preset
    const target = scene.views[mode]
    if (mode === "full") bounds = referenceBounds = player.fit(scene.bounds, true)
    crop = defaultCrop()
    if (target) {
      crop.origin = target.center
      crop.span = target.span
    }
    highlightPreset(mode)
    showDraftCamera(target ? closeupCamera(target) : appliedCamera)
  })
}

installSelectionTouchGuard(viewerWrap, () => selectionModeActive)
viewerWrap.addEventListener("contextmenu", event => event.preventDefault())
viewerWrap.addEventListener("pointerdown", event => {
  if (selectionModeActive || shouldBlockViewerGesture(event) || !view) return
  hover.hidden = true
  const pan = event.shiftKey || event.button === 1
  drag = {id:event.pointerId, x:event.clientX, y:event.clientY, pan,
          measuring:measurements.active && !pan && event.button === 0}
  viewerWrap.setPointerCapture(event.pointerId)
})

function rotatePixels(camera, delta, negative, positive) {
  if (Math.abs(delta) < .1) return camera
  return orbitCamera(camera, delta < 0 ? negative : positive, Math.min(90, Math.abs(delta)))
}

viewerWrap.addEventListener("pointermove", event => {
  if (!view) return
  if (drag?.id !== event.pointerId) {
    if (selectionGesture) { hover.hidden = true; return }
    const {x,y} = pointerPosition(event)
    const hit = y <= layout().height ? pickAtom(projectedAtoms, x, y, 1) : null
    hover.hidden = !hit
    if (hit) {
      const id = activeArgs.trajectory?.ids[scene.source[hit.row]]
      hover.textContent = id == null ? scene.labels[hit.row] :
        scene.symbols[hit.row] + " " + (scene.source[hit.row]+1) + " · ID " + id +
        " · [" + (scene.imageShifts?.[hit.row] ?? [0,0,0]).join(",") + "]"
      hover.style.left = Math.max(0, Math.min(x + 12, viewerWrap.clientWidth - hover.offsetWidth - 4)) + "px"
      hover.style.top = Math.max(0, y - 32) + "px"
    }
    return
  }
  const dx = event.clientX - drag.x, dy = event.clientY - drag.y
  if (drag.measuring && Math.hypot(dx,dy) < DRAG_THRESHOLD) return
  drag.measuring = false
  drag.x = event.clientX
  drag.y = event.clientY
  if (drag.pan) {
    const unit = view.width / viewerWrap.clientWidth
    crop.pan = [crop.pan[0] + dx*unit, crop.pan[1] - dy*unit]
  } else {
    if (!crop.span) crop.span = view.height * crop.zoom
    draftCamera = rotatePixels(draftCamera, dx*.37, "right", "left")
    draftCamera = rotatePixels(draftCamera, dy*.37, "down", "up")
  }
  highlightPreset(null)
  cameraMotion()
})

viewerWrap.addEventListener("pointerleave", () => { hover.hidden = true })
viewerWrap.addEventListener("pointerup", event => {
  if (drag?.id !== event.pointerId || !drag.measuring || !measurements.active) return
  if (Math.hypot(event.clientX-drag.x, event.clientY-drag.y) >= DRAG_THRESHOLD) return
  const {x,y} = pointerPosition(event)
  if (y > layout().height) return
  const hit = pickAtom(projectedAtoms, x, y)
  if (hit) measurements.pick(hit.row)
})
viewerWrap.addEventListener("lostpointercapture", event => {
  if (drag?.id !== event.pointerId) return
  drag = null
  setDirtyState()
})

viewerWrap.addEventListener("wheel", event => {
  if (!view) return
  event.preventDefault()
  const factor = Math.exp(Math.max(-.5, Math.min(.5, -event.deltaY * (event.deltaMode ? .03 : .0017))))
  const next = Math.max(.05, Math.min(100, crop.zoom * factor))
  const {x,y} = pointerPosition(event)
  const {width, height} = layout()
  const d = (crop.zoom / next - 1) * view.width / width
  crop.pan = [crop.pan[0] + (x - width/2) * d, crop.pan[1] + (height/2 - y) * d]
  crop.zoom = next
  hover.hidden = true
  highlightPreset(null)
  setDirtyState()
  cameraMotion()
}, {passive:false})

for (const control of downloads) {
  control.addEventListener("click", () => saveImage(activeArgs, control.dataset.format, true))
}
graph.addEventListener("webglcontextlost", event => {
  event.preventDefault()
  renderer = null
  status.textContent = text("error.webgl")
})
graph.addEventListener("webglcontextrestored", () => onRender({detail:{args:activeArgs}}))
new ResizeObserver(() => {
  if (!renderer) return
  setDirtyState()
  schedule()
  Streamlit.setFrameHeight()
}).observe(document.querySelector(".viewer-shell"))

selectionModeButton.addEventListener("click", () => {
  if (selectionModeButton.disabled) {
    return
  }
  selectionModeActive = !selectionModeActive
  if (selectionModeActive) measurements.close()
  hideSelectionBox()
  selectionGesture = null
  updateSelectionControls()
})


clearSelectionButton.addEventListener("click", () => {
  if (clearSelectionButton.disabled) {
    return
  }
  draftSelectedIndices = []
  updateSelectionControls()
  void syncSelectionTrace()
})


confirmSelectionButton.addEventListener("click", () => {
  if (confirmSelectionButton.disabled) {
    return
  }
  waitingForSelection = true
  updateSelectionControls()
  Streamlit.setComponentValue(makeAtomSelectionBatchEvent(
    structureId,
    draftSelectedIndices,
    nextEventId(),
    viewRevision,
  ))
})


viewerWrap.addEventListener("pointerdown", event => {
  if (!isPrimarySelectionPointer(selectionModeActive, event)) {
    return
  }
  event.preventDefault()
  event.stopPropagation()
  const start = pointerPosition(event)
  if (start.y > layout().height) return
  selectionGesture = { pointerId: event.pointerId, start, end: start }
  viewerWrap.setPointerCapture?.(event.pointerId)
  showSelectionBox(start, start)
}, { capture: true })


viewerWrap.addEventListener("pointermove", event => {
  if (selectionGesture?.pointerId !== event.pointerId) {
    return
  }
  event.preventDefault()
  event.stopPropagation()
  const end = pointerPosition(event)
  selectionGesture.end = end
  showSelectionBox(selectionGesture.start, end)
}, { capture: true })


viewerWrap.addEventListener("pointerup", event => {
  if (selectionGesture?.pointerId !== event.pointerId) {
    return
  }
  event.preventDefault()
  event.stopPropagation()
  const start = selectionGesture.start
  const end = pointerPosition(event)
  const dragDistance = Math.hypot(end.x - start.x, end.y - start.y)
  selectionGesture = null
  viewerWrap.releasePointerCapture?.(event.pointerId)
  hideSelectionBox()
  if (dragDistance < DRAG_THRESHOLD) {
    const atom = pickAtom(projectedAtoms, end.x, end.y)
    if (atom !== null) {
      draftSelectedIndices = toggleAtomIndex(
        draftSelectedIndices,
        atom.selectionKey ?? atom.atomIndex,
      )
    }
  } else {
    draftSelectedIndices = addAtomIndices(
      draftSelectedIndices,
      new SelectionSpatialIndex(projectedAtoms).insideRectangle({
        x0: start.x,
        y0: start.y,
        x1: end.x,
        y1: end.y,
      }) ?? [],
    )
  }
  updateSelectionControls()
  void syncSelectionTrace()
}, { capture: true })


viewerWrap.addEventListener("pointercancel", event => {
  if (selectionGesture?.pointerId !== event.pointerId) {
    return
  }
  event.stopPropagation()
  selectionGesture = null
  hideSelectionBox()
}, { capture: true })


for (const control of orbitButtons) {
  control.addEventListener("click", async () => {
    try {
      highlightPreset(null)
      const step = normalizeAngleStep(angleStepInput.value)
      await showDraftCamera(orbitFromArrow(draftCamera, control.dataset.orbit, step))
    } catch (error) {
      status.textContent = text("error.adjust", {detail: error.message})
    }
  })
}


angleStepInput.addEventListener("change", persistViewerSession)


for (const control of axisButtons) {
  control.addEventListener("click", async () => {
    try {
      crop = defaultCrop()
      highlightPreset(null)
      await showDraftCamera(cameraFromAxisPreset(axisCameras, control.dataset.axis))
    } catch (error) {
      status.textContent = text("error.adjust", {detail: error.message})
    }
  })
}


button.addEventListener("click", () => {
  if (button.disabled) {
    return
  }
  waitingForPython = true
  pendingCameraId = nextEventId()
  setDirtyState()
  Streamlit.setComponentValue(makeApplyCameraEvent(
    structureId,
    pendingCameraId,
    draftCamera,
    viewRevision,
    draftViewport(),
    measurements.specs(),
  ))
})

Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, onRender)
Streamlit.setComponentReady()
setToolControlsEnabled(false)
