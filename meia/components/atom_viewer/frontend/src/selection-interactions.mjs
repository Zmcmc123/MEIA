export function isPrimarySelectionPointer(selectionModeActive, event) {
  return (
    Boolean(selectionModeActive)
    && event?.type === "pointerdown"
    && event.button === 0
  )
}


const SECONDARY_BUTTON = 2
const SECONDARY_BUTTON_MASK = 2


export function shouldBlockViewerGesture(event) {
  if (event?.type === "contextmenu") {
    return true
  }
  if (["pointermove", "mousemove"].includes(event?.type)) {
    return (event.buttons & SECONDARY_BUTTON_MASK) !== 0
  }
  if ([
    "pointerdown",
    "pointerup",
    "mousedown",
    "mouseup",
    "auxclick",
  ].includes(event?.type)) {
    return event.button === SECONDARY_BUTTON
  }
  return false
}


export function shouldProjectSelectionAtoms(
  batchSelectionEnabled,
  selectionModeActive,
) {
  return Boolean(batchSelectionEnabled) && Boolean(selectionModeActive)
}


export function shouldMarkCameraInteraction(selectionModeActive, event) {
  if (event?.type === "wheel") {
    return true
  }
  if (selectionModeActive) {
    return false
  }
  if (event?.type === "pointermove") {
    return (event.buttons & 1) !== 0
  }
  return [
    "pointerdown",
    "pointerup",
    "touchstart",
    "touchmove",
    "touchend",
  ].includes(event?.type)
}


export function shouldConsumeSelectionClick(selectionModeActive, event) {
  return Boolean(selectionModeActive) && event?.type === "click"
}


export const TOUCH_EVENTS = Object.freeze([
  "touchstart",
  "touchmove",
  "touchend",
  "touchcancel",
])


// 对 pointerdown 调用 preventDefault 只取消兼容的鼠标事件，不会取消 touch 事件；
// Plotly 的三维场景恰恰通过 touch 事件旋转，所以选择模式必须单独拦截它们。
export function shouldBlockSelectionTouch(selectionModeActive, event) {
  return Boolean(selectionModeActive) && TOUCH_EVENTS.includes(event?.type)
}


export function installSelectionTouchGuard(element, selectionModeActive) {
  const handler = event => {
    if (!shouldBlockSelectionTouch(selectionModeActive(), event)) {
      return
    }
    event.preventDefault()
    event.stopPropagation()
  }
  // 只有 passive: false 才允许 preventDefault；捕获阶段先于 Plotly 的监听器。
  for (const eventName of TOUCH_EVENTS) {
    element.addEventListener(eventName, handler, {capture: true, passive: false})
  }
}
