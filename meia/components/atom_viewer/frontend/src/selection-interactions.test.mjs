import assert from "node:assert/strict"
import test from "node:test"


test("selection capture accepts only a primary pointer gesture, never a wheel", async () => {
  const { isPrimarySelectionPointer } = await import("./selection-interactions.mjs")

  assert.equal(
    isPrimarySelectionPointer(true, {type: "pointerdown", button: 0}),
    true,
  )
  assert.equal(
    isPrimarySelectionPointer(true, {type: "wheel", button: 0}),
    false,
  )
  assert.equal(
    isPrimarySelectionPointer(true, {type: "pointerdown", button: 2}),
    false,
  )
  assert.equal(
    isPrimarySelectionPointer(false, {type: "pointerdown", button: 0}),
    false,
  )
})


test("viewer blocks secondary-button gestures but keeps primary input", async () => {
  const { shouldBlockViewerGesture } = await import("./selection-interactions.mjs")

  for (const event of [
    {type: "pointerdown", button: 2, buttons: 2},
    {type: "pointermove", button: -1, buttons: 2},
    {type: "pointerup", button: 2, buttons: 0},
    {type: "mousedown", button: 2, buttons: 2},
    {type: "mousemove", button: -1, buttons: 2},
    {type: "mouseup", button: 2, buttons: 0},
    {type: "auxclick", button: 2, buttons: 0},
    {type: "contextmenu", button: 2, buttons: 0},
  ]) {
    assert.equal(shouldBlockViewerGesture(event), true, event.type)
  }

  for (const event of [
    {type: "pointerdown", button: 0, buttons: 1},
    {type: "pointermove", button: -1, buttons: 1},
    {type: "pointerup", button: 0, buttons: 0},
    {type: "mousedown", button: 0, buttons: 1},
    {type: "mousemove", button: -1, buttons: 1},
    {type: "mouseup", button: 0, buttons: 0},
    {type: "wheel", button: 0, buttons: 0},
  ]) {
    assert.equal(shouldBlockViewerGesture(event), false, event.type)
  }
})


test("atom screen projection runs only while batch selection is active", async () => {
  const { shouldProjectSelectionAtoms } = await import("./selection-interactions.mjs")

  assert.equal(shouldProjectSelectionAtoms(true, true), true)
  assert.equal(shouldProjectSelectionAtoms(true, false), false)
  assert.equal(shouldProjectSelectionAtoms(false, true), false)
})


test("selection clicks never refresh the camera-interaction clock", async () => {
  const { shouldMarkCameraInteraction } = await import("./selection-interactions.mjs")

  assert.equal(
    shouldMarkCameraInteraction(false, {type: "pointerdown", button: 0}),
    true,
  )
  assert.equal(
    shouldMarkCameraInteraction(false, {type: "pointermove", buttons: 1}),
    true,
  )
  assert.equal(
    shouldMarkCameraInteraction(false, {type: "pointermove", buttons: 0}),
    false,
  )
  assert.equal(
    shouldMarkCameraInteraction(false, {type: "pointerup", button: 0}),
    true,
  )
  assert.equal(
    shouldMarkCameraInteraction(true, {type: "pointerdown", button: 0}),
    false,
  )
  assert.equal(
    shouldMarkCameraInteraction(true, {type: "click", button: 0}),
    false,
  )
  assert.equal(
    shouldMarkCameraInteraction(true, {type: "wheel"}),
    true,
  )
})


test("selection mode consumes the synthetic click before Plotly sees it", async () => {
  const { shouldConsumeSelectionClick } = await import("./selection-interactions.mjs")

  assert.equal(
    shouldConsumeSelectionClick(true, {type: "click", button: 0}),
    true,
  )
  assert.equal(
    shouldConsumeSelectionClick(false, {type: "click", button: 0}),
    false,
  )
  assert.equal(
    shouldConsumeSelectionClick(true, {type: "wheel"}),
    false,
  )
})


test("selection mode isolates touch gestures from the Plotly scene", async () => {
  const { installSelectionTouchGuard } = await import("./selection-interactions.mjs")
  const listeners = new Map()
  let selectionModeActive = true
  installSelectionTouchGuard(
    {
      addEventListener(type, handler, options) {
        listeners.set(type, {handler, options})
      },
    },
    () => selectionModeActive,
  )

  // Plotly 通过 touchstart/touchmove/touchend/touchcancel 旋转场景；拦截必须发生在
  // 捕获阶段且 passive: false，否则 preventDefault 无效。
  assert.deepEqual(
    [...listeners.keys()],
    ["touchstart", "touchmove", "touchend", "touchcancel"],
  )
  for (const [type, {handler, options}] of listeners) {
    assert.deepEqual(options, {capture: true, passive: false}, type)

    const touched = {type, prevented: 0, stopped: 0}
    touched.preventDefault = () => {
      touched.prevented += 1
    }
    touched.stopPropagation = () => {
      touched.stopped += 1
    }

    handler(touched)
    assert.deepEqual([touched.prevented, touched.stopped], [1, 1], type)

    // 选择模式关闭后，同一条触摸事件必须原样放行给 Plotly。
    selectionModeActive = false
    handler(touched)
    assert.deepEqual([touched.prevented, touched.stopped], [1, 1], type)
    selectionModeActive = true
  }

  // 指针事件由框选手势自己处理，不由这一层拦截。
  const pointer = {type: "pointerdown", prevented: 0, stopped: 0}
  pointer.preventDefault = () => {
    pointer.prevented += 1
  }
  pointer.stopPropagation = () => {
    pointer.stopped += 1
  }
  listeners.get("touchstart").handler(pointer)
  assert.deepEqual([pointer.prevented, pointer.stopped], [0, 0])
})


