import assert from "node:assert/strict"
import test from "node:test"

import {
  loadViewerSessionState,
  reconcileViewerSessionState,
  saveViewerSessionState,
} from "./viewer-session-state.mjs"


function memoryStorage() {
  const values = new Map()
  return {
    getItem(key) {
      return values.get(key) ?? null
    },
    setItem(key, value) {
      values.set(key, value)
    },
  }
}


const state = {
  draftCamera: {
    eye: {x: 2, y: 0, z: 1},
    up: {x: 0, y: 0, z: 1},
    center: {x: 0, y: 0, z: 0},
    projection: {type: "orthographic"},
  },
  crop: {origin:[1,2,3], span:15.5, zoom:1.5, pan:[-2,1]},
  selectionModeActive: true,
  pythonSelectedIndices: [1],
  draftSelectedIndices: [1, 3],
  angleStep: 17.5,
}


test("viewer interaction state survives a component iframe reload", () => {
  const storage = memoryStorage()

  saveViewerSessionState(storage, "structure-a", "revision-a", state)

  assert.deepEqual(
    loadViewerSessionState(storage, "structure-a", "revision-a"),
    state,
  )
})


test("render reconciliation preserves every 3D draft when Python selection is unchanged", () => {
  assert.deepEqual(
    reconcileViewerSessionState(state, [1]),
    state,
  )
})


test("render reconciliation resets only selection drafts after an external selection", () => {
  assert.deepEqual(
    reconcileViewerSessionState(state, [2]),
    {
      ...state,
      pythonSelectedIndices: [2],
      draftSelectedIndices: [2],
    },
  )
})


test("viewer interaction state is isolated by structure and view revision", () => {
  const storage = memoryStorage()
  saveViewerSessionState(storage, "structure-a", "revision-a", state)

  assert.equal(
    loadViewerSessionState(storage, "structure-b", "revision-a"),
    null,
  )
  assert.equal(
    loadViewerSessionState(storage, "structure-a", "revision-b"),
    null,
  )
})


test("malformed or unavailable browser storage fails closed", () => {
  const malformed = {
    getItem() {
      return "not-json"
    },
  }
  const unavailable = {
    getItem() {
      throw new Error("blocked")
    },
    setItem() {
      throw new Error("blocked")
    },
  }

  assert.equal(
    loadViewerSessionState(malformed, "structure-a", "revision-a"),
    null,
  )
  assert.equal(
    loadViewerSessionState(unavailable, "structure-a", "revision-a"),
    null,
  )
  assert.doesNotThrow(
    () => saveViewerSessionState(
      unavailable,
      "structure-a",
      "revision-a",
      state,
    ),
  )
})



test("only an acknowledged camera event carries its closeup through a revision change", () => {
  const storage = memoryStorage()
  const closeup = {...state, crop:{...state.crop, preset:"gas"}}
  saveViewerSessionState(storage, "a", "revision-a", closeup, "apply-1")
  assert.equal(loadViewerSessionState(storage, "a", "revision-b", "apply-2"), null)
  assert.equal(loadViewerSessionState(storage, "b", "revision-b", "apply-1"), null)
  assert.deepEqual(loadViewerSessionState(storage, "a", "revision-b", "apply-1"), closeup)
  saveViewerSessionState(storage, "a", "revision-b", closeup)
  assert.equal(loadViewerSessionState(storage, "a", "revision-c", "apply-1"), null)
})
