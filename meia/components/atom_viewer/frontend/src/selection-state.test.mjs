import assert from "node:assert/strict"
import test from "node:test"

import {
  addAtomIndices,
  atomSelectionFromPoint,
  makeAtomSelectionBatchEvent,
  normalizeAtomIndices,
  projectAtomScreenPositions,
  toggleAtomIndex,
} from "./selection-state.mjs"


test("atom trace point is converted to a typed selection", () => {
  assert.deepEqual(
    atomSelectionFromPoint({
      data: { meta: { meia_role: "atoms" } },
      customdata: [2, "Si"],
    }),
    { atomIndex: 2, atomSymbol: "Si" },
  )
})


test("replica customdata selects the original atom identity", () => {
  assert.deepEqual(
    atomSelectionFromPoint({
      data: { meta: { meia_role: "atoms" } },
      customdata: [4, "O", [-1, 0, 0], [-1, 0, 0]],
    }),
    { atomIndex: 4, atomSymbol: "O" },
  )
})


test("non-atom traces and malformed customdata are ignored", () => {
  assert.equal(atomSelectionFromPoint({}), null)
  assert.equal(atomSelectionFromPoint({ customdata: [2, "Si"] }), null)
  const atomPoint = (customdata) => ({
    data: { meta: { meia_role: "atoms" } },
    customdata,
  })
  assert.equal(atomSelectionFromPoint(atomPoint([1])), null)
  assert.equal(atomSelectionFromPoint(atomPoint([true, "O"])), null)
  assert.equal(atomSelectionFromPoint(atomPoint([-1, "O"])), null)
  assert.equal(atomSelectionFromPoint(atomPoint([1, ""])), null)
  assert.equal(
    atomSelectionFromPoint({
      data: { meta: { meia_role: "bond" } },
      customdata: [1, "O"],
    }),
    null,
  )
})


test("local atom selection is canonical and click toggles without an event", () => {
  assert.deepEqual(normalizeAtomIndices([3, 1, 3]), [1, 3])
  assert.deepEqual(toggleAtomIndex([1, 3], 1), [3])
  assert.deepEqual(toggleAtomIndex([1, 3], 2), [1, 2, 3])
  assert.deepEqual(addAtomIndices([1], [2, 0, 1]), [0, 1, 2])
  assert.throws(() => normalizeAtomIndices([true]), /atom index/)
})


test("Plotly camera matrices project atom trace centers into overlay pixels", () => {
  const identity = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]
  const graph = {
    _fullLayout: {
      scene: {
        _scene: {
          container: {
            getBoundingClientRect: () => ({
              left: 10,
              top: 20,
              width: 200,
              height: 100,
            }),
          },
          glplot: {
            cameraParams: {
              model: identity,
              view: identity,
              projection: identity,
            },
          },
          traces: {
            atoms: {
              data: {
                meta: { meia_role: "atoms" },
                customdata: [[4, "O"], [7, "H"]],
              },
              dataPoints: [[0, 0, 0], [1, 1, 0]],
            },
          },
        },
      },
    },
  }

  assert.deepEqual(
    projectAtomScreenPositions(graph, { left: 0, top: 0 }),
    [
      { atomIndex: 4, atomSymbol: "O", x: 110, y: 70, depth: 0 },
      { atomIndex: 7, atomSymbol: "H", x: 210, y: 20, depth: 0 },
    ],
  )
})


test("batch confirmation event carries the complete canonical index set", () => {
  assert.deepEqual(
    makeAtomSelectionBatchEvent("structure-a", [3, 1, 3], "event-2", "structure-a:r1"),
    {
      event_type: "select_atoms",
      event_id: "event-2",
      structure_id: "structure-a",
      view_revision: "structure-a:r1",
      atom_indices: [1, 3],
    },
  )
  assert.throws(
    () => makeAtomSelectionBatchEvent("structure-a", [1], "event-2", null),
    /viewRevision/,
  )
  assert.throws(
    () => makeAtomSelectionBatchEvent("structure-a", [false], "event-2", "structure-a:r1"),
    /atom index/,
  )
})
