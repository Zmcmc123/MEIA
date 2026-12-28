import assert from "node:assert/strict"
import test from "node:test"
import { readFile } from "node:fs/promises"

import { AXIS_LABELS, NORMAL_MARKER_FRACTION, axisDirections } from "./axis-indicator.mjs"
import { cameraToRotationMatrix } from "./camera-state.mjs"


// 与 tests/test_viewer.py 共用同一份语料：期望值由 Python 的
// CameraState(...).rotation_matrix() 计算后写入。
const fixture = JSON.parse(
  await readFile(new URL("../../../../../tests/fixtures/axis_directions.json", import.meta.url), "utf8"),
)
const TOLERANCE = fixture.tolerance


function plotlyCamera(camera) {
  const vector = ([x, y, z]) => ({ x, y, z })
  return {
    eye: vector(camera.eye),
    up: vector(camera.up),
    center: vector(camera.center),
    projection: { type: "orthographic" },
  }
}


function assertCloseVector(actual, expected, what) {
  assert.equal(actual.length, expected.length, `${what}: length`)
  expected.forEach((component, index) => {
    assert.ok(
      Math.abs(actual[index] - component) <= TOLERANCE,
      `${what}[${index}]: ${actual[index]} is not within ${TOLERANCE} of ${component}`,
    )
  })
}


for (const fixtureCase of fixture.cases) {
  test(`shared fixture "${fixtureCase.id}": matrix and axis directions match Python`, () => {
    const rotation = cameraToRotationMatrix(plotlyCamera(fixtureCase.camera))
    assert.equal(rotation.length, 3)
    rotation.forEach((row, index) => assertCloseVector(row, fixtureCase.rotation_matrix[index], `rotation[${index}]`))

    const directions = axisDirections(rotation, fixtureCase.vectors)
    assert.equal(directions.length, 3)

    directions.forEach((direction, index) => {
      const expected = fixtureCase.expected[index]
      assert.equal(direction.label, expected.label)
      assert.equal(direction.kind, expected.kind)
      if (direction.kind === "normal") {
        assert.equal(direction.facing, expected.projected[2] > 0 ? "toward" : "away")
      }
      assertCloseVector([direction.dx, direction.dy], expected.direction, `${fixtureCase.id} ${expected.label}`)
    })
    assert.deepEqual(directions.map(direction => direction.label), [...AXIS_LABELS])
  })
}


test("the shared fixture exercises both marker kinds", () => {
  const kinds = new Set(fixture.cases.flatMap(fixtureCase => fixtureCase.expected.map(axis => axis.kind)))
  assert.deepEqual([...kinds].sort(), ["arrow", "normal"])
  assert.equal(NORMAL_MARKER_FRACTION, fixture.normal_marker_fraction)
})


test("an axis turns into the normal marker below 12% of its rotated length", () => {
  const lookingAlongZ = cameraToRotationMatrix(plotlyCamera({
    eye: [0, 0, 4], up: [0, 1, 0], center: [0, 0, 0],
  }))
  const tilted = (degrees, axis) => {
    const radians = degrees * Math.PI / 180
    const vector = [0, 0, Math.cos(radians)]
    vector[axis] = Math.sin(radians)
    return vector
  }

  const directions = axisDirections(
    lookingAlongZ,
    [tilted(6.5, 0), tilted(7, 1), [0, 0, 4]],
  )

  assert.deepEqual(directions, [
    { label: "a", kind: "normal", dx: 0, dy: 0, facing: "toward" },
    { label: "b", kind: "arrow", dx: 0, dy: 1 },
    { label: "c", kind: "normal", dx: 0, dy: 0, facing: "toward" },
  ])
})


test("arrows are unit screen vectors that follow the camera", () => {
  const identity = cameraToRotationMatrix(plotlyCamera({
    eye: [0, 0, 4], up: [0, 1, 0], center: [0, 0, 0],
  }))
  const towardsViewer = cameraToRotationMatrix(plotlyCamera({
    eye: [0, -4, 0], up: [0, 0, 1], center: [0, 0, 0],
  }))
  const vectors = [[6, 0, 0], [0, 3, 0], [0, 0, 9]]

  const front = axisDirections(identity, vectors)
  assert.deepEqual(front, [
    { label: "a", kind: "arrow", dx: 1, dy: 0 },
    { label: "b", kind: "arrow", dx: 0, dy: 1 },
    { label: "c", kind: "normal", dx: 0, dy: 0, facing: "toward" },
  ])
  front.filter(direction => direction.kind === "arrow").forEach(direction => {
    assert.ok(Math.abs(Math.hypot(direction.dx, direction.dy) - 1) <= TOLERANCE)
  })

  // 从 -y 方向观察：a 仍向右，c 向上，b 正轴背向观察者。
  assert.deepEqual(axisDirections(towardsViewer, vectors), [
    { label: "a", kind: "arrow", dx: 1, dy: 0 },
    { label: "b", kind: "normal", dx: 0, dy: 0, facing: "away" },
    { label: "c", kind: "arrow", dx: 0, dy: 1 },
  ])
})


test("malformed input and zero-length axes are hidden", () => {
  const rotation = cameraToRotationMatrix({})
  const vectors = [[3, 0, 0], [0, 3, 0], [0, 0, 3]]

  assert.deepEqual(axisDirections(rotation, null), [])
  assert.deepEqual(axisDirections(rotation, undefined), [])
  assert.deepEqual(axisDirections(null, vectors), [])
  assert.deepEqual(axisDirections([[1, 0, 0], [0, 1, 0]], vectors), [])
  assert.deepEqual(axisDirections(rotation, [[3, 0, 0], [0, 3, 0]]), [])
  assert.deepEqual(axisDirections(rotation, [[3, 0], [0, 3, 0], [0, 0, 3]]), [])
  assert.deepEqual(axisDirections(rotation, [["3", 0, 0], [0, 3, 0], [0, 0, 3]]), [])
  assert.deepEqual(axisDirections(rotation, [[Number.NaN, 0, 0], [0, 3, 0], [0, 0, 3]]), [])
  assert.deepEqual(axisDirections(rotation, [[3, 0, 0], [0, Number.POSITIVE_INFINITY, 0], [0, 0, 3]]), [])
  // 任一晶轴长度为零时整体隐藏，而不是只画其余两根。
  assert.deepEqual(axisDirections(rotation, [[3, 0, 0], [0, 0, 0], [0, 0, 3]]), [])
})


test("cameraToRotationMatrix rejects degenerate cameras like the Python side", () => {
  assert.throws(() => cameraToRotationMatrix(plotlyCamera({ eye: [0, 0, 0], up: [0, 1, 0], center: [0, 0, 0] })), /non-zero/)
  assert.throws(() => cameraToRotationMatrix(plotlyCamera({ eye: [0, 0, 4], up: [0, 0, 1], center: [0, 0, 0] })), /parallel/)
})
