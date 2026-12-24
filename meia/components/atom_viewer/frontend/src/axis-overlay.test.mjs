import assert from "node:assert/strict"
import test from "node:test"
import { readFile } from "node:fs/promises"

import { axisDirections } from "./axis-indicator.mjs"
import {
  OVERLAY_SIZE,
  axisOverlayLayout,
  axisOverlayPrimitives,
  writeAxisOverlay,
} from "./axis-overlay.mjs"
import { cameraToRotationMatrix } from "./camera-state.mjs"


const arrow = (label, dx, dy) => ({ label, kind: "arrow", dx, dy })
const normal = label => ({ label, kind: "normal", dx: 0, dy: 0 })
const ofPart = (primitives, part) => primitives.filter(primitive => primitive.part === part)
const distanceFrom = (point, origin) => Math.hypot(point.x - origin.x, point.y - origin.y)
const TOLERANCE = 1e-9


function assertClose(actual, expected, what) {
  assert.ok(
    Math.abs(actual - expected) <= TOLERANCE,
    `${what}: ${actual} is not within ${TOLERANCE} of ${expected}`,
  )
}


test("empty or unusable directions hide the overlay", () => {
  assert.deepEqual(axisOverlayPrimitives([]), [])
  for (const invalid of [null, undefined, "abc", 3, {}]) {
    assert.deepEqual(axisOverlayPrimitives(invalid), [])
  }
  const unusable = [
    { label: "a", dx: 1, dy: 0 },
    arrow("a", 0, 0),
    arrow("a", NaN, 1),
    arrow("a", 1, Infinity),
    { label: "a", kind: "arrow", dx: "1", dy: 0 },
    arrow("", 1, 0),
    arrow(null, 1, 0),
    null,
    7,
  ]
  for (const direction of unusable) {
    assert.deepEqual(axisOverlayPrimitives([direction]), [])
  }
  // 可用条目照常绘制，非法条目被忽略。
  const primitives = axisOverlayPrimitives([arrow("b", 0, 1), { label: "c" }])
  assert.deepEqual(ofPart(primitives, "label").map(label => label.text), ["b"])
})


test("the layout is rejected when the panel cannot hold arrows", () => {
  for (const size of [null, {}, { width: 0, height: 92 }, { width: 88, height: -1 }, { width: "88", height: 92 }]) {
    assert.throws(() => axisOverlayLayout(size), TypeError)
    assert.throws(() => axisOverlayPrimitives([arrow("a", 1, 0)], size), TypeError)
  }
  assert.deepEqual(axisOverlayPrimitives([arrow("a", 1, 0)], { width: 40, height: 40 }), [])
})


test("arrows share the origin and have the layout length whatever the input scale", () => {
  const layout = axisOverlayLayout()
  const { origin, arrowLength } = layout
  assert.deepEqual({ ...OVERLAY_SIZE }, { width: 88, height: 92 })
  assert.equal(origin.x, 44)
  assert.equal(origin.y, 46)
  assert.equal(arrowLength, 24)

  const primitives = axisOverlayPrimitives([arrow("a", 2, 0), arrow("b", 0, -3), arrow("c", 3, 4)])
  const heads = ofPart(primitives, "head")
  const shafts = ofPart(primitives, "shaft")
  assert.equal(heads.length, 3)
  assert.equal(shafts.length, 3)

  for (const [index, [ux, uy]] of [[1, 0], [0, -1], [0.6, 0.8]].entries()) {
    const [tip, left, right] = heads[index].points
    const shaft = shafts[index]
    // 长度归一：尖端到原点恰为 arrowLength，方向与输入一致。
    assertClose(distanceFrom({ x: tip[0], y: tip[1] }, origin), arrowLength, "tip distance")
    assertClose(tip[0], origin.x + ux * arrowLength, "tip x")
    assertClose(tip[1], origin.y - uy * arrowLength, "tip y")
    // 箭杆从原点出发，止于箭头底部。
    assert.deepEqual([shaft.x1, shaft.y1], [origin.x, origin.y])
    assertClose(shaft.x2, origin.x + ux * (arrowLength - 6), "shaft end x")
    assertClose(shaft.y2, origin.y - uy * (arrowLength - 6), "shaft end y")
    // 箭头是等腰三角形：两翼到尖点的距离相同，底边垂直于箭杆。
    assertClose(
      Math.hypot(left[0] - tip[0], left[1] - tip[1]),
      Math.hypot(right[0] - tip[0], right[1] - tip[1]),
      "head wing",
    )
    const midpoint = { x: (left[0] + right[0]) / 2, y: (left[1] + right[1]) / 2 }
    assertClose(midpoint.x, shaft.x2, "head base x")
    assertClose(midpoint.y, shaft.y2, "head base y")
  }
})


test("local coordinates run y-down while directions run y-up", () => {
  const { origin } = axisOverlayLayout()
  const primitives = axisOverlayPrimitives([arrow("c", 0, 1), arrow("a", -1, 0)])
  const [upTip] = ofPart(primitives, "head")[0].points
  assert.ok(upTip[1] < origin.y, "a screen-up arrow is drawn above the origin")
  assert.equal(upTip[0], origin.x)
  const [leftTip] = ofPart(primitives, "head")[1].points
  assert.ok(leftTip[0] < origin.x, "a screen-left arrow is drawn left of the origin")
  assert.equal(leftTip[1], origin.y)
})


test("the origin marker depends on whether an axis is end-on", () => {
  const { origin } = axisOverlayLayout()
  const plain = axisOverlayPrimitives([arrow("a", 1, 0), arrow("b", 0, 1), arrow("c", -1, -1)])
  assert.deepEqual(ofPart(plain, "origin").map(({ cx, cy, r }) => [cx, cy, r]), [[origin.x, origin.y, 1.5]])
  assert.equal(ofPart(plain, "ring").length, 0)
  assert.equal(ofPart(plain, "dot").length, 0)
  assert.equal(ofPart(plain, "origin").length, 1)

  const mixed = axisOverlayPrimitives([arrow("a", 1, 0), normal("b"), normal("c")])
  assert.equal(ofPart(mixed, "origin").length, 0)
  assert.deepEqual(ofPart(mixed, "ring").map(({ cx, cy }) => [cx, cy]), [[origin.x, origin.y]])
  assert.deepEqual(ofPart(mixed, "dot").map(({ cx, cy }) => [cx, cy]), [[origin.x, origin.y]])
  assert.ok(ofPart(mixed, "dot")[0].r < ofPart(mixed, "ring")[0].r, "a dot inside a circle")
  assert.equal(ofPart(mixed, "head").length, 1)

  // 退化轴标签沿 45°、135°、-45° 排在标记外缘之外。
  const { endOnRadius, labelGap, labelHalfWidth, labelHalfHeight, arrowLength } = axisOverlayLayout()
  const diagonal = Math.SQRT1_2
  const reach = endOnRadius + labelGap
  const support = diagonal * (labelHalfWidth + labelHalfHeight)
  const expected = [
    [origin.x + arrowLength + labelGap + labelHalfWidth, origin.y],
    [origin.x + diagonal * (reach + support), origin.y - diagonal * (reach + support)],
    [origin.x - diagonal * (reach + support), origin.y - diagonal * (reach + support)],
  ]
  const labels = ofPart(mixed, "label")
  assert.deepEqual(labels.map(label => label.text), ["a", "b", "c"])
  labels.forEach((label, index) => {
    assertClose(label.x, expected[index][0], `label ${label.text} x`)
    assertClose(label.y, expected[index][1], `label ${label.text} y`)
  })

  const allEndOn = axisOverlayPrimitives([normal("a"), normal("b"), normal("c")])
  assert.equal(ofPart(allEndOn, "head").length, 0)
  assert.deepEqual(ofPart(allEndOn, "label").map(label => label.text), ["a", "b", "c"])
  const third = ofPart(allEndOn, "label")[2]
  assert.ok(third.x > origin.x && third.y > origin.y, "the third end-on label sits down-right")
})


test("labels stay inside the panel and clear of their arrow for any direction", () => {
  let seed = 20261224
  const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0
    return seed / 2 ** 32
  }
  const sizes = [OVERLAY_SIZE, { width: 60, height: 120 }, { width: 200, height: 64 }, { width: 61, height: 61 }]
  for (const size of sizes) {
    const layout = axisOverlayLayout(size)
    for (let sample = 0; sample < 300; sample += 1) {
      const directions = ["a", "b", "c"].map((label, index) => {
        const angle = random() * 2 * Math.PI
        return sample % 5 === 0 && index > 0
          ? normal(label)
          : arrow(label, Math.cos(angle), Math.sin(angle))
      })
      const primitives = axisOverlayPrimitives(directions, size)
      const labels = ofPart(primitives, "label")
      assert.equal(labels.length, 3)
      for (const label of labels) {
        assert.ok(label.x - layout.labelHalfWidth >= 0, `${label.text} crosses the left edge`)
        assert.ok(label.x + layout.labelHalfWidth <= size.width, `${label.text} crosses the right edge`)
        assert.ok(label.y - layout.labelHalfHeight >= 0, `${label.text} crosses the top edge`)
        assert.ok(label.y + layout.labelHalfHeight <= size.height, `${label.text} crosses the bottom edge`)
      }
      // 箭头标签的占位框沿箭头方向量到原点的距离不小于 尖端 + 间隙。
      directions.forEach((direction, index) => {
        if (direction.kind !== "arrow") {
          return
        }
        const label = labels.find(candidate => candidate.text === direction.label)
        const along = (label.x - layout.origin.x) * direction.dx - (label.y - layout.origin.y) * direction.dy
        const support = Math.abs(direction.dx) * layout.labelHalfWidth + Math.abs(direction.dy) * layout.labelHalfHeight
        assert.ok(along - support >= layout.arrowLength + layout.labelGap - TOLERANCE, `${direction.label} overlaps its arrow`)
      })
    }
  }
})


test("primitives are ordered for painting: marker, arrows, then labels", () => {
  const primitives = axisOverlayPrimitives([arrow("a", 1, 0), normal("b"), arrow("c", 0, 1)])
  assert.deepEqual(
    primitives.map(primitive => `${primitive.type}:${primitive.part}`),
    [
      "circle:ring",
      "circle:dot",
      "line:shaft",
      "polygon:head",
      "line:shaft",
      "polygon:head",
      "text:label",
      "text:label",
      "text:label",
    ],
  )
})


const fixture = JSON.parse(
  await readFile(new URL("../../../../../tests/fixtures/axis_directions.json", import.meta.url), "utf8"),
)


function plotlyCamera(camera) {
  const vector = ([x, y, z]) => ({ x, y, z })
  return {
    eye: vector(camera.eye),
    up: vector(camera.up),
    center: vector(camera.center),
    projection: { type: "orthographic" },
  }
}


test("shared fixture: the overlay draws what axisDirections reports", () => {
  for (const fixtureCase of fixture.cases) {
    const directions = axisDirections(
      cameraToRotationMatrix(plotlyCamera(fixtureCase.camera)),
      fixtureCase.vectors,
    )
    const primitives = axisOverlayPrimitives(directions)
    const arrows = fixtureCase.expected.filter(axis => axis.kind === "arrow").length
    const endOn = fixtureCase.expected.length - arrows
    assert.equal(ofPart(primitives, "head").length, arrows, fixtureCase.id)
    assert.equal(ofPart(primitives, "ring").length, endOn > 0 ? 1 : 0, fixtureCase.id)
    assert.equal(ofPart(primitives, "origin").length, endOn > 0 ? 0 : 1, fixtureCase.id)
    assert.deepEqual(ofPart(primitives, "label").map(label => label.text), ["a", "b", "c"], fixtureCase.id)
    // 箭头尖端的屏幕方向与共享语料一致（局部坐标 y 向下）。
    const { origin, arrowLength } = axisOverlayLayout()
    const heads = ofPart(primitives, "head")
    let arrowIndex = 0
    directions.forEach((direction, index) => {
      if (direction.kind !== "arrow") {
        return
      }
      const [tipX, tipY] = heads[arrowIndex].points[0]
      arrowIndex += 1
      assertClose(tipX - origin.x, fixtureCase.expected[index].direction[0] * arrowLength, `${fixtureCase.id} tip x`)
      assertClose(origin.y - tipY, fixtureCase.expected[index].direction[1] * arrowLength, `${fixtureCase.id} tip y`)
    })
  }

  // 默认相机下的立方晶胞：a、b 向下分开，c 向上，与二维指示相同。
  const [cubic] = axisOverlayPrimitives(
    axisDirections(cameraToRotationMatrix(plotlyCamera(fixture.cases[0].camera)), fixture.cases[0].vectors),
  )
  assert.equal(cubic.part, "origin")
})


function fakeDocument() {
  const createElement = (namespace, name) => {
    const element = {
      namespace,
      name,
      attributes: {},
      children: [],
      textContent: "",
      setAttribute(attribute, value) {
        this.attributes[attribute] = String(value)
      },
      replaceChildren(...nodes) {
        this.children = []
        for (const node of nodes) {
          this.children.push(...(node.type === "fragment" ? node.children : [node]))
        }
      },
    }
    return element
  }
  return {
    createElementNS: createElement,
    createDocumentFragment: () => ({ type: "fragment", children: [], append(child) {
      this.children.push(child)
    } }),
  }
}


test("the DOM writer maps primitives onto SVG elements without innerHTML", () => {
  const doc = fakeDocument()
  const svg = doc.createElementNS("http://www.w3.org/2000/svg", "svg")
  const primitives = axisOverlayPrimitives([arrow("a", 1, 0), normal("b"), normal("c")])
  writeAxisOverlay(svg, primitives, doc)

  assert.equal(svg.children.length, primitives.length)
  svg.children.forEach((element, index) => {
    const primitive = primitives[index]
    assert.equal(element.namespace, "http://www.w3.org/2000/svg")
    assert.equal(element.name, primitive.type)
    assert.equal(element.attributes.class, `axis-overlay-${primitive.part}`)
  })
  const [ring, dot, shaft, head, ...labels] = svg.children
  assert.deepEqual(ring.attributes, { cx: "44", cy: "46", r: "3.4", class: "axis-overlay-ring" })
  assert.deepEqual(dot.attributes, { cx: "44", cy: "46", r: "0.9", class: "axis-overlay-dot" })
  assert.deepEqual(shaft.attributes, { x1: "44", y1: "46", x2: "62", y2: "46", class: "axis-overlay-shaft" })
  assert.deepEqual(
    head.attributes,
    { points: "68,46 62,48.4 62,43.6", class: "axis-overlay-head" },
  )
  assert.deepEqual(labels.map(label => [label.name, label.textContent]), [["text", "a"], ["text", "b"], ["text", "c"]])
  assert.deepEqual(labels[0].attributes, { x: "76.5", y: "46", class: "axis-overlay-label" })

  // 再次写入时整体替换，空列表清空内容。
  writeAxisOverlay(svg, axisOverlayPrimitives([arrow("c", 0, 1)]), doc)
  assert.deepEqual(svg.children.map(element => element.name), ["circle", "line", "polygon", "text"])
  writeAxisOverlay(svg, [], doc)
  assert.equal(svg.children.length, 0)
})
