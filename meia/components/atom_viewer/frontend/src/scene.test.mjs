import test from "node:test"
import assert from "node:assert/strict"
import { annotationLayout, drawAnnotations } from "./annotations.mjs"
import {
  closeupCamera, frame, instanceBuffers, materialStrength,
  pickAtom, projectAtoms, surfaceBuffers, viewportForFrame, viewportMatches,
} from "./scene.mjs"

const scene = {
  points: [[0,0,0], [1.62,0,0], [0,0,2]],
  radii: [.666,.396,.186],
  colors: ["#5386C6","#F31B1B","#FDFDFD"],
  strengths: [1,.3,1], source: [2,4,6], protected:[false,true,true],
  bondRadius:.1, bonds:[[0,1,[.945,0,0]]], lines:[],
}

test("per-atom strength wins over distance and selection, including its half-bond", () => {
  const selected = new Set([4])
  assert.equal(materialStrength(scene, 0, selected), -1)
  assert.equal(materialStrength(scene, 1, selected), .3)
  assert.equal(materialStrength(scene, 2, selected), 1)
  selected.add(2)
  assert.equal(materialStrength(scene, 0, selected), 1)
  const {balls, rods} = instanceBuffers(scene, selected)
  assert.equal(rods.length, 46)
  assert.equal(rods[23], Math.fround(.945))
  for (const i of [0,23]) {
    assert.deepEqual(rods.slice(i+12,i+16), balls.slice(i+12,i+16))
  }
  assert.equal(rods[38], Math.fround(.3))
  assert.equal(rods[15], 1)
})

test("zoom and pan preserve source identities and pick the front sphere", () => {
  const camera = closeupCamera({eye:[0,0,1], up:[0,1,0]})
  const crop = {origin:[0,0,0], pan:[1,-1], span:10, zoom:2}
  const bounds = {origin:[.675,0,.76], span:[2.682,1.332,2.852]}
  const view = frame(bounds, camera, crop, 800, 400)
  const viewport = viewportForFrame(view, crop)
  assert.deepEqual(viewport, {origin:[0,0,0], pan:[1,-1], width:10, height:5})
  assert.ok(viewportMatches(viewport, viewportForFrame(frame(bounds, camera, crop, 1600, 800), crop)))
  assert.ok(!viewportMatches(viewport, {...viewport, pan:[0,0]}))
  assert.equal(viewportForFrame(view, {span:null, zoom:1, pan:[0,0]}), null)
  const pts = projectAtoms(scene, view, 800, 400)
  assert.equal(pts[0].x, 480)
  assert.equal(pts[0].y, 280)
  assert.equal(pickAtom(pts, 480, 280).atomIndex, 6)
  assert.equal(pickAtom(pts, 510, 280).atomIndex, 2)
  assert.equal(pickAtom(pts, 0, 0), null)
})

test("triangle normals are shared, with no extra faces across missing data", () => {
  const mesh = surfaceBuffers({
    vertices:[[0,0,1],[1,0,1],[1,1,1],[0,1,1]], faces:[[0,1,2],[0,2,3]],
  })
  assert.deepEqual([...mesh.indices], [0,1,2,0,2,3])
  for (let i=3; i<mesh.points.length; i+=6) {
    assert.deepEqual([...mesh.points.slice(i,i+3)], [0,0,1])
  }
})

test("the triad and five entries share one row and wrap only on narrow screens", () => {
  assert.equal(annotationLayout(720,true,5).rows, 1)
  assert.ok(annotationLayout(320,true,5).rows > 1)
  assert.equal(annotationLayout(720,false,0).height, 0)
})

test("excluding one endpoint after clearing a selection protects only its half-bond", () => {
  const model = {...scene, protected:[true,false,false], strengths:[1,1,1]}
  const {balls, rods} = instanceBuffers(model, new Set())
  assert.equal(balls[15], 1)
  assert.equal(rods[15], 1)
  assert.equal(rods[38], -1)
  model.strengths[0] = .45
  assert.equal(materialStrength(model, 0, new Set()), .45)
})

test("the canvas draws axis labels and element symbols in upright Arial Bold", () => {
  const labels = []
  const ctx = {
    save() {}, restore() {}, translate() {}, beginPath() {}, closePath() {}, rect() {}, clip() {},
    lineTo() {}, moveTo() {}, fill() {}, stroke() {}, arc() {},
    createRadialGradient() { return {addColorStop() {}} },
    fillText(text) { labels.push([text, this.font]) },
  }
  const camera = {eye:{x:0,y:0,z:-1}, center:{x:0,y:0,z:0}, up:{x:0,y:1,z:0}}
  const legend = [{symbol:"Si", radius:1, color:"#5386C6"}]
  drawAnnotations(ctx, 640, 430, camera, [[1,0,0],[0,1,0],[0,0,1]],
                  {legend, marks:[], brightness:1}, [], new Set())
  assert.deepEqual(labels.map(([label]) => label), ["a","b","c","Si"])
  for (const [, font] of labels) assert.match(font, /^700 14px Arial,/)
})
