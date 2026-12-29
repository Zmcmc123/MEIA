import assert from "node:assert/strict"
import test from "node:test"
import {angleArc, instanceKey, measure, measurementSpecs, minimumImage, resolveHistory,
        rowsFromNumbers, sameInstances, sameMeasurementSpecs} from "./measurement.mjs"
import {measurementMarks} from "./measurement-marks.mjs"
import {measurementSvg} from "./svg-export.mjs"

const cell = {basis:[[10,0,0]], dual:[[.1,0,0]]}
const origin = [0,0,0]
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-9, a + " != " + b)

test("mixed records keep image identities, visibility and separate SVG groups", () => {
  const scene = {source:[0,1,2,0],points:[origin,[1,0,0],[1,1,0],[10,0,0]],
    imageShifts:[origin,origin,origin,[1,0,0]],measurementCell:cell}
  const specs = [[0,3],[0,1,2],[1,2]].map((rows,i) =>
    ({id:i+1,keys:rows.map(row=>instanceKey(scene,row)),mic:i!==0,shown:i!==2}))
  const result = resolveHistory(specs,scene)
  assert.deepEqual(measurementSpecs(result).map(m=>m.id),[1,2])
  const view = {width:16,origin:[5,0,0],right:[1,0,0],up:[0,1,0],eye:[0,0,1],pan:[0,0]}
  const projected = scene.points.map(([x,y])=>({x:150+x*50,y:200-y*50,radius:10}))
  const marks = measurementMarks(result.slice(0,2),view,projected,800,400)
  const svg = measurementSvg(marks)
  assert.match(svg,/>10.000 Å</)
  assert.doesNotMatch(svg,/1 · 10.000 Å/)
  assert.match(svg,/>90.00°</)
  assert.doesNotMatch(svg,/2 · 90.00°/)
  assert.equal((svg.match(/id="meia-measurement-/g)??[]).length,2)
  assert.equal(measurementSvg([]),"")
  const hidden = resolveHistory(specs,{...scene,source:[0,0],points:[origin,[10,0,0]],
                                        imageShifts:[origin,[1,0,0]]})
  assert.deepEqual(hidden[0].rows,[0,1])
  assert.equal(hidden[1].current,null)
  assert.equal(measurementSpecs(hidden).length,1)
})

test("leaders point to segment and arc midpoints, atom labels are shared across modes", () => {
  const scene = {source:[0,3,7],symbols:["O","H","H"],points:[origin,[2,0,0],[0,2,0]]}
  const records = [[0,1],[2,0],[1,0,2]].map((rows,i) =>
    ({id:i+1, keys:rows.map(row=>instanceKey(scene,row)),mic:false,shown:true}))
  const view = {width:10,origin,pan:[0,0],right:[1,0,0],up:[0,1,0],eye:[0,0,1]}
  const projected = scene.points.map(([x,y],i) =>
    ({x:300+60*x,y:200-60*y,radius:10,atomIndex:scene.source[i]}))
  const draw = (distanceNumbers,angleNumbers,subset=records) => {
    const specs = measurementSpecs(resolveHistory(subset,scene),distanceNumbers,angleNumbers)
    return measurementMarks(resolveHistory(specs,scene),view,projected,600,400,scene.symbols)
  }
  const marks = draw(true,true)
  assert.deepEqual(marks[0].leader[0],{x:360,y:200})
  assert.deepEqual(marks[1].leader[0],{x:300,y:140})
  assert.deepEqual(marks[2].leader[0],marks[2].arc[12])
  const svg = measurementSvg(marks)
  assert.equal((svg.match(/stroke-dasharray="4 3"/g)??[]).length,3)
  assert.deepEqual(svg.match(/>[OH] \d+</g),[">O 1<",">H 4<",">H 8<"])
  assert.equal((svg.match(/id="meia-atom-number-4"/g)??[]).length,1)
  const mixed = [records[0],records[2]]
  assert.deepEqual(measurementSvg(draw(true,false,mixed)).match(/>[OH] \d+</g),[">O 1<",">H 4<"])
  assert.deepEqual(measurementSvg(draw(false,true,mixed)).match(/>[OH] \d+</g),[">H 4<",">O 1<",">H 8<"])
  assert.doesNotMatch(measurementSvg(draw(false,false)),/meia-atom-number-/)
})

test("sync uses the visible source images, MIC mode and number flags", () => {
  const mark = {id:3, mic:false, keys:[[0,0,0,0],[1,0,0,0]]}
  assert.ok(sameMeasurementSpecs([],undefined))
  assert.ok(sameMeasurementSpecs([mark],[{...mark,atomNumbers:false}]))
  for (const changes of [{id:4},{mic:true},{atomNumbers:true},{keys:[[0,0,0,0],[1,1,0,0]]}]) {
    assert.ok(!sameMeasurementSpecs([mark],[{...mark,...changes}]))
  }
  assert.ok(!sameMeasurementSpecs([],[mark]))
})

test("measure the 3D length or the nearest image only along periodic axes", () => {
  const points = [[.5,0,0], [39.5,0,12]]
  close(measure(points,"distance").length, Math.hypot(39,12))
  const m = measure(points,"distance",cell)
  close(m.length, Math.hypot(1,12))
  assert.deepEqual(m.shifted, [false,true])
  assert.deepEqual(points[1], [39.5,0,12])
  assert.deepEqual(minimumImage([5,0,0],cell), [5,0,0])
  assert.equal(measure([origin,[10,0,0]],"distance",cell).length, 0)
})

test("an oblique cell needs a neighbour beyond simple fractional wrapping", () => {
  const oblique = {basis:[[4,0,0],[2,4,0]],dual:[[.25,-.125,0],[0,.25,0]]}
  const delta = [2.94,1.96,2]
  close(Math.hypot(...minimumImage(delta,oblique)),Math.hypot(-1.06,1.96,2))
})

test("B is the vertex, each arm uses its own nearest image and arc lies in 3D", () => {
  const picks = [[9.5,0,0],[.5,0,0],[11.5,0,1]]
  const m = measure(picks,"angle",cell)
  close(m.angle,135)
  close(m.length,1)
  close(m.second,Math.SQRT2)
  assert.deepEqual(m.shifted,[true,false,true])
  close(measure(picks,"angle").angle,Math.atan(1/11)*180/Math.PI)
  const arc = angleArc(m,.1)
  for (const [x,y,z] of arc) {
    close(y,0)
    close(Math.hypot(x-.5,z),.38)
  }
  assert.ok(arc.at(-1)[2]>0 && arc.at(0)[0]<.5)
})

test("linear and zero-length angle arms stay well defined or report degeneracy", () => {
  const a = [1,0,0]
  assert.equal(measure([a,origin,[-1,0,0]],"angle").angle,180)
  assert.equal(measure([a,origin,[2,0,0]],"angle").angle,0)
  const bad = measure([a,origin,[10,0,0]],"angle",cell)
  assert.equal(bad.degenerate,true)
  assert.equal(bad.angle,undefined)
  assert.deepEqual(angleArc(bad, .1),[])
})

test("one-based input preserves order, rejects hidden or duplicate indices and clears stale rows", () => {
  const sources = [0,3,7,0,3,7]
  assert.deepEqual(rowsFromNumbers("8， 1 4",sources,3),[2,0,1])
  for (const input of ["2 4","0 1","1 1","4","8x 1","1 4 8"]) {
    assert.equal(rowsFromNumbers(input,sources,2),null)
  }
  const scene = {source:[0,0],points:[origin,[10,0,0]]}
  assert.ok(sameInstances(scene,scene,[1]))
  assert.ok(!sameInstances(scene,{source:[0],points:[origin]},[1]))
  assert.ok(!sameInstances(scene,{...scene,points:[origin,[20,0,0]]},[1]))
})
