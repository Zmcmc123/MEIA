import test from "node:test"
import assert from "node:assert/strict"
import {movieIndices} from "./movie.mjs"
import {TrackingHistory} from "./tracking.mjs"

test("animation uses one pass of the playback range or explicit ordered keyframes", () => {
  const range = {start:1,end:8,stride:3,reverse:true,loop:true}
  assert.deepEqual(movieIndices("",range,10),[8,5,2])
  assert.deepEqual(movieIndices("4,1-2，10",range,10),[3,0,1,9])
  for (const text of ["-1", "1-0", "0", "11", "1-5,", "NaN"]) {
    assert.throws(() => movieIndices(text,range,10),RangeError)
  }
  assert.throws(() => movieIndices("1-20001",range,30000),RangeError)
})

test("follow the home image and keep a bounded trail across pause, PBC jump and scrub", () => {
  const h = new TrackingHistory()
  const md = {token:"A",tracking:{follow:3,trails:[3],length:2}}
  const add = (index,x,stepBy=1) => h.record({
    points:[[x+10,0,0],[x,0,0]], source:[3,3], replicas:[[1,0,0],[0,0,0]],
    measurementCell:{basis:[[10,0,0]], dual:[[.1,0,0]]}
  },md,{index,stepBy})
  add(0,9)
  add(1,9.9)
  add(2,.1)
  assert.deepEqual(h.origin,[.1,0,0])
  assert.equal(h.paths.get(3).length,2)
  assert.equal(h.paths.get(3)[1].jump,true)
  add(2,.1)
  assert.equal(h.paths.get(3).length,2)
  add(9,.5)
  assert.equal(h.paths.get(3).length,1)
  h.record({},null,null)
  assert.equal(h.paths.size,0)
  assert.equal(h.origin,null)
})
