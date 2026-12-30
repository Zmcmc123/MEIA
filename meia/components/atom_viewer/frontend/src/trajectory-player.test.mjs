import test from "node:test"
import assert from "node:assert/strict"
import {advance, upcoming} from "./trajectory-player.mjs"
import {followReplicas, resolveHistory} from "./measurement.mjs"

const range = {start:3,end:9,stride:2,reverse:false,loop:false}

test("inclusive playback bounds, stride and reverse seek into range", () => {
  assert.deepEqual(upcoming(1,range,20), [3,5,7,9])
  assert.deepEqual(upcoming(11,{...range,reverse:true},20), [9,7,5,3])
  assert.equal(advance(9,range),null)
  assert.equal(advance(3,{...range,reverse:true}),null)
})

test("prefetch stays bounded and never repeats a short loop", () => {
  assert.deepEqual(upcoming(7,{...range,loop:true},20), [9,3,5,7])
  assert.deepEqual(upcoming(3,{...range,loop:true,reverse:true},2), [9,7])
  assert.deepEqual(upcoming(3,{...range,end:3,loop:true},20),[3])
})

test("distance follows the same replica when a wrapped atom crosses the cell", () => {
  const before = {source:[0,1,0,1], replicas:[[0,0,0],[0,0,0],[1,0,0],[1,0,0]]}
  const after = {...before, imageShifts:[[-1,0,0],[0,0,0],[0,0,0],[1,0,0]],
    points:[[0.1,0,0],[1,0,0],[10.1,0,0],[11,0,0]]}
  const records = [{keys:[[0,0,0,0],[1,0,0,0]],rows:[0,1],mic:false}]
  const [updated] = resolveHistory(followReplicas(records,before,after),after)
  assert.deepEqual(updated.keys,[ [0,-1,0,0],[1,0,0,0] ])
  assert.equal(updated.current.length,.9)
})
