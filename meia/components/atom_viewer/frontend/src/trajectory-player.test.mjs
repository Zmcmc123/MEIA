import test from "node:test"
import {strToU8, zlibSync} from "fflate"
import assert from "node:assert/strict"
import {advance, previewFrame, storeCoordinates, trajectoryPlayer, upcoming} from "./trajectory-player.mjs"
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

test("scrub uses the current cell, visible source order and image shifts only", () => {
  const frames = new Map()
  const cell = {axes:[[10,0,0],[2,11,0],[0,0,9]], lines:[], measurementCell:{basis:[[10,0,0]]}}
  const data = new Float32Array([1,2,3, .25,0,1, 0,0,0, -1,0,0])
  storeCoordinates(frames, {cells:[cell], records:[{index:8,cell:0}], shifts:true}, data.buffer,2,1)
  const {scene} = previewFrame(frames.get(8), [1,1], [[0,0,0],[0,1,0]],2)
  assert.deepEqual(scene.points, [[.25,0,1],[2.25,11,1]])
  assert.deepEqual(scene.imageShifts, [[-1,0,0],[-1,1,0]])
  assert.deepEqual(scene.bonds, [])
  assert.equal(scene.measurementCell,cell.measurementCell)
})

test("coordinate cache stays bounded across windows and rejects incomplete frames", () => {
  const cache = new Map()
  const meta = {cells:[{axes:null,lines:[]}],records:[{index:3,cell:0},{index:5,cell:0}]}
  const bytes = new Uint8Array(new Float32Array([0,1,2, 3,4,5]).buffer)
  storeCoordinates(cache,meta,bytes,1,1)
  assert.deepEqual([...cache.keys()],[5])
  const frame = previewFrame(cache.get(5),[0],[[0,0,0]],1)
  assert.deepEqual(frame.scene.points,[[3,4,5]])
  assert.throws(() => storeCoordinates(cache,meta,bytes.slice(4),1,1), /Invalid coordinate/)
})

function playerHarness(t) {
  const fields = new Map()
  const field = key => {
    if (!fields.has(key)) fields.set(key, {
      setAttribute(){}, addEventListener(){}, querySelectorAll(){return []}, parentElement:{},
    })
    return fields.get(key)
  }
  let draw
  const globals = {
    document:{getElementById:field}, window:{addEventListener(){}},
    requestAnimationFrame(fn) { draw = fn; return 1 },
    cancelAnimationFrame() { draw = null },
  }
  for (const [key,value] of Object.entries(globals)) {
    const previous = globalThis[key]
    globalThis[key] = value
    t.after(() => {
      if (previous === undefined) delete globalThis[key]
      else globalThis[key] = previous
    })
  }
  return {field, tick:now => draw(now)}
}

test("local playback and scrub draw before committing exactly one frame per pause or release", t => {
  const {field, tick:draw} = playerHarness(t)
  const sent = [], drawn = []
  const player = trajectoryPlayer(msg => sent.push(msg), item => drawn.push(item.index), () => {})
  const md = {token:"A", index:0, total:4, ids:[1], replicas:[[0,0,0]], messages:{}, windowSize:4}
  const window = {records:[0,1,2,3].map(index=>({index,cell:0})), cells:[{axes:null,lines:[]}]}
  player.mount("id",{...md,window},[0],new Float32Array(12).buffer)
  field("md-fast").checked = true
  field("md-play").onclick()
  draw(500)
  assert.deepEqual(drawn,[1])
  assert.equal(sent.length,0)
  field("md-play").onclick()
  assert.equal(sent[0].index,1)
  player.mount("id",{...md,index:1,ack:sent[0].event_id},[0])
  const track = field("md-track")
  track.value = "3"
  track.oninput()
  track.value = "4"
  track.oninput()
  draw(600)
  assert.deepEqual(drawn,[1,3])
  assert.equal(sent.length,1)
  track.onchange()
  assert.deepEqual(sent.map(msg=>[msg.event_type,msg.index]),[["md_seek",1],["md_seek",3]])
  assert.ok(player.obsolete({...md,ack:sent[0].event_id}))
  assert.ok(!player.obsolete({...md,ack:sent[1].event_id}))
})

test("playback updates bond endpoints every frame and splits at exposed midpoint", () => {
  const data = new Float32Array([0,0,0, 1.2,0,0, 0,0,0, 2.4,0,0, 0,0])
  new Int32Array(data.buffer).set([0,1],12)
  const meta={cells:[{axes:null,lines:[]}],records:[{index:0,cell:0,pairs:1},{index:1,cell:0,pairs:0}]}
  const cache = new Map()
  storeCoordinates(cache,meta,data.buffer,2,2)
  const show = i => previewFrame(cache.get(i),[0,1],[[0,0,0],[0,0,0]],2,[.4,.2]).scene.bonds
  assert.equal(show(0).length,1)
  assert.ok(Math.abs(show(0)[0][2][0]-.7)<1e-6)
  assert.deepEqual(show(1),[])
})

test("the checkbox selects lighting independently of the frame source", t => {
  const {field, tick} = playerHarness(t)
  const sent = [], modes = []
  const player = trajectoryPlayer(msg => sent.push(msg), item => modes.push(item.smoothPlayback), () => {})
  const data = {records:[0,1].map(index => ({index,cell:0})), cells:[{axes:null,lines:[]}]}
  const md = {index:0, total:2, ids:[1], replicas:[[0,0,0]], messages:{}, windowSize:2, limit:2}
  for (const [smooth, hydrogenBonds] of [[true,true],[false,true],[false,false],[true,false]]) {
    const token = String(modes.length)
    player.mount("id",{...md,token,hydrogenBonds,window:data},[0],new Float32Array(6).buffer)
    field("md-loop").checked = false
    field("md-fast").checked = smooth
    field("md-play").onclick()
    tick(500)
    if (!smooth && hydrogenBonds) {
      const request = sent.shift()
      assert.equal(request.event_type,"md_chunk")
      player.receive({md_chunk:{token,request:request.event_id},
        frames:zlibSync(strToU8(JSON.stringify([{index:1,scene:{}}])))})
      tick(600)
    }
    assert.deepEqual(sent,[])
    assert.equal(modes.at(-1),smooth)
  }
  assert.deepEqual(modes,[true,false,false,true])
})
