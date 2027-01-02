import test from "node:test"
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
      setAttribute(){}, addEventListener(type,cb){this[type]=cb}, querySelectorAll(){return []}, parentElement:{},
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
  return {field, tick:now => draw?.(now)}
}

test("local playback and scrub draw before committing exactly one frame per pause or release", t => {
  const {field, tick:draw} = playerHarness(t)
  const sent = [], drawn = []
  const player = trajectoryPlayer(msg => sent.push(msg), item => drawn.push(item.index), () => {})
  const md = {token:"A", index:0, total:4, ids:[1], replicas:[[0,0,0]], messages:{}, windowSize:4}
  const window = {records:[0,1,2,3].map(index=>({index,cell:0})), cells:[{axes:null,lines:[]}]}
  player.mount("id",{...md,window},[0],new Float32Array(12).buffer)
  // Inline status/preview height changes can repeat the same component render.
  player.exporting = true
  assert.ok(player.obsolete(md))
  assert.ok(!player.obsolete({...md, token:"new"}))
  player.exporting = false
  field("md-fast").checked = true
  field("md-play").onclick()
  assert.ok(player.obsolete(md))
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

test("large systems start lit at 30 FPS and smooth mode reuses the ordinary bonds", t => {
  const {field, tick} = playerHarness(t)
  const sent = [], drawn = []
  const player = trajectoryPlayer(msg => sent.push(msg), item => drawn.push(item), () => {})
  const ids = Array.from({length:558}, (_,i) => i)
  const md = {token:"A", index:0, total:2, ids, replicas:ids.map(() => [0,0,0]), messages:{}, windowSize:2}
  const window = {records:[0,1].map(index => ({index,cell:0,pairs:1})), cells:[{axes:null,lines:[]}]}
  const data = new Float32Array(6*ids.length+4)
  data[3] = data[3*ids.length+3] = 1
  new Int32Array(data.buffer).set([0,1,0,1],6*ids.length)
  const radii = ids.map(() => .2)
  player.mount("id",{...md,window},ids,data.buffer,radii)
  assert.equal(field("md-fast").checked,false)
  assert.equal(field("md-fps").value,"30")
  field("md-play").onclick()
  tick(500)
  assert.deepEqual(sent,[])
  assert.equal(drawn[0].smoothPlayback,false)
  assert.equal(drawn[0].scene.bonds.length,1)
  field("md-play").onclick()
  assert.deepEqual(sent.map(msg => [msg.event_type,msg.index]),[["md_seek",1]])
  player.mount("id",{...md,index:1,ack:sent[0].event_id},ids,null,radii)
  field("md-fast").checked = true
  field("md-play").onclick()
  tick(600)
  assert.equal(drawn[1].smoothPlayback,true)
  assert.deepEqual(drawn[1].scene.bonds,drawn[0].scene.bonds)
  assert.equal(sent.length,1)
})

test("lit playback fetches only coordinate windows and commits on reaching the end", t => {
  const {field, tick} = playerHarness(t)
  const sent = [], drawn = []
  const player = trajectoryPlayer(msg => sent.push(msg), item => drawn.push(item), () => {})
  player.mount("id",{index:0,token:"A",total:2,ids:[1],replicas:[[0,0,0]],messages:{},windowSize:2},[0])
  field("md-loop").checked = false
  field("md-play").onclick()
  tick(500)
  assert.equal(sent[0].event_type,"md_window")
  assert.deepEqual(sent[0].indices,[1])
  const window = {records:[{index:1,cell:0}],cells:[{axes:null,lines:[]}]}
  player.receive({md_chunk:{token:"A",request:sent[0].event_id,window},frames:new Float32Array(3).buffer})
  tick(600)
  assert.equal(drawn[0].smoothPlayback,false)
  assert.deepEqual(drawn[0].scene.lines,[])
  tick(700)
  assert.equal(sent[1].event_type,"md_seek")
  assert.equal(sent[1].index,1)
})

test("restored trajectory controls round-trip on pause and when edited while idle", t => {
  const {field} = playerHarness(t)
  const sent = []
  const player = trajectoryPlayer(msg => sent.push(msg), () => {}, () => {})
  const playback = {start:2,end:9,stride:3,reverse:true,loop:false,fps:15,unit:"ps",smooth:true}
  const md = {token:"key", index:6, total:12, ids:[1], replicas:[[0,0,0]], messages:{}, windowSize:12, playback}
  player.mount("restored",md,[0])
  assert.equal(field("md-start").value,3)
  assert.equal(field("md-end").value,10)
  assert.equal(field("md-fast").checked,true)
  field("md-fps").value="24"
  field("md").change({target:field("md-fps")})
  assert.deepEqual(sent[0].playback,{...playback,fps:24})
  assert.equal(sent[0].index,6)
  player.mount("restored",{...md,ack:sent[0].event_id},[0])
  field("md-play").onclick()
  field("md-loop").checked=true
  field("md").change({target:field("md-loop")})
  assert.equal(sent.length,1)
  field("md-play").onclick()
  assert.deepEqual(sent[1].playback,{...playback,fps:24,loop:true})
})

test("smooth playback and scrub hide surfaces, switching back fetches fresh meshes", t => {
  const {field, tick} = playerHarness(t)
  const sent = [], drawn = [], hidden = []
  const player = trajectoryPlayer(msg => sent.push(msg), item => drawn.push(item.scene.surface),
    (busy, hide) => { if (hide) hidden.push(busy) })
  const md = {token:"A", index:0, total:2, ids:[1], replicas:[[0,0,0]], messages:{}, windowSize:2}
  const cells = [{axes:null,lines:[]}]
  const window = {records:[0,1].map(index => ({index,cell:0})), cells}
  player.mount("id",{...md, window, animatedSurface:false},[0],new Float32Array(6).buffer)
  const fast = field("md-fast")
  fast.checked = true
  field("md-play").onclick()
  tick(500)
  field("md-play").onclick()
  player.mount("id",{...md, index:1, animatedSurface:false, ack:sent.at(-1).event_id},[0])
  const track = field("md-track")
  track.value = "1"
  track.oninput()
  tick(600)
  track.onchange()
  assert.deepEqual(hidden,[true,true])
  assert.deepEqual(drawn,[null,null])
  assert.ok(sent.every(msg => msg.playback.smooth))
  player.mount("id",{...md, animatedSurface:false, ack:sent.at(-1).event_id},[0])
  fast.checked = false
  field("md").change({target:fast})
  player.mount("id",{...md, animatedSurface:true, ack:sent.at(-1).event_id},[0])
  field("md-play").onclick()
  tick(700)
  assert.equal(sent.at(-1).event_type,"md_window")
  const meshWindow = {cells, records:[{index:1, cell:0, mesh:[3,1]}], opacity:.5}
  const frames = new Float32Array([0,0,0, 0,0,2, 1,0,2, 0,1,2, 0,0,0])
  new Int32Array(frames.buffer).set([0,1,2],12)
  player.receive({md_chunk:{token:"A", request:sent.at(-1).event_id, window:meshWindow}, frames:frames.buffer})
  tick(800)
  assert.equal(drawn.at(-1).faces.length,1)
})

test("surface vertices and faces stay with their own frame, even across gaps", () => {
  const records=[{index:0,cell:0,pairs:1,mesh:[3,1]},{index:1,cell:0,pairs:0,mesh:[0,0]},
    {index:2,cell:0,pairs:1,mesh:[3,1]}]
  const data=new Float32Array(18+2*14), ints=new Int32Array(data.buffer)
  for (const i of [0,1,2]) data.set([0,0,0,1,0,0],i*6)
  for (const [offset,z] of [[18,2],[32,4]]) {
    ints.set([0,1],offset)
    data.set([0,0,z, 1,0,z, 0,1,z],offset+2)
    ints.set([0,1,2],offset+11)
  }
  const cache=new Map(), meta={records,cells:[{axes:null,lines:[]}],opacity:.46}
  storeCoordinates(cache,meta,data.buffer,2,3)
  const show=i=>previewFrame(cache.get(i),[0,1],[[0,0,0],[0,0,0]],2,[.2,.2]).scene
  assert.deepEqual(show(2).surface,{vertices:[[0,0,4],[1,0,4],[0,1,4]],faces:[[0,1,2]],opacity:.46})
  assert.equal(show(1).surface,null)
  assert.equal(show(0).surface.vertices[0][2],2)
  assert.equal(show(2).bonds.length,1)
  assert.throws(()=>storeCoordinates(cache,meta,data.slice(0,-1).buffer,2,3),/Invalid coordinate/)
})

test("cold playback requests a small batch and adapts to delivery time", t => {
  const {field, tick} = playerHarness(t)
  let now = 0
  const sent = [], drawn = []
  const player = trajectoryPlayer(msg => sent.push(msg), item => drawn.push(item.index), () => {}, () => now)
  const md = {index:0, token:"A", total:179, ids:[1], replicas:[[0,0,0]], messages:{}, windowSize:327}
  player.mount("id", md, [0])
  assert.equal(sent.length,0)
  field("md-play").onclick()
  tick(0)
  assert.deepEqual(sent[0].indices,[1,2,3,4])
  now = 400
  const window = {records:sent[0].indices.map(index => ({index,cell:0})), cells:[{axes:null,lines:[]}]}
  player.receive({md_chunk:{token:"A",request:sent[0].event_id,window},frames:new Float32Array(12).buffer})
  tick(now)
  assert.deepEqual(drawn,[1])
  assert.deepEqual(sent[1].indices,[5,6,7])
  // A pause with only a few cached frames must not trigger a full batch on resume.
  field("md-play").onclick()
  player.mount("id", {...md, index:1, ack:sent.at(-1).event_id}, [0])
  field("md-play").onclick()
  tick(now)
  assert.deepEqual(sent.at(-1).indices,[5,6,7,8])
})

test("slow windows pace consecutive frames instead of stalling at every batch", t => {
  const {field, tick} = playerHarness(t)
  let now=0, pending, delay
  const indices=[], times=[]
  const player = trajectoryPlayer(msg => {
    assert.equal(msg.event_type,"md_window")
    assert.ok(!pending && msg.indices.length<=8)
    pending=msg
    delay=now+300
  }, item => { indices.push(item.index); times.push(now) }, () => {}, () => now)
  const window=rows => ({records:rows.map(index=>({index,cell:0})),cells:[{axes:null,lines:[]}]})
  const bytes=n=>new Float32Array(3*n).buffer
  const md={index:0,token:"A",total:1000,ids:[1],replicas:[[0,0,0]],messages:{},windowSize:8}
  player.mount("id",{...md, window:window([0,1,2,3,4,5,6,7])},[0],bytes(8))
  field("md-play").onclick()
  for (now=0;now<6000 && times.length<100;now+=10) {
    if (pending && now>=delay) {
      const {indices:rows,event_id:request}=pending
      pending=null
      player.receive({md_chunk:{token:"A",request,window:window(rows)},frames:bytes(rows.length)})
    }
    tick(now)
  }
  assert.deepEqual(indices,Array.from({length:100},(_,i)=>i+1))
  assert.ok(times.every((time,i)=>i===0 || time-times[i-1]<=60))
})

test("local prefetch bypasses page events, then falls back on a disconnected channel", async t => {
  const {field,tick} = playerHarness(t)
  const sent=[], drawn=[]
  const player=trajectoryPlayer(msg=>sent.push(msg), item=>drawn.push(item), ()=>{})
  const md={token:"A",index:0,total:3,ids:[1],replicas:[[0,0,0]],messages:{},windowSize:1,
    channel:{url:"/_meia/frames",key:"example"}}
  const calls=[]
  t.mock.method(globalThis,"fetch",async (url, options)=>{
    calls.push([url,options.headers])
    if(calls.length>1) return {ok:false}
    const header=Buffer.from(JSON.stringify({records:[{index:1,cell:0}],cells:[{axes:null,lines:[]}]}))
    const payload=Buffer.alloc(4+header.length+12)
    payload.writeUInt32LE(header.length)
    header.copy(payload,4)
    payload.writeFloatLE(3.25,4+header.length)
    return {ok:true,arrayBuffer:async()=>Uint8Array.from(payload).buffer}
  })
  player.mount("id",md,[0])
  field("md-play").onclick()
  tick(500)
  await new Promise(resolve=>setImmediate(resolve))
  assert.deepEqual(sent,[])
  assert.equal(calls[0][1]["X-Meia-Indices"],"[1]")
  tick(550)
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(drawn[0].scene.points[0][0],3.25)
  assert.equal(sent[0].event_type,"md_window")
  assert.deepEqual(sent[0].indices,[2])
})
