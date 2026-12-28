import test from "node:test"
import assert from "node:assert/strict"
import { unzipSync } from "fflate"
import { DEFAULT_CAMERA } from "./camera-state.mjs"
import { projectAtoms } from "./scene.mjs"
import { imageSize, packImages, setPngDpi, tileCamera } from "./image-export.mjs"
import { svgImage } from "./svg-export.mjs"
import { splitAtomTile, splitLight, visibleRect } from "./svg-lighting.mjs"

const view = {width:10,height:5,right:[1,0,0],up:[0,1,0],eye:[0,0,1],
              origin:[0,0,0],pan:[0,0],depthRange:10,fade:.7}

test("each image downloads directly or together under different ZIP entries", () => {
  const a = Uint8Array.of(33,44), b = Uint8Array.of(78)
  for (const [format,mime] of [["svg","image/svg+xml"],["pdf","application/pdf"],["png","image/png"]]) {
    const three = packImages("film",format,a,null)
    assert.deepEqual(three,{name:"film_3d."+format,mime,bytes:a})
    assert.equal(packImages("film",format,null,b).name,"film_2d."+format)
    const zip = packImages("a/b",format,a,b)
    assert.equal(zip.name,"a_b.zip")
    assert.deepEqual({...unzipSync(zip.bytes)},{["a_b_3d."+format]:a,["a_b_2d."+format]:b})
  }
  assert.throws(()=>packImages("film","svg",null,null))
})

test("applied DPI and tiled projection preserve the full viewport", () => {
  assert.deepEqual(imageSize(1200,600,600),{width:4800,height:2400,scale:4})
  assert.deepEqual(imageSize(600,1200,300),{width:1200,height:2400,scale:2})
  const camera = {...view,pan:[1.25,-.5]}
  const tile = tileCamera(camera,2048,2048,2048,352,4800,2400)
  const scene = {points:[[.45,-1.8,1]],radii:[.3],source:[42]}
  const [full] = projectAtoms(scene,camera,4800,2400)
  const [part] = projectAtoms(scene,tile,2048,352)
  for (const k of ["x","y"]) assert.ok(Math.abs(full[k]-part[k]-2048)<1e-8)
  assert.equal(full.radius,part.radius)
  assert.equal(tile.fullHeight,camera.height)
})

test("PNG physical density is inserted once and replaced on subsequent export", () => {
  const bytes = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=","base64")
  const out = Buffer.from(setPngDpi(setPngDpi(bytes,150),600))
  assert.equal(out.length,bytes.length+21)
  const i = out.indexOf("pHYs")
  assert.ok(i>0 && i<out.indexOf("IDAT"))
  for (const offset of [4,8]) assert.equal(out.readUInt32BE(i+offset),Math.round(600/.0254))
  assert.equal(out[i+12],1)
})

test("shadow and highlight textures reconstruct saturated, white and faded colors", () => {
  for (const base of [[255,0,0],[255,255,255],[0,0,0],[229,180,184]]) {
    for (const rgb of [[255,89,103],[12,13,32],[221,168,183],base]) {
      const dark = new Uint8ClampedArray(4), light = new Uint8ClampedArray(4)
      splitLight(rgb,0,base,dark,light,0)
      assert.ok(!dark[3] || !light[3])
      const layer = dark[3] ? dark : light
      for (let c=0; c<3; c++) {
        const blended = base[c]+(layer[c]-base[c])*layer[3]/255
        assert.ok(Math.abs(rgb[c]-blended)<=1)
      }
    }
  }
})

test("overlapping spheres assign pixels once, retaining partial alpha across tiles", () => {
  const pixels = new Uint8ClampedArray([12,23,34,80, 24,34,50,255, 0,0,0,0])
  const front = {x:11,y:5,outer:4,r:2,base:[60,70,80]}
  const ids = []
  splitAtomTile(pixels,{x:8,y:5,width:3,height:1},[front,{...front}],(a,tile,layers)=>{
    ids.push(a)
    assert.equal(tile.x,8)
    assert.equal(layers.outline[3],80)
    assert.deepEqual(visibleRect(layers.outline,3,1),{x:0,y:0,width:2,height:1})
    assert.equal(visibleRect(layers.highlights,3,1),null)
  })
  assert.deepEqual(ids,[front])
})

test("hybrid export crops the base and every texture and leaves the legend editable", t => {
  const points = [[-8,0,0],[8,0,0],[5.1,1,0],[0,0,0],[-8,1,0]]
  const scene = {points,source:[0,1,2,3,4],radii:points.map(()=>.5),colors:points.map(()=>"#fab432"),
    protected:[],strengths:points.map(()=>1),marks:[0,2],brightness:.97,atomRange:[-.3,.6],
    legend:[{symbol:"Si",radius:.5,color:"#2062af"}],transparent:true}
  // Emulate the WebGL layer readback only. The production crop, lighting,
  // annotation and SVG serialization code runs unchanged.
  let data
  const ctx = {drawImage(){},putImageData(){},getImageData(){return {data}}}
  globalThis.document = {createElement:()=>({getContext:()=>ctx,toDataURL:()=>"data:image/png;base64,AA=="})}
  globalThis.ImageData = class {}
  t.after(()=>{delete globalThis.document;delete globalThis.ImageData})
  const graph = {}
  const renderer = {draw(cam,s,css,transparent,moving,capture) {
    assert.ok(transparent)
    assert.equal(graph.width,400)
    assert.equal(graph.height,200)
    for (const layer of ["atoms","bonds","surface"]) {
      data = new Uint8ClampedArray(400*200*4)
      const set = (x,y,v)=>data.set([v,v,v,255],(y*400+x)*4)
      set(200,100,255)
      set(201,100,35)
      set(399,60,47)
      capture(layer)
    }
  }}
  const svg = svgImage({scene,view,selection:new Set(),projected:projectAtoms(scene,view,400,200),
    graph,renderer,dpi:50,camera:DEFAULT_CAMERA,width:400,height:200,total:246,axes:null})
  assert.doesNotMatch(svg,/NaN|undefined|id="atom-[014]"|<rect width="100%"/)
  assert.match(svg,/id="atom-2-base"><polygon/)
  assert.match(svg,/id="atom-3-base"><circle[^>]*fill="#[a-f0-9]{6}"/)
  assert.match(svg,/id="atom-3-highlights"/)
  assert.match(svg,/id="atom-3-shadows"/)
  assert.match(svg,/id="meia-bonds"/)
  assert.match(svg,/id="meia-surface"/)
  assert.match(svg,/meia-element-legend[^]*>Si<\/text>/)
  assert.match(svg,/xlink:href="data:image\/png;base64,/)
  const body = svg.split('id="meia-3d"')[1].split('<g font-family')[0]
  for (const [,x,y] of body.matchAll(/(-?[\d.]+),(-?[\d.]+)/g)) {
    assert.ok(Number(x)>=0 && Number(x)<=400 && Number(y)>=0 && Number(y)<=200)
  }
  for (const [,x,y,w,h] of body.matchAll(/<image [^>]*x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/g)) {
    assert.ok(Number(x)+Number(w)<=400 && Number(y)+Number(h)<=200)
  }
})
