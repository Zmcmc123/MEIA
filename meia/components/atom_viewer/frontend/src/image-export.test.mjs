import test from "node:test"
import assert from "node:assert/strict"
import { unzipSync } from "fflate"
import { DEFAULT_CAMERA } from "./camera-state.mjs"
import { projectAtoms } from "./scene.mjs"
import { imageSize, packImages, setPngDpi, tileCamera } from "./image-export.mjs"
import { svgImage } from "./svg-export.mjs"
import { clipSegment, clipPolygon } from "./svg-clip.mjs"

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
    assert.deepEqual(unzipSync(zip.bytes),{["a_b_3d."+format]:a,["a_b_2d."+format]:b})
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

test("crop removes offscreen objects and trims crossing atoms, bonds, mesh and cell", () => {
  const points = [[-8,0,0],[8,0,0],[5.1,1,0],[0,0,0],[-8,1,0]]
  const scene = {points,source:[0,1,2,3,4],radii:points.map(()=>.5),colors:points.map(()=>"#fab432"),
    protected:[],strengths:points.map(()=>1),marks:[0,2],brightness:.97,bondRadius:.08,
    surfaceRange:[-.4,.4],atomRange:[-.3,.6],legend:[{symbol:"Si",radius:.5,color:"#2062af"}],
    bonds:[[0,1,[0,0,0]],[0,4,[-8,.5,0]]],lines:[[[1,-25,0],[1,25,0],"#999999",null]],
    surface:{vertices:[[-8,0,0],[0,5,0],[4,0,0],[-9,1,0],[-9,-1,0]],faces:[[0,1,2],[0,3,4]],opacity:.6}}
  const svg = svgImage({scene,view,selection:new Set(),projected:projectAtoms(scene,view,400,200),
    camera:DEFAULT_CAMERA,width:400,height:200,total:246,axes:null})
  assert.doesNotMatch(svg, /<image|NaN|undefined|id="atom-[014]"|id="bond-1"/)
  assert.match(svg,/id="atom-2"/)
  assert.match(svg,/id="atom-3"/)
  assert.match(svg,/id="bond-0"/)
  assert.match(svg,/meia-element-legend/)
  assert.match(svg,/meia-surface-/)
  assert.match(svg,/stroke-dashoffset=/)
  const body = svg.split('id="meia-3d"')[1].split('<g font-family')[0]
  for (const [,x,y] of body.matchAll(/(-?[\d.]+),(-?[\d.]+)/g)) {
    assert.ok(Number(x)>=0 && Number(x)<=400 && Number(y)>=0 && Number(y)<=200)
  }
  assert.equal(clipPolygon([{x:-1,y:0},{x:0,y:-1},{x:-2,y:-2}],100,100).length,0)
  assert.deepEqual(clipSegment({x:20,y:-10},{x:20,y:120},100,100),
    {a:{x:20,y:0},b:{x:20,y:100},offset:10})
})
