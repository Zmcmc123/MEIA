// Serialize the current orthographic WebGL scene as editable vector primitives.
// Gradients and depth-sorted objects approximate shader lighting and occlusion.
import {annotationGeometry, axisColors} from "./annotations.mjs"
import {clipPolygon, clipSegment, clippedDisk, diskLocation} from "./svg-clip.mjs"
import {dot, minus, materialStrength, surfaceBuffers, unit} from "./scene.mjs"

const n = x => Math.round(1000 * x) / 1000
const clamp = x => Math.min(1, Math.max(0, x))
const smooth = (lo, hi, x) => {
  const t = clamp((x-lo)/(hi-lo))
  return t*t*(3-2*t)
}
const rgb = hex => [1,3,5].map(i => parseInt(hex.slice(i, i+2),16))
const color = channels => "#" + channels.map(x => Math.round(clamp(x) * 255).toString(16).padStart(2, "0")).join("")
const mix = (a, b, f) => a.map((v, i) => v + (b[i]-v)*f)
const white = [1,1,1]
const path = points => points.map(p => n(p.x)+","+n(p.y)).join(" ")
const circle = (x, y, r, fill, extra="") => `<circle cx="${n(x)}" cy="${n(y)}" r="${n(r)}" fill="${fill}" ${extra}/>`
const line = (a,b,stroke,w,extra="") => `<path d="M${path([a,b])}" stroke="${stroke}" stroke-width="${n(w)}" ${extra}/>`
const text = (x,y,label,ink) => `<text x="${n(x)}" y="${n(y)}" fill="${ink}">${label.replace(/[^a-zA-Z]/g, "")}</text>`

function footer(geometry, gradient, brightness) {
  const {origin, primitives, items} = geometry
  const paths = primitives.map(p => {
    if (p.part === "origin") return circle(p.cx,p.cy,p.r,
      gradient(["#ffffff","#c1d0e0","#8395ae"]), 'stroke="#344154"')
    const [fill, ink] = axisColors[p.axis ?? p.text]
    if (p.part === "shaft") {
      const a = {x:p.x1,y:p.y1}, b = {x:p.x2,y:p.y2}
      return line(a,b,ink,4) + line(a,b,fill,2.5)
    }
    if (p.type === "polygon") {
      const points = p.points.map(([x,y]) => n(x)+","+n(y)).join(" ")
      return `<polygon points="${points}" fill="${p.part==="head"?fill:ink}" stroke="${p.part==="head"?ink:"none"}"/>`
    }
    if (p.part === "label") return text(p.x,p.y,p.text,ink)
    return circle(p.cx,p.cy,p.r,ink) + (p.part === "ring" ? circle(p.cx,p.cy,p.r*.77,"white") : "")
  })
  const key = items.map(({x,y,r,color:hex,symbol}) => {
    const base = color(rgb(hex).map(v => v/255 * Math.min(1,brightness)))
    return circle(x,y,r,gradient(["#ffffff",base,base]),'stroke="#535965" stroke-width=".85"')
      + text(x+18,y,symbol,"#283449")
  })
  return `<g font-family="Arial, Liberation Sans, DejaVu Sans, sans-serif" font-size="14" font-weight="700" dominant-baseline="central">`
    + (paths.length ? `<g id="meia-lattice-axes" stroke-linejoin="round" text-anchor="middle" transform="translate(${origin.join(" ")})">${paths.join("")}</g>` : "")
    + (key.length ? `<g id="meia-element-legend">${key.join("")}</g>` : "") + "</g>"
}

function addSurface(scene, view, project, fog, add, width, height) {
  if (!scene.surface) return
  const {vertices, faces, opacity} = scene.surface
  const {points} = surfaceBuffers(scene.surface)
  const light = unit([.45,-.71,.57])
  const mesh = vertices.map((p,i) => {
    const normal = points.subarray(i*6+3,i*6+6)
    return {...project(p), light:dot(normal,light), facing:dot(normal,view.eye)}
  })
  for (const [i,j,k] of faces) {
    const triangle = clipPolygon([mesh[i],mesh[j],mesh[k]],width,height)
    if (triangle.length < 3) continue
    const avg = key => (mesh[i][key] + mesh[j][key] + mesh[k][key])/3
    const z = avg("z"), facing = avg("facing"), l = smooth(.3,.84,avg("light"))
    const top = mix([.18,.188,.52],[.611,.615,.899],l)
    const bottom = mix([.18,.18,.30],[.43,.44,.68],l)
    const f = fog(z, scene.surfaceRange)
    const fill = color(mix(mix(bottom,top,smooth(-.035,.035,facing)),white,f*.49))
    const alpha = opacity * (1-.32*f) * (.94+.06*smooth(.01,.26,Math.abs(facing)))
    add(z, "surface", `<polygon points="${path(triangle)}" fill="${fill}" fill-opacity="${n(alpha)}"/>`)
  }
}

export function svgImage({scene, view, projected, selection, width, height, total, camera, axes}) {
  const scale = width/view.width
  const project = p => {
    const rel = minus(p, view.origin)
    return {x:width/2+(dot(rel,view.right)+view.pan[0])*scale,
            y:height/2-(dot(rel,view.up)+view.pan[1])*scale, z:dot(rel,view.eye)}
  }
  const fog = (z,range) => view.fade * (1-smooth(range[0], range[1], z/view.depthRange))
  const defs = [], gradients = new Map(), layers = []
  function gradient(stops, p) {
    // A clipped atom has a smaller bounding box. Keep its original shading.
    const coords = p
      ? `gradientUnits="userSpaceOnUse" cx="${n(p.x)}" cy="${n(p.y)}" r="${n(1.06*p.radius)}" fx="${n(p.x-.38*p.radius)}" fy="${n(p.y-.54*p.radius)}"`
      : 'cx=".5" cy=".5" r=".53" fx=".31" fy=".23"'
    const key = coords+stops.join()
    if (gradients.has(key)) return gradients.get(key)
    const id = "meia-shade-"+defs.length
    const offsets = stops.length === 3 ? [0,.35,1] : [0,.12,.4,.72,.88,1]
    defs.push(`<radialGradient id="${id}" ${coords}>`
      + stops.map((s,i) => `<stop offset="${offsets[i]}" stop-color="${s}"/>`).join("") + "</radialGradient>")
    gradients.set(key,"url(#"+id+")")
    return gradients.get(key)
  }
  const add = (z,type,element) => layers.push({z,type,element})
  const outline = Math.min(1,22/view.height)
  const polygon = (points,fill) => points.length < 3 ? "" : `<polygon points="${path(points)}" fill="${fill}"/>`
  function atomShape(p,ink,border,stops) {
    const r = p.radius
    const location = diskLocation(p,r+border/2,width,height)
    if (location === "outside") return ""
    if (location === "inside") return circle(p.x,p.y,r,gradient(stops),
      `stroke="${ink}" stroke-width="${n(border)}"`)
    // Two clipped fills avoid drawing a new stroke across the cut.
    return polygon(clippedDisk(p,r+border/2,width,height),ink)
         + polygon(clippedDisk(p,Math.max(0,r-border/2),width,height),gradient(stops,p))
  }
  function bondLine(a,b,ink,w) {
    const inside = p => diskLocation(p,w/2,width,height) === "inside"
    if (inside(a) && inside(b)) return line(a,b,ink,w)
    const dx = b.x-a.x, dy = b.y-a.y, d = Math.hypot(dx,dy)
    if (!d) return ""
    const edge = (p,k) => ({x:p.x-k*dy*w/(2*d), y:p.y+k*dx*w/(2*d)})
    return polygon(clipPolygon([edge(a,1),edge(b,1),edge(b,-1),edge(a,-1)],width,height),ink)
  }
  const materials = projected.map((p,i) => {
    const z = p.depth / scale
    const base = rgb(scene.colors[i]).map(v => v/255)
    const strength = materialStrength(scene, i, selection)
    const f = strength < 0 ? fog(z,scene.atomRange) : 1-strength
    const paint = (light,gloss=0) => color(mix(base.map(v => (v*light+.025)*scene.brightness+gloss),white,f))
    const ink = color(mix(mix([.085,.078,.105],base.map(v=>v*.29),.34),white,f))
    const atom = atomShape(p,ink,1.4*outline,[paint(1,.29),paint(1,.13),paint(.98,.04),paint(.87),paint(.6),paint(.38)])
    if (atom) add(z, "atoms", `<g id="atom-${i}" data-meia-source-atom-index="${p.atomIndex}">${atom}</g>`)
    return {ink, fill:paint(.85), z}
  })
  const diameter = 2*scene.bondRadius*scale
  scene.bonds.forEach(([i,j,mid],k) => {
    const a = projected[i], b = projected[j], m = project(mid)
    const left = materials[i], right = materials[j]
    const body = bondLine(a,b,left.ink,diameter+1.2*outline)
      + bondLine(a,m,left.fill,diameter) + bondLine(m,b,right.fill,diameter)
    if (body) add(Math.min(left.z,right.z)-1e-6, "bonds", `<g id="bond-${k}" data-atom-a="${a.atomIndex}" data-atom-b="${b.atomIndex}">${body}</g>`)
  })
  for (const [start,end,hex,strength] of scene.lines) {
    const a = project(start), b = project(end), z = (a.z+b.z)/2
    const part = clipSegment(a,b,width,height)
    if (!part) continue
    const hydrogen = strength !== null
    const f = !hydrogen ? .15 : strength < 1 ? 1-strength : fog(z,scene.atomRange)
    const step = (hydrogen ? .23 : .6)*scale
    const ink = color(mix(rgb(hex).map(v=>v/255),white,f))
    add(z, hydrogen ? "hydrogen-bonds" : "cell", line(part.a,part.b,ink,(hydrogen ? .036 : .028)*scale,
      `stroke-dasharray="${n(step*.53)} ${n(step*.47)}" stroke-dashoffset="${n(part.offset%step)}"`))
  }
  addSurface(scene,view,project,fog,add,width,height)
  layers.sort((a,b) => a.z - b.z)
  const content = []
  let last = "", group = 0
  for (const {type,element} of layers) {
    if (type !== last) {
      if (last) content.push("</g>")
      content.push(`<g id="meia-${type}-${group++}">`)
      last = type
    }
    content.push(element)
  }
  if (last) content.push("</g>")
  for (const row of scene.marks) {
    const p = projected[row]
    if (!p) continue
    const r = Math.max(5,p.radius+2.5)
    const location = diskLocation(p,r+1,width,height)
    if (location === "inside") {
      content.push(circle(p.x,p.y,r,"none",'stroke="#a65e13" stroke-width="2"'))
    } else if (location === "crossing") {
      const outer = clippedDisk(p,r+1,width,height)
      const inner = clippedDisk(p,r-1,width,height)
      if (outer.length) content.push(`<path d="M${path(outer)}Z${inner.length ? "M"+path(inner)+"Z" : ""}" fill="#a65e13" fill-rule="evenodd"/>`)
    }
  }
  const key = footer(annotationGeometry(width,height,camera,axes,scene.legend),gradient,scene.brightness)
  const inches = 8 / Math.max(width,total)
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${n(width*inches)}in" height="${n(total*inches)}in" viewBox="0 0 ${width} ${total}">`
    + `<defs><clipPath id="meia-view"><rect width="${width}" height="${height}"/></clipPath>${defs.join("")}</defs>`
    + (scene.transparent ? "" : '<rect width="100%" height="100%" fill="white"/>')
    + `<g id="meia-3d" clip-path="url(#meia-view)">${content.join("")}</g>${key}</svg>`
}
