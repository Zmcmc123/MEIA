// Hybrid SVG keeps a vector base under each atom's transparent WebGL lighting.
import {annotationGeometry, axisColors} from "./annotations.mjs"
import {drawTiles, printSize} from "./image-export.mjs"
import {clippedDisk, diskLocation} from "./svg-clip.mjs"
import {splitAtomTile, visibleRect} from "./svg-lighting.mjs"
import {materialStrength} from "./scene.mjs"

const n = x => Math.round(1000 * x) / 1000
const clamp = x => Math.min(1, Math.max(0, x))
const smooth = (lo, hi, x) => {
  const t = clamp((x-lo)/(hi-lo))
  return t*t*(3-2*t)
}
const rgb = hex => [1,3,5].map(i => parseInt(hex.slice(i, i+2),16))
const color = channels => "#" + channels.map(x => Math.round(clamp(x) * 255).toString(16).padStart(2, "0")).join("")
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


function gradientFactory(defs) {
  const gradients = new Map()
  return stops => {
    const key = stops.join()
    if (gradients.has(key)) return gradients.get(key)
    const id = "meia-shade-"+defs.length
    defs.push(`<radialGradient id="${id}" cx=".5" cy=".5" r=".53" fx=".31" fy=".23">`
      + stops.map((s,i) => `<stop offset="${[0,.35,1][i]}" stop-color="${s}"/>`).join("") + "</radialGradient>")
    gradients.set(key,"url(#"+id+")")
    return gradients.get(key)
  }
}

function imageWriter(sx, sy) {
  const patch = document.createElement("canvas")
  const ctx = patch.getContext("2d")
  return (pixels, tile, role) => {
    const box = visibleRect(pixels,tile.width,tile.height)
    if (!box) return ""
    patch.width = box.width
    patch.height = box.height
    ctx.putImageData(new ImageData(pixels,tile.width,tile.height),-box.x,-box.y)
    const url = patch.toDataURL("image/png")
    if (!url.startsWith("data:image/png;base64,")) throw new Error("PNG")
    const x = (tile.x+box.x)/sx, y = (tile.y+box.y)/sy
    return `<image data-meia-layer="${role}" x="${n(x)}" y="${n(y)}" width="${n(box.width/sx)}" height="${n(box.height/sy)}" preserveAspectRatio="none" xlink:href="${url}"/>`
  }
}

function visibleAtoms({projected,scene,view,selection,width,height}, sx, sy) {
  const atoms = []
  const contour = .94*Math.min(1,22/view.height)
  for (const p of projected) {
    if (diskLocation(p,p.radius+contour+1/sx,width,height) === "outside") continue
    const strength = materialStrength(scene,p.row,selection)
    const depth = p.depth * view.width / width
    const fade = strength < 0
      ? view.fade*(1-smooth(...scene.atomRange,depth/view.depthRange))
      : 1-strength
    const base = rgb(scene.colors[p.row]).map(v=>Math.round(v+(255-v)*fade))
    const radius = .94*p.radius
    atoms.push({p,base,radius,x:p.x*sx,y:p.y*sy,r:radius*Math.min(sx,sy),
      outer:(p.radius+contour)*Math.max(sx,sy)+1,
      layers:{outline:[],shadows:[],highlights:[]}})
  }
  return atoms.sort((a,b)=>(b.p.depth+b.p.radius)-(a.p.depth+a.p.radius))
}

function atomGroup({p,base,radius,layers}, width, height) {
  const fill = color(base.map(v=>v/255))
  const location = diskLocation(p,radius,width,height)
  let disk = ""
  if (location === "inside") disk = circle(p.x,p.y,radius,fill)
  else if (location === "crossing") {
    const points = clippedDisk(p,radius,width,height)
    if (points.length >= 3) disk = `<polygon points="${path(points)}" fill="${fill}"/>`
  }
  const id = "atom-"+p.row
  const effects = Object.entries(layers).filter(([,images])=>images.length)
    .map(([role,images])=>`<g id="${id}-${role}">${images.join("")}</g>`).join("")
  return `<g id="${id}" data-meia-source-atom-index="${p.atomIndex}">`
    + (disk ? `<g id="${id}-base">${disk}</g>` : "") + effects + "</g>"
}

function hybridBody(options) {
  const {graph,renderer,scene,view,width,height,total,dpi} = options
  const size = printSize(width,height,total,dpi)
  const sx = size.width/width, sy = size.bodyHeight/height
  const atoms = visibleAtoms(options,sx,sy)
  const images = {bonds:[],surface:[]}
  const read = document.createElement("canvas")
  const ctx = read.getContext("2d",{willReadFrequently:true})
  const writeImage = imageWriter(sx,sy)
  drawTiles(graph,view,width,size,(camera,cssWidth,x,y) => {
    const tile = {x,y,width:graph.width,height:graph.height}
    read.width = tile.width
    read.height = tile.height
    ctx.globalCompositeOperation = "copy"
    renderer.draw(camera,scene,cssWidth,true,false,role => {
      ctx.drawImage(graph,0,0)
      const pixels = ctx.getImageData(0,0,tile.width,tile.height).data
      if (role !== "atoms") {
        const image = writeImage(pixels,tile,role)
        if (image) images[role].push(image)
        return
      }
      splitAtomTile(pixels,tile,atoms,(atom,rect,layers)=>{
        atom.visible = true
        for (const [key,patch] of Object.entries(layers)) {
          const image = writeImage(patch,rect,key)
          if (image) atom.layers[key].push(image)
        }
      })
    })
  })
  const body = atoms.reverse().filter(a=>a.visible).map(a=>atomGroup(a,width,height))
  const content = [`<g id="meia-atoms">${body.join("")}</g>`]
  for (const [role,tiles] of Object.entries(images)) {
    if (tiles.length) content.push(`<g id="meia-${role}">${tiles.join("")}</g>`)
  }
  return content
}

export function measurementSvg(marks) {
  if (!marks?.length) return ""
  const leaders = [], labels = []
  const groups = marks.map(({id,points,arc,rings,color,tags,leader}) => {
    const shapes = [points,arc].filter(p => p.length > 1)
      .map(p => '<path d="M'+path(p)+'"/>')
    for (const {x,y,r,dashed} of rings) {
      shapes.push(circle(x,y,r,"none",dashed ? 'stroke-dasharray="5 4"' : ""))
    }
    const body = shapes.join("")
    if (leader) {
      leaders.push(`<g id="meia-leader-${id}" stroke-dasharray="4 3">` +
        line(...leader,"white",3.5) + line(...leader,color,1.5) + "</g>")
    }
    for (const {x,y,w,label,kind,atomIndex} of tags) {
      const fill = kind === "atom" ? "#30485e" : color
      const name = kind === "atom" ? "atom-number-"+(atomIndex+1) : "reading-"+id
      labels.push(`<g id="meia-${name}"><rect x="${n(x-w)}" y="${n(y-10)}" rx="6" width="${n(2*w)}" height="20" fill="${fill}"/>` +
        `<text x="${n(x)}" y="${n(y+.5)}" fill="white">${label}</text></g>`)
    }
    return `<g id="meia-measurement-${id}"><g stroke="white" stroke-width="4.5">${body}</g>` +
      `<g stroke="${color}" stroke-width="2">${body}</g></g>`
  })
  return '<g id="meia-measurements" fill="none" stroke-linejoin="round" font-family="Arial, sans-serif" ' +
    'font-size="13" font-weight="bold" text-anchor="middle" dominant-baseline="central">'+
    groups.join("")+leaders.join("")+labels.join("")+'</g>'
}

export function svgImage(options) {
  const {scene,projected,width,height,total,camera,axes} = options
  const defs = [], gradient = gradientFactory(defs)
  const content = hybridBody(options)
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
  content.push(measurementSvg(options.measurementMarks))
  const key = footer(annotationGeometry(width,height,camera,axes,scene.legend),gradient,scene.brightness)
  const inches = 8 / Math.max(width,total)
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${n(width*inches)}in" height="${n(total*inches)}in" viewBox="0 0 ${width} ${total}">`
    + `<defs><clipPath id="meia-view"><rect width="${width}" height="${height}"/></clipPath>${defs.join("")}</defs>`
    + (scene.transparent ? "" : '<rect width="100%" height="100%" fill="white"/>')
    + `<g id="meia-3d" clip-path="url(#meia-view)">${content.join("")}</g>${key}</svg>`
}
