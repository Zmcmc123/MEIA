import {angleArc} from "./measurement.mjs"
import {projectPoint} from "./scene.mjs"

export const ink = angle => angle ? "#66449c" : "#00675f"
export const distance = d => d.toFixed(3) + " Å"
export const angle = a => a.toFixed(2) + "°"
export const atomLabel = (symbol, sourceIndex) => symbol + " " + (sourceIndex + 1)
const font = "bold 13px Arial, sans-serif"

// All screen and print formats share one projection and one label placement pass.
// Unfinished picks and their A/B/C badges are interactive only.
export function measurementMarks(records, view, projected, width, height, symbols) {
  const project = p => projectPoint(p, view, width, height)
  const occupied = []
  const marks = records.map(({id, current, rows, active, atomNumbers}) => {
    const points = current.points.map(project)
    const arc = angleArc(current, view.width / width).map(project)
    const rings = []
    const picks = rows.map(row => projected[row])
    picks.forEach(({x,y,radius},i) => {
      const r = Math.max(6,radius + 3)
      rings.push({x,y,r})
      occupied.push({x,y,w:r,h:r})
      if (current.shifted?.[i]) rings.push({...points[i],r,dashed:true})
    })
    return {id, current, points, arc, rows, picks, rings, active, atomNumbers, tags:[], color:ink(rows.length === 3)}
  })
  function tag(mark, p, label, gap, direction, kind = "value", normal = null) {
    const w = label.length * 7.3 + 12
    if (p.x < -w || p.x > width+w || p.y < -16 || p.y > height+16) return
    const boxes = []
    for (const step of [0,24,48,72]) {
      const dx = w/2 + gap - 9 + step, dy = (gap+step)*direction
      const offsets = [[0,dy],[0,-dy],[dx,0],[-dx,0],[dx,dy],[-dx,dy],[dx,-dy],[-dx,-dy]]
      if (normal) {
        const d = 18 + Math.abs(normal.x)*w/2 + Math.abs(normal.y)*10 + step
        offsets.unshift([normal.x*d,normal.y*d],[-normal.x*d,-normal.y*d])
      }
      for (const [ox,oy] of offsets) {
        boxes.push({
          x:Math.max(w/2, Math.min(width-w/2,p.x+ox)),
          y:Math.max(11, Math.min(height-11,p.y+oy)), w:w/2, h:10,
        })
      }
    }
    // Leave room for a visible dashed leader, including at the viewport edges.
    const outside = b => (b.x-p.x)*normal.x + (b.y-p.y)*normal.y
    const separated = b => !normal || Math.abs(outside(b))
      >= Math.abs(normal.x)*b.w + Math.abs(normal.y)*b.h + 10
    const clear = b => separated(b) && occupied.every(o =>
      Math.abs(o.x-b.x) >= o.w+b.w+1 || Math.abs(o.y-b.y) >= o.h+b.h+1)
    // Prefer the outside of the arc so the leader does not cross its vertex.
    const radial = normal && mark.arc.length
    const box = (radial ? boxes.find(b => outside(b) > 0 && clear(b)) : null)
      ?? boxes.find(clear) ?? boxes.find(separated) ?? boxes[0]
    occupied.push(box)
    mark.tags.push({...box, label, kind, atomIndex:p.atomIndex})
    if (normal) mark.leader = [p, {x:box.x,y:box.y}]
  }
  const numbered = new Set()
  for (const m of marks) {
    if (!m.atomNumbers || !m.id) continue
    for (const [i,p] of m.picks.entries()) {
      if (numbered.has(p.atomIndex) || p.x<0 || p.y<0 || p.x>width || p.y>height) continue
      numbered.add(p.atomIndex)
      tag(m,p,atomLabel(symbols[m.rows[i]],p.atomIndex),p.radius+15,-1,"atom")
    }
  }
  for (const m of marks) {
    const {current,points:[a,b],arc} = m
    if (current.angle != null) {
      // The middle sample bisects the 3D angle, even in an oblique view.
      const anchor = arc[Math.floor(arc.length/2)] ?? b
      const dx = anchor.x-b.x, dy = anchor.y-b.y
      const radius = Math.hypot(dx,dy)
      const normal = radius > 1e-6 ? {x:dx/radius,y:dy/radius} : {x:0,y:-1}
      tag(m,anchor,angle(current.angle),26,1,"value",normal)
    } else if (current.length != null && !current.degenerate) {
      const dx = b.x-a.x, dy = b.y-a.y
      const length = Math.hypot(dx,dy)
      const normal = length > 1e-6 ? {x:-dy/length,y:dx/length} : {x:0,y:1}
      tag(m,{x:(a.x+b.x)/2,y:(a.y+b.y)/2},distance(current.length),26,1,"value",normal)
    }
  }
  for (const m of marks) {
    if (m.active && !m.id) {
      m.picks.forEach((p,i) => tag(m,p,"ABC"[i],p.radius+15,-1,"draft"))
    }
  }
  return marks
}

export function drawMeasurementMarks(ctx, marks, width, height) {
  if (!marks.length) return
  ctx.save()
  ctx.beginPath()
  ctx.rect(0,0,width,height)
  ctx.clip()
  ctx.lineJoin = "round"
  ctx.font = font
  ctx.textAlign = "center"
  ctx.textBaseline = "middle"
  for (const {points,arc,rings,color} of marks) {
    function stroke(dashed) {
      if (dashed) ctx.setLineDash([5,4])
      ctx.strokeStyle = "#ffffffee"
      ctx.lineWidth = 4.5
      ctx.stroke()
      ctx.strokeStyle = color
      ctx.lineWidth = 2
      ctx.stroke()
      ctx.setLineDash([])
    }
    for (const path of [points,arc]) {
      if (path.length < 2) continue
      ctx.beginPath()
      ctx.moveTo(path[0].x,path[0].y)
      for (const p of path.slice(1)) ctx.lineTo(p.x,p.y)
      stroke()
    }
    for (const {x,y,r,dashed} of rings) {
      ctx.beginPath()
      ctx.arc(x,y,r,0,Math.PI*2)
      stroke(dashed)
    }
  }
  for (const {leader,color} of marks) {
    if (!leader) continue
    ctx.beginPath()
    ctx.moveTo(leader[0].x,leader[0].y)
    ctx.lineTo(leader[1].x,leader[1].y)
    ctx.setLineDash([4,3])
    ctx.strokeStyle = "white"
    ctx.lineWidth = 3.5
    ctx.stroke()
    ctx.strokeStyle = color
    ctx.lineWidth = 1.5
    ctx.stroke()
    ctx.setLineDash([])
  }
  for (const {tags,color} of marks) {
    for (const {x,y,w,label,kind} of tags) {
      ctx.fillStyle = kind === "atom" ? "#30485e" : color
      ctx.beginPath()
      ctx.roundRect(x-w,y-10,2*w,20,6)
      ctx.fill()
      ctx.fillStyle = "white"
      ctx.fillText(label,x,y+.5)
    }
  }
  ctx.restore()
}
