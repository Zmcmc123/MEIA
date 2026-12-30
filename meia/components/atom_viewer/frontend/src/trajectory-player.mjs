import {unzlibSync, strFromU8} from "fflate"

// All transport arithmetic is zero based. Only the input fields are one based.
export function advance(index, {start, end, stride, reverse, loop}) {
  if (index < start || index > end) return reverse ? end : start
  const next = index + (reverse ? -stride : stride)
  if (next >= start && next <= end) return next
  return loop ? (reverse ? end : start) : null
}

export function upcoming(index, range, limit) {
  const result = []
  let next = index
  while (result.length < limit) {
    next = advance(next, range)
    if (next == null || result.includes(next)) break
    result.push(next)
  }
  return result
}

// Retain one copy of each source position, even when the viewport shows replicas.
// Copy individual slices so evicting a frame can release its backing storage.
export function storeCoordinates(cache, window, bytes, count, capacity) {
  const stride = 3*count*(window.shifts ? 2 : 1)
  const values = new Float32Array(new Uint8Array(bytes).buffer)
  let offset = stride*window.records.length
  const pairs = new Int32Array(values.buffer)
  const expected = window.records.reduce((size, item) => size+2*(item.pairs ?? 0),offset)
  if (values.length !== expected) throw new Error("Invalid coordinate payload")
  window.records.forEach((record, row) => {
    const cell = window.cells[record.cell]
    cache.delete(record.index)
    const end = offset + 2*(record.pairs ?? 0)
    cache.set(record.index, {record, cell, edges:pairs.slice(offset,end),
      values:values.slice(row*stride,(row+1)*stride)})
    offset = end
    while (cache.size > capacity) cache.delete(cache.keys().next().value)
  })
}

export function previewFrame({record, cell, values, edges}, sources, replicas, count, radii) {
  const points = [], imageShifts = []
  const {axes, lines, measurementCell} = cell
  const wrap = values.length > 3*count
  for (let row = 0; row < sources.length; row++) {
    const i = 3*sources[row], j = 3*count+i
    const [a,b,c] = replicas[row]
    const p = [values[i], values[i+1], values[i+2]]
    if (axes && (a || b || c)) {
      for (let d=0; d<3; d++) p[d] += a*axes[0][d]+b*axes[1][d]+c*axes[2][d]
    }
    points.push(p)
    imageShifts.push(wrap ? [a+values[j],b+values[j+1],c+values[j+2]] : replicas[row])
  }
  // Split each bond halfway between the two exposed sphere surfaces.
  const bonds = []
  for (let k=0; k<edges.length; k+=2) {
    const i=edges[k], j=edges[k+1], a=points[i], b=points[j]
    const dx=b[0]-a[0], dy=b[1]-a[1], dz=b[2]-a[2]
    const d=Math.hypot(dx,dy,dz)
    if (d <= radii[i]+radii[j]+1e-12) continue
    const f=.5*(1+(radii[i]-radii[j])/d)
    bonds.push([i,j,[a[0]+f*dx,a[1]+f*dy,a[2]+f*dz]])
  }
  return {...record, axes, scene:{points, imageShifts, measurementCell, lines, bonds}}
}

export function trajectoryPlayer(send, present, setBusy) {
  const el = id => document.getElementById("md-" + id)
  const panel = document.getElementById("md")
  const track = el("track"), frame = el("frame"), time = el("time")
  const play = el("play"), state = el("state")
  const cache = new Map(), coordinates = new Map(), fast = el("fast")
  const capacity = () => md.windowSize + Math.min(128, md.windowSize)
  let sources, radii, waitingFor
  let source, md, current, playing = false, syncing = false, pending, serial = 0
  let timer, last, failure, dragging = false, reference, fitKey
  const storageKey = "meia.trajectory.v1"
  // Streamlit can replace the iframe after a full-page rerun. Retain only
  // the latest transport settings and camera bounds, never the trajectory.
  function persist() {
    if (!md) return
    try {
      sessionStorage.setItem(storageKey, JSON.stringify({
        source, fast:fast.checked, range:range(), fps:el("fps").value, unit:el("unit").value, reference, fitKey,
      }))
    } catch { /* storage is optional */ }
  }

  function fit(bounds, reset = false) {
    if (!md) return bounds
    if (reset || !reference || fitKey !== md.fit) {
      reference = bounds
      fitKey = md.fit
      persist()
    }
    return reference
  }

  function restore() {
    let saved
    try { saved = JSON.parse(sessionStorage.getItem(storageKey)) } catch { /* private session */ }
    if (saved?.source !== source) saved = null
    fast.checked = saved?.fast ?? (md.replicas.length >= 250)
    const r = saved?.range
    el("start").value = clamp((r?.start ?? 0)+1,md.total)
    el("end").value = Math.max(Number(el("start").value),clamp((r?.end ?? md.total-1)+1,md.total))
    el("stride").value = clamp(r?.stride,md.total)
    el("loop").checked = r?.loop !== false
    el("reverse").checked = r?.reverse === true
    const defaultFps = fast.checked ? "30" : "10"
    el("fps").value = ["1","2","5","10","15","24","30"].includes(saved?.fps) ? saved.fps : defaultFps
    el("unit").value = saved?.unit === "ps" ? "ps" : "fs"
    const vector = a => Array.isArray(a) && a.length === 3 && a.every(Number.isFinite)
    if (vector(saved?.reference?.origin) && vector(saved?.reference?.span)) {
      reference = saved.reference
      fitKey = saved.fitKey
    }
  }
  const unit = () => el("unit").value === "ps" ? 1000 : 1
  const clamp = (n, max) => Math.min(max, Math.max(1, Math.trunc(Number(n)) || 1))
  const range = () => ({
    start: Number(el("start").value)-1, end: Number(el("end").value)-1,
    stride: Number(el("stride").value), reverse: el("reverse").checked, loop: el("loop").checked,
  })

  function readout() {
    const {index, step, energy} = current
    const t = md.messages
    el("counter").textContent = t.frame + "  " + (index+1) + " / " + md.total
    el("meta").textContent = [
      step != null && t.step + " " + step,
      energy != null && "E " + energy,
    ].filter(Boolean).join("    ·    ")
    if (!dragging) {
      track.value = index+1
      if (document.activeElement !== frame) frame.value = index+1
    }
    el("time-label").hidden = current.time == null
    if (document.activeElement !== time && current.time != null) {
      time.value = Number((current.time/unit()).toPrecision(12))
    }
    fast.disabled = playing || syncing || dragging
    play.disabled = syncing || dragging || md.total < 2
    play.textContent = playing ? "Ⅱ  " + t.pause : "▶  " + t.play
    play.setAttribute("aria-label", playing ? t.pause : t.play)
  }

  // Geometry transport and shading are independent. Lit playback can reuse
  // the coordinate window when no hydrogen-bond overlay is needed.
  const useCoordinates = () => fast.checked || md.hydrogenBonds === false

  function showFrame(item) {
    current = item
    present({...item, smoothPlayback:fast.checked})
    readout()
    state.textContent = ""
  }

  function preview(index) {
    const entry = coordinates.get(index)
    if (!entry) return false
    showFrame(previewFrame(entry, sources, md.replicas, md.ids.length, radii))
    return true
  }

  function request(indices, local) {
    pending = ++serial
    send({event_type:local ? "md_window" : "md_chunk", token:md.token, event_id:pending, indices})
  }

  function commit(index, targetTime = null) {
    cancelAnimationFrame(timer)
    pending = null
    playing = dragging = false
    syncing = true
    setBusy(true)
    readout()
    state.textContent = md.messages.sync
    waitingFor = ++serial
    send({event_type:"md_seek", token:md.token, index, time:targetTime, event_id:waitingFor})
  }

  function seek(n) {
    const index = clamp(n,md.total)-1
    if (index !== current.index) preview(index)
    commit(index)
  }

  function toggle() {
    if (playing) return commit(current.index)
    if (md.total < 2 || syncing) return
    playing = true
    setBusy(true)
    readout()
    last = 0
    timer = requestAnimationFrame(tick)
  }

  function prefetch() {
    if (!playing || pending != null) return
    const local = useCoordinates()
    const store = local ? coordinates : cache
    if (store.size === md.total) return
    const limit = local ? Math.min(md.windowSize,64) : md.limit
    const ahead = upcoming(current.index, range(), limit*2)
    const missing = ahead.filter(i => !store.has(i))
    if (!missing.length || (store.has(ahead[0]) && missing.length < Math.ceil(limit/2))) return
    request(missing.slice(0,limit),local)
  }

  function tick(now) {
    if (!playing) return
    const interval = 1000/Number(el("fps").value)
    if (now+1 < last+interval) {
      timer = requestAnimationFrame(tick)
      return
    }
    const next = advance(current.index, range())
    if (next == null || next === current.index) return commit(current.index)
    const local = useCoordinates()
    if (!(local ? coordinates : cache).has(next)) {
      state.textContent = md.messages.buffer
      prefetch()
      return
    }
    if (local) preview(next)
    else showFrame(cache.get(next))
    // Keep the target cadence without adding draw time to every interval.
    last = Math.max(last+interval, now-interval*.5)
    prefetch()
    timer = requestAnimationFrame(tick)
  }

  function scrub() {
    if (!dragging) return
    const index = Number(track.value)-1
    if (preview(index)) return
    state.textContent = md.messages.buffer
    if (pending == null) request([index],true)
  }

  function receive({md_chunk: reply, frames}) {
    if (!md || md.token !== reply.token || pending !== reply.request) return
    pending = null
    try {
      if (reply.error) throw new Error(reply.error)
      if (reply.window) {
        storeCoordinates(coordinates,reply.window,frames,md.ids.length,capacity())
      } else {
        for (const item of JSON.parse(strFromU8(unzlibSync(new Uint8Array(frames))))) {
          cache.set(item.index, item)
          while (cache.size > md.limit*3) cache.delete(cache.keys().next().value)
        }
      }
      cancelAnimationFrame(timer)
      if (dragging) timer = requestAnimationFrame(scrub)
      if (playing) timer = requestAnimationFrame(tick)
    } catch (error) {
      failure = md.messages.error + " · " + error.message
      commit(current.index)
    }
  }

  function obsolete(options) {
    return md && options?.token === md.token && (dragging || (syncing && options.ack !== waitingFor))
  }

  function mount(id, options, rows, bytes, sizes) {
    cancelAnimationFrame(timer)
    if (md?.token !== options?.token) {
      cache.clear()
      coordinates.clear()
    }
    sources = rows
    radii = sizes
    pending = null
    syncing = playing = dragging = false
    panel.hidden = !options
    md = current = options
    if (!options) {
      source = null
      return
    }
    if (md.window) storeCoordinates(coordinates,md.window,bytes,md.ids.length,capacity())
    fast.parentElement.title = md.messages.fastHelp
    const axes = ["a","b","c"].filter((_,i) => md.pbc?.[i]).join("")
    const mode = md.wrap ? (md.unwrap ? "groups" : "wrap") : (md.unwrap ? "whole" : "raw")
    el("periodic").textContent = axes ? "PBC " + axes + " · " + md.messages[mode] : md.messages.noPbc
    if (source !== id) {
      failure = null
      source = id
      restore()
    }
    for (const field of [track, frame, el("start"), el("end"), el("stride")]) field.max = md.total
    for (const span of panel.querySelectorAll("[data-md]")) span.textContent = md.messages[span.dataset.md]
    for (const key of ["first","last","prev","next"]) {
      el(key).title = md.messages[key]
      el(key).setAttribute("aria-label", md.messages[key])
    }
    track.setAttribute("aria-label", md.messages.frame)
    panel.title = md.messages.keys
    state.textContent = failure ?? ""
    failure = null
    readout()
  }

  const step = n => seek(current.index+1 + n*range().stride)
  const first = () => seek(range().start+1)
  const end = () => seek(range().end+1)
  play.onclick = toggle
  el("prev").onclick = () => step(-1)
  el("next").onclick = () => step(1)
  el("first").onclick = first
  el("last").onclick = end
  track.oninput = () => {
    if (!dragging) pending = null
    dragging = true
    playing = false
    setBusy(true)
    frame.value = track.value
    cancelAnimationFrame(timer)
    timer = requestAnimationFrame(scrub)
  }
  track.onchange = () => { dragging = false; seek(track.value) }
  frame.onchange = () => { const value = frame.value; frame.blur(); seek(value) }
  time.onchange = () => { const value = Number(time.value)*unit(); time.blur(); commit(null,value) }
  for (const field of [time,frame]) field.onkeydown = event => {
    if (event.key === "Enter") field.blur()
  }
  el("unit").onchange = readout
  for (const key of ["start","end","stride"]) el(key).onchange = () => {
    el(key).value = clamp(el(key).value,md.total)
    if (range().end < range().start) el(key === "start" ? "end" : "start").value = el(key).value
  }
  window.addEventListener("keydown", event => {
    if (!md || syncing || event.metaKey || event.ctrlKey || event.altKey ||
        event.target.matches("input,select,textarea,[contenteditable]")) return
    if (event.code === "Space") toggle()
    else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      seek(current.index+1 + (event.key === "ArrowLeft" ? -1 : 1) * (event.shiftKey ? 10 : 1))
    } else if (event.key === "Home") first()
    else if (event.key === "End") end()
    else return
    event.preventDefault()
  })
  panel.addEventListener("change",persist)
  return {mount, receive, fit, obsolete, get busy() { return playing || syncing || dragging }}
}
