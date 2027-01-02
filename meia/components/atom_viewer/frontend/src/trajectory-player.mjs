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
  const raw = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
  const view = raw.byteOffset%4 ? raw.slice() : raw
  const values = new Float32Array(view.buffer,view.byteOffset,view.byteLength/4)
  let offset = stride*window.records.length
  const pairs = new Int32Array(view.buffer,view.byteOffset,values.length)
  const expected = window.records.reduce((size, item) => {
    const [vertices,faces] = item.mesh ?? [0,0]
    return size + 2*(item.pairs ?? 0) + 3*(vertices+faces)
  },offset)
  if (view.byteLength !== expected*4) throw new Error("Invalid coordinate payload")
  window.records.forEach((record, row) => {
    const cell = window.cells[record.cell]
    cache.delete(record.index)
    const end = offset + 2*(record.pairs ?? 0)
    const [nv,nf] = record.mesh ?? [0,0]
    const verticesEnd = end+3*nv, facesEnd = verticesEnd+3*nf
    const mesh = nf ? {vertices:values.slice(end,verticesEnd), faces:pairs.slice(verticesEnd,facesEnd),
      opacity:window.opacity} : null
    cache.set(record.index, {record, cell, mesh, edges:pairs.slice(offset,end),
      values:values.slice(row*stride,(row+1)*stride)})
    offset = facesEnd
    while (cache.size > capacity) cache.delete(cache.keys().next().value)
  })
}

function triples(data) {
  const rows = []
  for (let i=0; i<data.length; i+=3) rows.push([data[i],data[i+1],data[i+2]])
  return rows
}

export function previewFrame({record, cell, values, edges, mesh}, sources, replicas, count, radii) {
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
  const surface = mesh ? {vertices:triples(mesh.vertices), faces:triples(mesh.faces), opacity:mesh.opacity} : null
  return {...record, axes, scene:{points, imageShifts, measurementCell, lines, bonds, surface}}
}

export async function fetchWindow(channel, indices) {
  const response = await fetch(channel.url, {mode:"same-origin", cache:"no-store",
    headers:{"X-Meia-Key":channel.key, "X-Meia-Indices":JSON.stringify(indices)}})
  if (!response.ok) throw new Error("Window unavailable")
  const packet = await response.arrayBuffer()
  const length = new DataView(packet).getUint32(0,true)
  const window = JSON.parse(new TextDecoder().decode(new Uint8Array(packet,4,length)))
  return {window, frames:new Uint8Array(packet,4+length)}
}

export function trajectoryPlayer(send, present, setBusy, clock = () => performance.now()) {
  const el = id => document.getElementById("md-" + id)
  const panel = document.getElementById("md")
  const track = el("track"), frame = el("frame"), time = el("time")
  const play = el("play"), state = el("state")
  const coordinates = new Map(), fast = el("fast")
  const capacity = () => md.windowSize + Math.min(128, md.windowSize)
  let exporting = false
  let sources, radii, waitingFor
  let source, md, current, playing = false, syncing = false, pending, serial = 0
  let timer, last, failure, dragging = false, reference, fitKey
  let requestedAt, deliveryMs = 0, batchSize, startedAt, draws, actualFps
  const storageKey = "meia.trajectory.v1"
  // Streamlit can replace the iframe after a full-page rerun. Retain only
  // the latest transport settings and camera bounds, never the trajectory.
  function persist() {
    if (!md) return
    try {
      sessionStorage.setItem(storageKey, JSON.stringify({
        source, smoothPlayback:fast.checked, range:range(), fps:el("fps").value, unit:el("unit").value, reference, fitKey,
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
    if (saved?.source !== source) {
      const settings = md.playback
      saved = settings && {smoothPlayback:settings.smooth, range:settings,
        fps:String(settings.fps), unit:settings.unit}
      reference = fitKey = undefined
    }
    fast.checked = md.playback?.smooth ?? (saved?.smoothPlayback === true)
    const r = saved?.range
    el("start").value = clamp((r?.start ?? 0)+1,md.total)
    el("end").value = Math.max(Number(el("start").value),clamp((r?.end ?? md.total-1)+1,md.total))
    el("stride").value = clamp(r?.stride,md.total)
    el("loop").checked = r?.loop !== false
    el("reverse").checked = r?.reverse === true
    el("fps").value = ["1","2","5","10","15","24","30"].includes(saved?.fps) ? saved.fps : "30"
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
      current.scene?.surface && t.surface,
      md.tracking?.species.length && t.matches + " " + (current.selected?.length ?? 0),
      playing && actualFps && actualFps + " FPS",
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

  // Both shaders use the same ordinary bonds. Committing a frame restores
  // the full scene, including any hydrogen bonds enabled in the sidebar.
  function preview(index) {
    const entry = coordinates.get(index)
    if (!entry) return false
    const frame = fast.checked && entry.mesh ? {...entry, mesh:null} : entry
    current = previewFrame(frame, sources, md.replicas, md.ids.length, radii)
    present({...current, stepBy:(range().reverse ? -1 : 1)*range().stride, smoothPlayback:fast.checked})
    readout()
    state.textContent = !fast.checked && current.mesh && !current.scene.surface ? md.messages.noSurface : ""
    return true
  }

  async function request(indices) {
    pending = ++serial
    requestedAt = clock()
    const event = {event_type:"md_window", token:md.token, event_id:pending, indices}
    if (md.channel) {
      try {
        const {window, frames} = await fetchWindow(md.channel, indices)
        receive({md_chunk:{token:event.token,request:event.event_id,window}, frames})
        return
      } catch {
        if (pending !== event.event_id || md?.token !== event.token) return
        md.channel = null
      }
    }
    send(event)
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
    const playback = {...range(), fps:Number(el("fps").value), unit:el("unit").value, smooth:fast.checked}
    send({event_type:"md_seek", token:md.token, index, time:targetTime, event_id:waitingFor, playback})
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
    setBusy(true, fast.checked)
    batchSize = Math.min(md.windowSize, 64)
    deliveryMs = draws = actualFps = 0
    startedAt = null
    readout()
    last = null
    timer = requestAnimationFrame(tick)
  }

  function prefetch(starting = false) {
    if (!playing || pending != null) return
    if (coordinates.size === md.total) return
    const ahead = upcoming(current.index, range(), batchSize*2)
    const ready = ahead.findIndex(i => !coordinates.has(i))
    if (ready < 0 || ready > batchSize) return
    // Start with four frames when cold. On resume, size the first request
    // to the frames already buffered in the chosen direction and stride.
    if (starting) batchSize = Math.min(batchSize, Math.max(4, ready))
    // Prefer whole batches. Retain a full window of headroom to absorb
    // variable read times, without evicting frames we still need to draw.
    request(ahead.slice(ready).filter(i => !coordinates.has(i)).slice(0,batchSize))
    return starting && ready < Math.min(batchSize, Math.ceil(Number(el("fps").value)*.8))
  }

  function tick(now) {
    if (!playing) return
    if (last === null) {
      last = 0
      // A new stride, reverse playback or a distant seek can leave only a
      // handful of usable frames. Fill one batch before starting the clock.
      if (prefetch(true)) {
        state.textContent = md.messages.buffer
        return
      }
    }
    const interval = Math.max(1000/Number(el("fps").value), deliveryMs*1.08)
    if (now+1 < last+interval) {
      timer = requestAnimationFrame(tick)
      return
    }
    const next = advance(current.index, range())
    if (next == null || next === current.index) return commit(current.index)
    if (!coordinates.has(next)) {
      state.textContent = md.messages.buffer
      prefetch()
      return
    }
    if (startedAt === null) startedAt = now
    if (now-startedAt >= 1000) {
      actualFps = Math.round(1000*draws/(now-startedAt))
      draws = 0
      startedAt = now
    }
    draws++
    preview(next)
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
    if (pending == null) request([index])
  }

  function receive({md_chunk: reply, frames}) {
    if (!md || md.token !== reply.token || pending !== reply.request) return
    pending = null
    try {
      if (reply.error) throw new Error(reply.error)
      storeCoordinates(coordinates,reply.window,frames,md.ids.length,capacity())
      const count = reply.window.records.length
      // If sustained throughput is below the target, slow the clock evenly.
      // A partial tail, cache hole or one-frame scrub is not a throughput sample.
      if (playing && count === batchSize) {
        const sample = (clock()-requestedAt)/count
        deliveryMs = deliveryMs ? .7*deliveryMs + .3*sample : sample
        // Aim for about 300 ms of work per request. Grow gradually on fast reads.
        batchSize = Math.min(md.windowSize, 64, 2*count, Math.max(2, Math.round(300/deliveryMs)))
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
    return md && options?.token === md.token && (exporting || playing || dragging || (syncing && options.ack !== waitingFor))
  }

  function mount(id, options, rows, bytes, sizes) {
    cancelAnimationFrame(timer)
    // Smooth windows omit the mesh. Discard those frames when switching back to lit playback.
    if (md?.token !== options?.token || md?.animatedSurface !== options?.animatedSurface) coordinates.clear()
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
    if (!dragging) {
      pending = null
      setBusy(true, fast.checked)
    }
    dragging = true
    playing = false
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
    if (!md || syncing || exporting || event.target.closest?.("#movie") || event.metaKey || event.ctrlKey || event.altKey ||
        event.target.matches("input,select,textarea,[contenteditable]")) return
    if (event.code === "Space") toggle()
    else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      seek(current.index+1 + (event.key === "ArrowLeft" ? -1 : 1) * (event.shiftKey ? 10 : 1))
    } else if (event.key === "Home") first()
    else if (event.key === "End") end()
    else return
    event.preventDefault()
  })
  // Update the downloadable snapshot while paused. During motion the next
  // pause/release sends the controls with the frame, never on every tick.
  const controls = ["start","end","stride","reverse","loop","fast","unit","fps"].map(el)
  panel.addEventListener("change", event => {
    persist()
    if (!playing && !dragging && controls.includes(event.target)) commit(current.index)
  })
  return {mount, receive, fit, obsolete, range, set exporting(value) { exporting = value }, get busy() { return playing || syncing || dragging }}
}
