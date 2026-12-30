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

export function trajectoryPlayer(send, present, setBusy) {
  const el = id => document.getElementById("md-" + id)
  const panel = document.getElementById("md")
  const track = el("track"), frame = el("frame"), time = el("time")
  const play = el("play"), state = el("state")
  const cache = new Map()
  let source, md, current, playing = false, syncing = false, pending, serial = 0
  let timer, last, failure, dragging = false, reference, fitKey
  const storageKey = "meia.trajectory.v1"
  // Streamlit can replace the iframe after a full-page rerun. Retain only
  // the latest transport settings and camera bounds, never the trajectory.
  function persist() {
    if (!md) return
    try {
      sessionStorage.setItem(storageKey, JSON.stringify({
        source, range:range(), fps:el("fps").value, unit:el("unit").value, reference, fitKey,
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
    const r = saved?.range
    el("start").value = clamp((r?.start ?? 0)+1,md.total)
    el("end").value = Math.max(Number(el("start").value),clamp((r?.end ?? md.total-1)+1,md.total))
    el("stride").value = clamp(r?.stride,md.total)
    el("loop").checked = r?.loop !== false
    el("reverse").checked = r?.reverse === true
    el("fps").value = ["1","2","5","10","15","24","30"].includes(saved?.fps) ? saved.fps : "10"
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
    play.disabled = syncing || md.total < 2
    play.textContent = playing ? "Ⅱ  " + t.pause : "▶  " + t.play
    play.setAttribute("aria-label", playing ? t.pause : t.play)
  }

  function commit(kind, index, targetTime = null) {
    if (syncing) return
    clearTimeout(timer)
    pending = null
    playing = false
    syncing = true
    setBusy(true)
    readout()
    state.textContent = md.messages.sync
    send({event_type:kind, token:md.token, index, time:targetTime, event_id:++serial})
  }

  function seek(n) {
    commit("md_seek", clamp(n,md.total)-1)
  }

  function toggle() {
    if (playing) return seek(current.index+1)
    if (md.total > 1) commit("md_start",current.index)
  }

  function prefetch() {
    if (!playing || pending != null) return
    const ahead = upcoming(current.index, range(), md.limit*2)
    const missing = ahead.filter(i => !cache.has(i))
    if (!missing.length || (cache.has(ahead[0]) && missing.length < Math.ceil(md.limit/2))) return
    pending = ++serial
    send({event_type:"md_chunk", token:md.token, event_id:pending, indices:missing.slice(0,md.limit)})
  }

  function tick() {
    if (!playing) return
    const next = advance(current.index, range())
    if (next == null || next === current.index) return seek(current.index+1)
    if (!cache.has(next)) {
      state.textContent = md.messages.buffer
      prefetch()
      return
    }
    current = cache.get(next)
    present(current)
    last = performance.now()
    state.textContent = ""
    readout()
    prefetch()
    timer = setTimeout(tick, 1000/Number(el("fps").value))
  }

  function receive({md_chunk: reply, frames}) {
    if (!playing || md.token !== reply.token || pending !== reply.request) return
    pending = null
    try {
      if (reply.error) throw new Error(reply.error)
      for (const item of JSON.parse(strFromU8(unzlibSync(new Uint8Array(frames))))) {
        cache.set(item.index, item)
        while (cache.size > md.limit*3) cache.delete(cache.keys().next().value)
      }
      clearTimeout(timer)
      timer = setTimeout(tick, Math.max(0, last + 1000/Number(el("fps").value) - performance.now()))
    } catch (error) {
      failure = md.messages.error + " · " + error.message
      seek(current.index+1)
    }
  }

  function mount(id, options) {
    clearTimeout(timer)
    cache.clear()
    pending = null
    syncing = playing = dragging = false
    panel.hidden = !options
    md = current = options
    if (!options) {
      source = null
      return
    }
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
    playing = options.playing
    readout()
    if (playing) {
      last = 0
      timer = setTimeout(tick,0)
    }
  }

  const step = n => seek(current.index+1 + n*range().stride)
  const first = () => seek(range().start+1)
  const end = () => seek(range().end+1)
  play.onclick = toggle
  el("prev").onclick = () => step(-1)
  el("next").onclick = () => step(1)
  el("first").onclick = first
  el("last").onclick = end
  track.oninput = () => { dragging = true; frame.value = track.value }
  track.onchange = () => { dragging = false; seek(track.value) }
  frame.onchange = () => { const value = frame.value; frame.blur(); seek(value) }
  time.onchange = () => { const value = Number(time.value)*unit(); time.blur(); commit("md_seek",null,value) }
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
  return {mount, receive, fit, get busy() { return playing || syncing }}
}
