import {fetchWindow, previewFrame, storeCoordinates} from "./trajectory-player.mjs"

export function movieIndices(text, range, total) {
  const indices = []
  function add(i) {
    if (!Number.isInteger(i) || i < 0 || i >= total || indices.length >= 20000) throw new RangeError()
    indices.push(i)
  }
  if (text.trim()) {
    for (const term of text.split(/[,，]/)) {
      const match = term.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/)
      if (!match) throw new RangeError()
      const first = Number(match[1]), last = Number(match[2] ?? match[1])
      if (last < first || last > total) throw new RangeError()
      for (let i=first; i<=last; i++) add(i-1)
    }
  } else {
    const {start, end, reverse, stride} = range
    if (!Number.isInteger(stride) || stride < 1) throw new RangeError()
    for (let i=0; i<=end-start; i+=stride) add(reverse ? end-i : start+i)
  }
  if (!indices.length) throw new RangeError()
  return indices
}

const mime = {png:"application/zip", mp4:"video/mp4", webm:"video/webm", gif:"image/gif"}

export function movieControls(player, setup) {
  const el = id => document.getElementById("movie-"+id)
  const panel = document.getElementById("movie")
  const status = el("status"), link = el("download"), image = el("image"), video = el("video")
  const start = el("start"), preview = el("preview"), cancel = el("cancel")
  let args, socket, url, restore, token

  function clear() {
    link.hidden = image.hidden = video.hidden = true
    video.pause()
    for (const node of [video,image]) node.removeAttribute("src")
    link.removeAttribute("href")
    if (url) URL.revokeObjectURL(url)
    url = null
    status.textContent = ""
  }

  function lock(busy) {
    // Keep Cancel and the preview accessible. Do not remount the viewer.
    const shell = panel.closest(".viewer-shell")
    for (const node of shell.children) if (node.id !== "md") node.inert = busy
    for (const node of panel.parentElement.children) if (node !== panel) node.inert = busy
    el("settings").inert = busy
    cancel.hidden = !busy
    player.exporting = busy
  }

  function finish(message) {
    socket?.close()
    socket = null
    restore?.()
    restore = null
    lock(false)
    status.textContent = message
  }

  function mount(next) {
    args = next
    if (socket) finish("")
    const md = args.trajectory
    if (token !== md?.token) {
      clear()
      el("list").value = ""
      token = md?.token
    }
    if (!md) return
    el("help").textContent = md.channel ? md.messages.movieHelp : md.messages.localOnly
    start.disabled = preview.disabled = !md.channel
    panel.title = ""
  }

  function run(isPreview) {
    if (socket) return
    const md = args.trajectory, t = md.messages
    if (player.busy) {
      status.textContent = t.pauseFirst
      return
    }
    const range = player.range()
    let indices
    try {
      indices = movieIndices(el("list").value, range, md.total)
    } catch {
      status.textContent = t.invalidFrames
      return
    }
    clear()
    const dimension = isPreview ? "2d" : el("dimension").value
    const format = isPreview ? "preview" : el("format").value
    const fps = Number(document.getElementById("md-fps").value)
    const width = Number(el("width").value)
    let job
    try {
      job = setup(width, dimension)
    } catch {
      status.textContent = t.movieError
      return
    }
    const {height, viewport, matrix} = job
    const config = {key:md.channel.key, dimension, format, width, height, indices, fps, viewport, matrix}
    restore = job.restore
    lock(true)
    status.textContent = "0 / " + indices.length
    const address = new URL(md.channel.url + "/movie", location.href)
    address.protocol = address.protocol === "https:" ? "wss:" : "ws:"
    try {
      socket = new WebSocket(address)
    } catch {
      finish(t.movieError)
      return
    }
    const ws = socket
    ws.binaryType = "arraybuffer"
    const cache = new Map(), blocks = []
    let pos = 0, last = 0
    ws.onopen = () => ws.send(JSON.stringify(config))
    ws.onclose = event => {
      if (socket === ws) finish(t[event.reason] || t.movieError)
    }
    ws.onmessage = async ({data}) => {
      if (socket !== ws) return
      try {
        if (data === "ready") {
          const index = indices[pos]
          if (dimension === "3d") {
            if (!cache.has(index)) {
              cache.clear()
              const batch = indices.slice(pos, pos+Math.min(md.windowSize, 16))
              const {window,frames} = await fetchWindow(md.channel,batch)
              if (socket !== ws) return
              storeCoordinates(cache,window,frames,md.ids.length,batch.length)
            }
            const item = previewFrame(cache.get(index), args.figure.source, md.replicas, md.ids.length, args.figure.radii)
            item.smoothPlayback = document.getElementById("md-fast").checked
            item.stepBy = pos ? index-indices[pos-1] : 0
            ws.send(job.capture(item))
          } else {
            if (isPreview) {
              const delay = last+1000/fps-performance.now()
              if (delay > 0) await new Promise(resolve => setTimeout(resolve, delay))
              if (socket !== ws) return
              last = performance.now()
            }
            ws.send("next")
          }
          status.textContent = (++pos) + " / " + indices.length + " · " + t.frame + " " + (index+1)
        } else if (data === "done") {
          if (!isPreview) {
            const blob = new Blob(blocks,{type:mime[format]})
            url = URL.createObjectURL(blob)
            link.href = url
            link.download = "meia_" + dimension + "_" + indices.length + "." + (format === "png" ? "zip" : format)
            link.hidden = false
            if (format !== "png") {
              const media = format === "gif" ? image : video
              media.src = url
              media.hidden = false
            }
          }
          finish(t.complete + " · " + indices.length + " · " + width + " × " + height)
        } else if (isPreview) {
          if (url) URL.revokeObjectURL(url)
          url = image.src = URL.createObjectURL(new Blob([data],{type:"image/png"}))
          image.hidden = false
        } else blocks.push(data)
      } catch {
        if (socket === ws) finish(t.movieError)
      }
    }
  }
  start.onclick = () => run(false)
  preview.onclick = () => run(true)
  cancel.onclick = () => { finish(""); clear() }
  return {mount}
}
