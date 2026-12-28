import { zipSync } from "fflate"

// An eight-inch long edge matches the physical scale of the 2D figure.
// Never silently clamp DPI to the GPU texture limit.
export function imageSize(width, height, dpi) {
  if (!Number.isInteger(dpi) || dpi <= 0 || width <= 0 || height <= 0) {
    throw new RangeError("DPI / dimensions")
  }
  const scale = 8 * dpi / Math.max(width, height)
  return {width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)), scale}
}

// Tile only the drawing buffer. Projection, fade, contours and annotation size
// remain those of the whole frame. Pixel coordinates start at the top left.
export function tileCamera(view, x, y, width, height, fullWidth, fullHeight) {
  const sx = view.width / fullWidth, sy = view.height / fullHeight
  return {...view, fullHeight: view.height, width: width * sx, height: height * sy,
    pan: [view.pan[0] + (fullWidth - width - 2*x) * sx / 2,
          view.pan[1] - (fullHeight - height - 2*y) * sy / 2]}
}

export function printSize(width, height, total, dpi) {
  const size = imageSize(width, total, dpi)
  if (size.width * size.height > 100_000_000) throw new RangeError("DPI / dimensions")
  return {...size, bodyHeight:Math.max(1, Math.round(height * size.scale))}
}

export function drawTiles(graph, view, width, size, draw) {
  const {bodyHeight} = size
  const tile = 2048
  for (let y = 0; y < bodyHeight; y += tile) {
    for (let x = 0; x < size.width; x += tile) {
      const w = Math.min(tile, size.width - x), h = Math.min(tile, bodyHeight - y)
      if (graph.width !== w) graph.width = w
      if (graph.height !== h) graph.height = h
      const camera = tileCamera(view, x, y, w, h, size.width, bodyHeight)
      draw(camera, w * width / size.width, x, y)
    }
  }
}

export function printCanvas(graph, renderer, scene, view, width, height, total, dpi) {
  const size = printSize(width, height, total, dpi)
  const canvas = document.createElement("canvas")
  canvas.width = size.width
  canvas.height = size.height
  const ctx = canvas.getContext("2d")
  if (!ctx) throw new Error("Canvas")
  if (!scene.transparent) {
    ctx.fillStyle = "white"
    ctx.fillRect(0, 0, canvas.width, canvas.height)
  }
  drawTiles(graph, view, width, size, (camera, cssWidth, x, y) => {
    renderer.draw(camera, scene, cssWidth, scene.transparent, false)
    ctx.drawImage(graph, x, y)
  })
  ctx.setTransform(size.scale, 0, 0, size.scale, 0, 0)
  return canvas
}

// Canvas encoders default to 96 dpi. Replace or insert the PNG pHYs chunk
// before IDAT, leaving the compressed image and alpha channel untouched.
export function setPngDpi(bytes, dpi) {
  const input = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const chunk = new Uint8Array(21)
  const data = new DataView(chunk.buffer)
  data.setUint32(0, 9)
  data.setUint32(4, 0x70485973)
  const ppm = Math.round(dpi / .0254)
  data.setUint32(8, ppm)
  data.setUint32(12, ppm)
  chunk[16] = 1
  let crc = 0xffffffff
  for (const byte of chunk.subarray(4, 17)) {
    crc ^= byte
    for (let i = 0; i < 8; i++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0)
  }
  data.setUint32(17, ~crc)
  for (let start = 8; start + 12 <= bytes.length; start += 12 + input.getUint32(start)) {
    const tag = input.getUint32(start + 4)
    if (tag === 0x70485973 || tag === 0x49444154) {
      const end = tag === 0x70485973 ? start + 12 + input.getUint32(start) : start
      const result = new Uint8Array(bytes.length + chunk.length - (end - start))
      result.set(bytes.subarray(0, start))
      result.set(chunk, start)
      result.set(bytes.subarray(end), start + chunk.length)
      return result
    }
  }
  throw new Error("PNG")
}

export async function encodeRaster(canvas, format, dpi) {
  const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"))
  if (!blob) throw new Error("PNG")
  const bytes = new Uint8Array(await blob.arrayBuffer())
  if (format === "png") return setPngDpi(bytes, dpi)
  if (format !== "pdf") throw new Error("Format")
  // Lazy import keeps the PDF writer out of the initial viewer bundle.
  const {PDFDocument} = await import("pdf-lib")
  const doc = await PDFDocument.create()
  const image = await doc.embedPng(bytes)
  const width = image.width * 72 / dpi, height = image.height * 72 / dpi
  doc.addPage([width, height]).drawImage(image, {x:0, y:0, width, height})
  return doc.save()
}

const mimeTypes = {svg:"image/svg+xml", png:"image/png", pdf:"application/pdf"}

export function packImages(stem, format, three, two) {
  const name = stem.replace(/[\\/\x00-\x1F]/g, "_")
  const mime = mimeTypes[format]
  if (!mime || !(three?.length || two?.length)) throw new Error("Missing image")
  const file = view => name + "_" + view + "." + format
  if (three && two) {
    const bytes = zipSync({[file("3d")]:three, [file("2d")]:two}, {level:format === "svg" ? 3 : 0})
    return {name:name + ".zip", mime:"application/zip", bytes}
  }
  return {name:file(three ? "3d" : "2d"), mime, bytes:three ?? two}
}

export function downloadFile({name, mime, bytes}) {
  const link = document.createElement("a")
  link.download = name
  link.href = URL.createObjectURL(new Blob([bytes], {type:mime}))
  document.body.appendChild(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
}
