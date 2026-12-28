// Recover transparent layers which reproduce a lit WebGL pixel over an
// editable solid color. For source-over T = (1 - a) B + a S, use the least
// opacity that keeps every component of S in [0,255]. This leaves as much
// of the editable base visible as possible, even on saturated colors.
export function splitLight(pixels, index, base, shadows, highlights, offset) {
  let fraction = 0, delta = 0
  for (let c = 0; c < 3; c++) {
    const diff = pixels[index+c] - base[c]
    if (!diff) continue
    delta += diff
    fraction = Math.max(fraction, diff > 0 ? diff/(255-base[c]) : -diff/base[c])
  }
  if (!fraction) return
  const alpha = Math.ceil(255*fraction)
  const overlay = delta >= 0 ? highlights : shadows
  overlay[offset+3] = alpha
  for (let c = 0; c < 3; c++) {
    overlay[offset+c] = base[c] + (pixels[index+c]-base[c])*255/alpha
  }
}

// Tight bitmap bounds prevent empty rectangles spanning the whole artboard.
export function visibleRect(pixels, width, height) {
  let x0 = width, y0 = height, x1 = -1, y1 = -1
  for (let y=0; y<height; y++) {
    for (let x=0, a=4*y*width+3; x<width; x++, a+=4) {
      if (!pixels[a]) continue
      x0 = Math.min(x0,x)
      x1 = Math.max(x1,x)
      y0 = Math.min(y0,y)
      y1 = y
    }
  }
  if (x1 < x0) return null
  return {x:x0, y:y0, width:x1-x0+1, height:y1-y0+1}
}

// Atom disks are in export pixels. Visit the frontmost disks first so that
// overlapping atoms do not contribute the same antialiased edge twice.
// Only the clipped tile and the current atom's small patches need buffers.
export function splitAtomTile(pixels, tile, atoms, emit) {
  const {x:tx,y:ty,width,height} = tile
  for (const atom of atoms) {
    const {x,y,outer,r,base} = atom
    const x0 = Math.max(tx,Math.floor(x-outer)), x1 = Math.min(tx+width,Math.ceil(x+outer))
    const y0 = Math.max(ty,Math.floor(y-outer)), y1 = Math.min(ty+height,Math.ceil(y+outer))
    if (x0 >= x1 || y0 >= y1) continue
    const w = x1-x0, h = y1-y0
    const interior = Math.max(0,r-1)**2
    let layers
    for (let j=y0; j<y1; j++) {
      const dy2 = (j+.5-y)**2
      for (let i=x0; i<x1; i++) {
        const k = 4*((j-ty)*width+i-tx)
        if (!pixels[k+3]) continue
        const d2 = (i+.5-x)**2+dy2
        if (d2 > outer*outer) continue
        if (!layers) layers = {outline:new Uint8ClampedArray(4*w*h),
          shadows:new Uint8ClampedArray(4*w*h), highlights:new Uint8ClampedArray(4*w*h)}
        const offset = 4*((j-y0)*w+i-x0)
        // The opaque rim covers the antialiased edge of the vector disk.
        // Preserve partial alpha at the outside silhouette exactly.
        if (d2 < interior && pixels[k+3] === 255) {
          splitLight(pixels,k,base,layers.shadows,layers.highlights,offset)
        } else {
          layers.outline[offset] = pixels[k]
          layers.outline[offset+1] = pixels[k+1]
          layers.outline[offset+2] = pixels[k+2]
          layers.outline[offset+3] = pixels[k+3]
        }
        pixels[k+3] = 0
      }
    }
    if (layers) emit(atom,{x:x0,y:y0,width:w,height:h},layers)
  }
}
