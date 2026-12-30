// Instanced spheres, split cylinders, and depth-sorted translucent interfaces.
import {instanceBuffers, surfaceBuffers} from "./scene.mjs"

export function createRenderer(graph, unavailable) {
  const gl = graph.getContext("webgl2", {alpha: true, antialias: true, powerPreference:"high-performance"})
  if (!gl) throw new Error(unavailable)
  const common = `
  uniform mat3 camera;
  uniform vec3 origin;
  uniform vec2 scale;
  uniform vec2 pan;
  uniform float clipRange;
  vec4 project(vec3 p){
    vec3 v=camera*(p-origin);
    return vec4((v.xy+pan)*scale,-v.z/clipRange,1.);
  }
  `
  function program(vertex, fragment) {
    const p = gl.createProgram()
    for (const [stage, src] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(stage)
      gl.shaderSource(shader, "#version 300 es\nprecision highp float;\n" + src)
      gl.compileShader(shader)
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
      gl.attachShader(p, shader);
      gl.deleteShader(shader)
    }
    gl.linkProgram(p)
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p))
    const u = {}
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(p, i).name
      u[name] = gl.getUniformLocation(p, name)
    }
    return {
      p, u
    }
  }
  const moleculeVertex = common + `
  layout(location=0) in vec3 point;
  layout(location=1) in vec3 normal;
  layout(location=2) in vec3 center;
  layout(location=3) in vec3 col0;
  layout(location=4) in vec3 col1;
  layout(location=5) in vec3 col2;
  layout(location=6) in vec3 color;
  layout(location=7) in vec2 traits;
  layout(location=8) in vec3 neighborA;
  layout(location=9) in vec3 neighborB;
  uniform float outline;
  out float occlusion;
  out vec3 n;
  out vec3 base;
  out float depth;
  out vec2 material;
  void main(){
    #ifdef SPHERE
    // Orthographic projection: a camera-facing quad bounds the entire sphere.
    gl_Position=project(center);
    gl_Position.xy+=point.xy*col0.x*scale;
    n=vec3(point.xy,col0.x);
    occlusion=0.;
    depth=(camera*(center-origin)).z;
    #else
    mat3 basis=mat3(col0,col1,col2);
    vec3 xyz=center+basis*point;
    #ifndef FLAT_BOND
    vec3 normalWorld=normalize(basis*normal);
    // Occlude the regions facing bonded neighbours, independently of the eye.
    occlusion=max(dot(normalWorld,neighborA),dot(normalWorld,neighborB));
    xyz+=outline*normalWorld;
    n=camera*normalWorld;
    #endif
    gl_Position=project(xyz);
    depth=(camera*(mix(xyz,center,traits.y)-origin)).z;
    #endif
    base=color;
    material=traits;
  }
  `
  const moleculeFragment = `
  uniform float pixelRatio;
  uniform float clipRange;
  in vec3 n;
  in vec3 base;
  in float depth;
  in vec2 material;
  in float occlusion;
  uniform float outline;
  uniform float fade;
  uniform float depthRange;
  uniform vec2 fadeRange;
  uniform float brightness;
  out vec4 pixel;
  void main(){
    #ifdef SPHERE
    float z2=1.-dot(n.xy,n.xy);
    float edge=max(.001,fwidth(z2)*pixelRatio);
    if(z2<0.) discard;
    gl_FragDepth=gl_FragCoord.z-sqrt(z2)*n.z/(2.*clipRange);
    // A thin ink edge keeps white atoms legible without a lighting pass.
    vec3 ink=mix(vec3(.09,.10,.13),base*.3,.38);
    vec3 rgb=mix(ink,base*brightness,smoothstep(.0,1.1*edge,z2));
    #elif defined(FLAT_BOND)
    vec3 rgb=base*.79*brightness;
    #else
    vec3 N=normalize(n);
    vec3 L=normalize(vec3(-.42,.69,.68));
    float light=dot(N,L);
    float side=smoothstep(-.55,.68,light);
    float lit=smoothstep(.09,.22,light);
    float bright=smoothstep(.61,.72,light);
    float rim=smoothstep(.04,.37,N.z);
    float shade=.45+.31*side+.155*lit+.079*bright;
    float contact=smoothstep(.67,.985,occlusion)*material.y;
    float glint=dot(N,normalize(L+vec3(0,0,1)));
    float gloss=.115*pow(max(glint,0.),22.)+.145*smoothstep(.965,.990,glint);
    vec3 rgb=base*shade*(.81+.19*rim)*(1.-.35*contact);
    rgb=brightness*(rgb+vec3(.025,.026,.041)+vec3(.042*bright))+vec3(gloss);
    if(outline>0.)rgb=mix(vec3(.085,.078,.105),base*.29,.34);
    #endif
    float fog=fade*(1.-smoothstep(fadeRange.x,fadeRange.y,depth/depthRange));
    if(material.x>=0.) fog=1.-material.x;
    rgb=mix(rgb,vec3(1),fog);
    pixel=vec4(rgb,1.);
  }`
  const molecule = program(moleculeVertex,moleculeFragment)
  let ballShader, flatBond, quad
  const interfaceProgram = program(
      common + `
  layout(location=0) in vec3 point;
  layout(location=1) in vec3 normal;
  out vec3 n;
  out vec3 localNormal;
  out float depth;
  void main(){
    gl_Position=project(point);
    n=camera*normal;
    localNormal=normal;
    depth=(camera*(point-origin)).z;
  }
  `,
      `
  in vec3 n;
  in vec3 localNormal;
  in float depth;
  uniform float fade;
  uniform float depthRange;
  uniform vec2 fadeRange;
  uniform float opacity;
  out vec4 pixel;
  void main(){
    vec3 N=normalize(n);
    vec3 W=normalize(localNormal);
    float diffuse=dot(W, normalize(vec3(.45,-.71,.57)));
    float luminance=smoothstep(.30,.84,diffuse);
    vec3 top=mix(vec3(.18,.188,.52),vec3(.611,.615,.899),luminance);
    vec3 lower=mix(vec3(.18,.18,.30),vec3(.43,.44,.68),luminance);
    float facing=smoothstep(-.035,.035,N.z);
    vec3 rgb=mix(lower,top,facing);
    float fog=fade*(1.-smoothstep(fadeRange.x,fadeRange.y,depth/depthRange));
    float softness=smoothstep(.01,.26,abs(N.z));
    rgb=mix(rgb,vec3(.99,.99,1.),fog*.49);
    pixel=vec4(rgb,opacity*(1.-.32*fog)*(.94+.06*softness));
  }`)
  function gpuBuffer(type, values) {
    const buffer = gl.createBuffer()
    gl.bindBuffer(type, buffer)
    gl.bufferData(type, values, gl.STATIC_DRAW)
    return buffer
  }
  function attribute(slot, size, stride, offset, divisor = 0) {
    gl.enableVertexAttribArray(slot)
    gl.vertexAttribPointer(slot, size, gl.FLOAT, false, 4 * stride, 4 * offset)
    gl.vertexAttribDivisor(slot, divisor)
  }
  function createPrimitive(sphere, large = false, billboard = false) {
    const vertices = [], indices = [], m = sphere ? (large ? 14 : 32) : (large ? 10 : 22),
          n = sphere ? (large ? 9 : 20) : 1
    if (billboard) {
      for (const y of [-1,1]) for (const x of [-1,1]) vertices.push(x,y,0, 0,0,1)
      indices.push(0,1,2, 2,1,3)
    } else for (let i = 0; i <= n; i++) {
      const angle = Math.PI * (i / n - .5)
      for (let j = 0; j < m; j++) {
        const u = 2 * Math.PI * j / m, x = Math.cos(u), y = Math.sin(u)
        if (sphere) {
          const p = [x * Math.cos(angle), y * Math.cos(angle), Math.sin(angle)]
          vertices.push(...p, ...p)
        }
        else vertices.push(x, y, i / n, x, y, 0)
        if (i < n) {
          const a = i * m + j, b = i * m + (j + 1) % m
          indices.push(a, b, b + m, a, b + m, a + m)
        }
      }
    }
    const vao = gl.createVertexArray()
    gl.bindVertexArray(vao)
    gpuBuffer(gl.ARRAY_BUFFER, new Float32Array(vertices))
    attribute(0, 3, 6, 0);
    attribute(1, 3, 6, 3)
    gpuBuffer(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices))
    const instances = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, instances)
    for (let i = 0; i < 5; i++) attribute(i + 2, 3, 23, i * 3, 1)
    attribute(7, 2, 23, 15, 1)
    attribute(8, 3, 23, 17, 1);
    attribute(9, 3, 23, 20, 1)
    gl.bindVertexArray(null)
    return {
      vao, instances, count: indices.length, length: 0
    }
  }
  const detail = [createPrimitive(false), createPrimitive(true)]
  let coarse = null, spheres, rods
  let ordinary = 0
  function setAtoms(scene, selected) {
    // Keep all instances. A coarser mesh during motion reduces triangle cost.
    const large = scene.points.length > 10000 || (scene.smoothPlayback && scene.points.length >= 512)
    if (large && !coarse) coarse = [createPrimitive(false, true), createPrimitive(true, true)];
    [rods, spheres] = large ? coarse : detail
    if (scene.smoothPlayback) {
      if (!quad) {
        const prefix = "#define SPHERE\n"
        ballShader = program(prefix+moleculeVertex, prefix+moleculeFragment)
        const flat = "#define FLAT_BOND\n"
        flatBond = program(flat+moleculeVertex, flat+moleculeFragment)
        quad = createPrimitive(true, false, true)
      }
      spheres = quad
    }
    const highlights = new Set(selected)
    for (const index of scene.dynamic ?? []) highlights.add(index)
    const buffers = instanceBuffers(scene, highlights)
    upload(spheres, buffers.balls)
    upload(rods, buffers.rods)
    ordinary = buffers.ordinary
  }
  function upload(primitive, values) {
    gl.bindBuffer(gl.ARRAY_BUFFER, primitive.instances)
    gl.bufferData(gl.ARRAY_BUFFER, values, gl.DYNAMIC_DRAW)
    primitive.length = values.length / 23
  }
  const sheet = gl.createVertexArray()
  gl.bindVertexArray(sheet)
  const sheetVbo = gl.createBuffer()
  gl.bindBuffer(gl.ARRAY_BUFFER, sheetVbo)
  attribute(0, 3, 6, 0);
  attribute(1, 3, 6, 3)
  const sheetEbo = gl.createBuffer()
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, sheetEbo)
  gl.bindVertexArray(null)
  let meshSize = 0, orderKey = "", faces, centers, sorted, depths
  function setSurface(trace) {
    meshSize = 0
    orderKey = ""
    if (!trace) return
    const {points: vertices, indices} = surfaceBuffers(trace)
    faces = indices
    centers = new Float32Array(faces.length)
    sorted = new Uint32Array(faces.length)
    depths = new Float32Array(faces.length / 3)
    for (let i = 0; i < faces.length; i += 3) {
      for (let c = 0; c < 3; c++)
        centers[i + c] = (vertices[faces[i] * 6 + c] + vertices[faces[i + 1] * 6 + c] +
                          vertices[faces[i + 2] * 6 + c]) /
            3
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, sheetVbo)
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW)
    meshSize = faces.length
  }
  // Bins run from the back of the slab toward the eye. Sort only on camera rotation.
  function sortFaces(eye) {
    const token = eye.join()
    if (token === orderKey) return
    const bins = new Uint32Array(4096)
    let lo = Infinity, hi = -Infinity
    for (let i = 0; i < depths.length; i++) {
      const j = i * 3
      depths[i] = centers[j] * eye[0] + centers[j + 1] * eye[1] + centers[j + 2] * eye[2]
      lo = Math.min(lo, depths[i]);
      hi = Math.max(hi, depths[i])
    }
    const gain = (bins.length - 1) / Math.max(hi - lo, 1e-7)
    for (let i = 0; i < depths.length; i++) {
      depths[i] = Math.floor((depths[i] - lo) * gain)
      bins[depths[i]]++
    }
    let offset = 0
    for (let i = 0; i < bins.length; i++) {
      const n = bins[i];
      bins[i] = offset;
      offset += n * 3
    }
    for (let i = 0; i < depths.length; i++) {
      const dst = bins[depths[i]], src = i * 3
      sorted[dst] = faces[src];
      sorted[dst + 1] = faces[src + 1];
      sorted[dst + 2] = faces[src + 2]
      bins[depths[i]] += 3
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, sheetEbo)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, sorted, gl.DYNAMIC_DRAW)
    orderKey = token
  }
  function draw(camera, scene, cssWidth, transparent = false, interacting = false, capture = null) {
    function bind(shader) {
      const u = shader.u
      gl.useProgram(shader.p)
      gl.uniformMatrix3fv(u.camera, false, camera.matrix)
      gl.uniform3fv(u.origin, camera.origin)
      gl.uniform2f(u.scale, 2 / camera.width, 2 / camera.height)
      gl.uniform2fv(u.pan, camera.pan)
      gl.uniform1f(u.fade, camera.fade)
      gl.uniform2fv(u.fadeRange, shader === interfaceProgram ? scene.surfaceRange : scene.atomRange)
      gl.uniform1f(u.depthRange, camera.depthRange)
      gl.uniform1f(u.clipRange, camera.clip)
    }
    gl.viewport(0, 0, graph.width, graph.height)
    if (transparent) gl.clearColor(0, 0, 0, 0);
    else gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS)
    const solid = scene.smoothPlayback ? flatBond : molecule
    bind(solid)
    gl.uniform1f(solid.u.brightness, scene.brightness)
    gl.enable(gl.CULL_FACE)
    // Expanded back faces leave a fine ink contour around the lit geometry.
    function drawGeometry(geometry, contour) {
      if (!geometry.length) return
      if (geometry === quad) {
        bind(ballShader)
        gl.uniform1f(ballShader.u.brightness, scene.brightness)
        gl.uniform1f(ballShader.u.pixelRatio, graph.width/cssWidth)
      }
      gl.cullFace(contour ? gl.FRONT : gl.BACK)
      const thickness = (geometry === rods ? .64 : .94) * Math.min(1, 22 / (camera.fullHeight ?? camera.height))
      if (!scene.smoothPlayback) gl.uniform1f(molecule.u.outline, contour ? thickness * camera.width / cssWidth : 0)
      gl.bindVertexArray(geometry.vao)
      const count = geometry === rods && (contour || interacting) ? ordinary : geometry.length
      gl.drawElementsInstanced(gl.TRIANGLES, geometry.count, gl.UNSIGNED_SHORT, 0, count)
    }
    if (capture) {
      // Hybrid SVG: isolate each layer without discarding earlier depth.
      // Only the visible parts of bonds and translucent faces survive.
      for (const geometry of [spheres, rods]) {
        if (!geometry.length) continue
        drawGeometry(geometry, true)
        drawGeometry(geometry, false)
        capture(geometry === spheres ? "atoms" : "bonds")
        gl.clear(gl.COLOR_BUFFER_BIT)
      }
    } else {
      for (const contour of [true, false]) {
        if ((interacting || scene.smoothPlayback) && contour) continue
        drawGeometry(rods, contour)
        drawGeometry(spheres, contour)
      }
    }
    gl.disable(gl.CULL_FACE)
    if (meshSize && !interacting) {
      bind(interfaceProgram)
      gl.uniform1f(interfaceProgram.u.opacity, scene.surface.opacity)
      gl.bindVertexArray(sheet)
      sortFaces(camera.eye)
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
      gl.depthMask(false)
      gl.drawElements(gl.TRIANGLES, meshSize, gl.UNSIGNED_INT, 0)
      gl.depthMask(true);
      gl.disable(gl.BLEND)
      if (capture) capture("surface")
    }
    gl.bindVertexArray(null)
  }
  const debug = gl.getExtension("WEBGL_debug_renderer_info")
  const device = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : ""
  const software = /swiftshader|llvmpipe|softpipe|software rasterizer|basic render driver/i.test(device)
  return {
    device, software, draw, setAtoms, setSurface
  }
}
