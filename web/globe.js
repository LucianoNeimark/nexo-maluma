// Orthographic view of Natural Earth land. See earth-LICENSE.txt for the sample grid.
const DEG = Math.PI / 180, TILT = 6 * DEG, CENTER = 250, RADIUS = 220
const BLUE = "#0070f3", GRID = "#e6e8ef"

function project(lon, lat) {
  const phi = lat * DEG, lambda = (lon + 37) * DEG
  const east = Math.cos(phi) * Math.sin(lambda)
  const north = Math.sin(phi), front = Math.cos(phi) * Math.cos(lambda)
  return [
    CENTER + RADIUS * east,
    CENTER - RADIUS * (north * Math.cos(TILT) - front * Math.sin(TILT)),
    north * Math.sin(TILT) + front * Math.cos(TILT),
  ]
}

const buenosAires = project(-58.382, -34.604), sanFrancisco = project(-122.419, 37.775)
const lisbon = project(-9.139, 38.722), lagos = project(3.379, 6.524)
const paths = [
  [sanFrancisco, [132, -7], [269, -15], lisbon],
  [buenosAires, [38, 363], [0, 208], sanFrancisco],
  [lisbon, [222, 170], [157, 285], buenosAires],
  [buenosAires, [274, 397], [364, 329], lagos],
]

function circle(ctx, x, y, radius, color) {
  ctx.beginPath()
  ctx.arc(x, y, radius, 0, 2 * Math.PI)
  ctx.fillStyle = color
  ctx.fill()
}

function grid(ctx) {
  ctx.beginPath()
  function trace(coords) {
    let drawing = false
    for (let i = -180; i <= 180; i++) {
      const [x, y, depth] = project(...coords(i))
      if (depth >= 0) {
        if (drawing) ctx.lineTo(x, y)
        else ctx.moveTo(x, y)
      }
      drawing = depth >= 0
    }
  }
  for (let lon = -180; lon < 180; lon += 20) trace(i => [lon, i / 2])
  for (let lat = -75; lat <= 75; lat += 15) trace(i => [i - 37, lat])
  ctx.strokeStyle = GRID
  ctx.lineWidth = .75
  ctx.stroke()
}

function paintMap(ctx, rows) {
  circle(ctx, CENTER, CENTER, RADIUS, "#fff")
  ctx.strokeStyle = "#dce0e8"
  ctx.lineWidth = 1
  ctx.stroke()
  ctx.save()
  ctx.clip()
  grid(ctx)
  for (const [row, count, ...cols] of rows) {
    for (const col of cols) {
      const [x, y, depth] = project(-37 + col * 360 / count, row * 180 / 138)
      // Taper dots near the limb where the projected spacing shrinks.
      ctx.globalAlpha = .52 + .48 * depth
      circle(ctx, x, y, 1.05 * Math.min(1, Math.sqrt(1.65 * depth)), "#10131a")
    }
  }
  ctx.restore()

  for (const [a, b, c, d] of paths) {
    ctx.beginPath()
    ctx.moveTo(a[0], a[1])
    ctx.bezierCurveTo(...b, ...c, d[0], d[1])
    ctx.lineWidth = 3.5
    ctx.strokeStyle = "rgba(255,255,255,.85)"
    ctx.stroke()
    ctx.lineWidth = 1.15
    ctx.strokeStyle = BLUE
    ctx.stroke()
  }
  for (const [x, y] of [buenosAires, sanFrancisco, lisbon, lagos]) {
    circle(ctx, x, y, 11, "rgba(0,112,243,.09)")
    circle(ctx, x, y, 7.5, "rgba(0,112,243,.14)")
    circle(ctx, x, y, 5.3, "#fff")
    circle(ctx, x, y, 3.8, BLUE)
  }
}

function pulse(ctx, [a, b, c, d], t) {
  const u = 1 - t
  const pos = i => u*u*u*a[i] + 3*u*u*t*b[i] + 3*u*t*t*c[i] + t*t*t*d[i]
  const x = pos(0), y = pos(1)
  const light = ctx.createRadialGradient(x, y, 0, x, y, 10)
  light.addColorStop(0, "rgba(0,112,243,.55)")
  light.addColorStop(1, "rgba(0,112,243,0)")
  circle(ctx, x, y, 10, light)
  circle(ctx, x, y, 2.8, BLUE)
  circle(ctx, x, y, 1.2, "#fff")
}

export function setupGlobe(canvas) {
  const ctx = canvas?.getContext("2d")
  if (!ctx) return
  const map = document.createElement("canvas")
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)")
  const controller = new AbortController()
  let rows, inView = false, frame, timer

  function draw(time) {
    ctx.clearRect(0, 0, CENTER * 2, CENTER * 2)
    ctx.drawImage(map, 0, 0, CENTER * 2, CENTER * 2)
    if (motion.matches) return
    paths.forEach((path, i) => pulse(ctx, path, (time / (6900 + 820*i) + .31*i) % 1))
    timer = setTimeout(() => { frame = requestAnimationFrame(draw) }, 28)
  }

  function update() {
    clearTimeout(timer)
    cancelAnimationFrame(frame)
    if (!inView || document.hidden || !rows) return
    const size = Math.round(canvas.clientWidth * Math.min(window.devicePixelRatio || 1, 2))
    if (!size) return
    if (canvas.width !== size || map.width !== size || map.height !== size) {
      canvas.width = canvas.height = map.width = map.height = size
      const scale = size / (CENTER * 2)
      const base = map.getContext("2d")
      base.scale(scale, scale)
      ctx.scale(scale, scale)
      paintMap(base, rows)
    }
    draw(performance.now())
  }

  const bounds = new ResizeObserver(update)
  const visibility = new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting
    update()
  })
  bounds.observe(canvas)
  visibility.observe(canvas)
  document.addEventListener("visibilitychange", update)
  motion.addEventListener("change", update)
  fetch(new URL("./earth-dots.json", import.meta.url), {signal:controller.signal})
    .then(response => {
      if (!response.ok) throw Error("No se pudo cargar el mapa.")
      return response.json()
    })
    .then(data => { rows = data; update() })
    .catch(error => { if (!controller.signal.aborted) console.warn(error.message) })

  return () => {
    controller.abort()
    bounds.disconnect()
    visibility.disconnect()
    motion.removeEventListener("change", update)
    document.removeEventListener("visibilitychange", update)
    clearTimeout(timer)
    cancelAnimationFrame(frame)
  }
}
