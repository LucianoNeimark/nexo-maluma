// Orthographic view of Natural Earth land. See earth-LICENSE.txt for the sample grid.
const DEG = Math.PI / 180, CENTER = 250, RADIUS = 220
const BLUE = "#0070f3", GRID = "#e6e8ef"

function project(lon, lat, view) {
  const azimuth = view?.lon ?? -37, tilt = (view?.lat ?? 6) * DEG
  const phi = lat * DEG, lambda = (lon - azimuth) * DEG
  const east = Math.cos(phi) * Math.sin(lambda)
  const north = Math.sin(phi), front = Math.cos(phi) * Math.cos(lambda)
  return [
    CENTER + RADIUS * east,
    CENTER - RADIUS * (north * Math.cos(tilt) - front * Math.sin(tilt)),
    north * Math.sin(tilt) + front * Math.cos(tilt),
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

function grid(ctx, view) {
  ctx.beginPath()
  function trace(coords) {
    let drawing = false
    for (let i = -180; i <= 180; i++) {
      const [x, y, depth] = project(...coords(i), view)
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

function paintMap(ctx, rows, view) {
  circle(ctx, CENTER, CENTER, RADIUS, "#fff")
  ctx.strokeStyle = "#dce0e8"
  ctx.lineWidth = 1
  ctx.stroke()
  ctx.save()
  ctx.clip()
  grid(ctx, view)
  for (const [row, count, ...cols] of rows) {
    for (const col of cols) {
      const [x, y, depth] = project(-37 + col * 360 / count, row * 180 / 138, view)
      if (depth <= 0) continue
      // Taper dots near the limb where the projected spacing shrinks.
      ctx.globalAlpha = .52 + .48 * depth
      circle(ctx, x, y, 1.05 * Math.min(1, Math.sqrt(1.65 * depth)), "#10131a")
    }
  }
  ctx.restore()

  if (view) return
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

// Live view uses reported cities only. No route or traffic is inferred from geography.
function paintLocations(ctx, points, progress) {
  const focus = points[0]
  const markers = points.map(p=>project(p.lon,p.lat,focus))
  for (let i = points.length - 1; i >= 0; i--) {
    const [x, y, depth] = markers[i]
    if (depth <= 0) continue
    const color = points[i].active ? BLUE : "#7a7a7a"
    if (points[i].training) {
      ctx.globalAlpha = (1-progress)*.4
      circle(ctx,x,y,9+progress*26,color)
      ctx.globalAlpha = 1
    }
    circle(ctx,x,y,12,"rgba(0,112,243,.12)")
    circle(ctx,x,y,7,"#fff")
    circle(ctx,x,y,4.5,color)
  }
  const [x, y] = markers[0]
  const label = focus.name + (focus.total>1 ? "  ×" + focus.total : "")
  ctx.save()
  ctx.font = "520 16px Geist, system-ui, sans-serif"
  ctx.textAlign = "center"
  ctx.textBaseline = "middle"
  const width = Math.min(ctx.measureText(label).width,320) + 30
  ctx.fillStyle = "#111"
  ctx.beginPath()
  ctx.roundRect(x-width/2,y-58,width,34,7)
  ctx.fill()
  ctx.fillStyle = "#fff"
  ctx.fillText(label,x,y-40,width-24)
  ctx.restore()
}

export function setupGlobe(canvas) {
  const ctx = canvas?.getContext("2d")
  if (!ctx) return
  const map = document.createElement("canvas")
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)")
  const controller = new AbortController()
  let rows, inView = false, frame, timer, painted
  let points = []

  function draw(time) {
    ctx.clearRect(0, 0, CENTER * 2, CENTER * 2)
    ctx.drawImage(map, 0, 0, CENTER * 2, CENTER * 2)
    if (points.length) {
      paintLocations(ctx, points, motion.matches ? 0 : (time % 1800) / 1800)
      if (!points.some(p=>p.training)) return
    }
    if (motion.matches) return
    if (!points.length) paths.forEach((path, i) => pulse(ctx, path, (time / (6900 + 820*i) + .31*i) % 1))
    timer = setTimeout(() => { frame = requestAnimationFrame(draw) }, 28)
  }

  function update() {
    clearTimeout(timer)
    cancelAnimationFrame(frame)
    if (!inView || document.hidden || !rows) return
    const size = Math.round(canvas.clientWidth * Math.min(window.devicePixelRatio || 1, 2))
    if (!size) return
    const center = points.length ? points[0].lon + "/" + points[0].lat : "overview"
    if (canvas.width !== size || map.width !== size || map.height !== size || painted !== center) {
      painted = center
      canvas.width = canvas.height = map.width = map.height = size
      const scale = size / (CENTER * 2)
      const base = map.getContext("2d")
      base.scale(scale, scale)
      ctx.scale(scale, scale)
      paintMap(base, rows, points[0])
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

  function locate(event) {
    points = event.detail
    update()
  }
  canvas.addEventListener("locations", locate)
  return () => {
    canvas.removeEventListener("locations", locate)
    controller.abort()
    bounds.disconnect()
    visibility.disconnect()
    motion.removeEventListener("change", update)
    document.removeEventListener("visibilitychange", update)
    clearTimeout(timer)
    cancelAnimationFrame(frame)
  }
}
