// Orthographic view of Natural Earth land. See earth-LICENSE.txt for the sample grid.
const DEG = Math.PI / 180, CENTER = 250, RADIUS = 220
const BLUE = "#0070f3", GRID = "#e1e6ef"
const overview = {lon:-37, lat:6}

function vector(lon, lat) {
  const phi = lat * DEG, lambda = lon * DEG, r = Math.cos(phi)
  return [r * Math.sin(lambda), Math.sin(phi), r * Math.cos(lambda)]
}

// Camera quaternion: face the selected meridian, then tilt to its latitude.
function orientation({lon, lat}) {
  const a = lat * DEG / 2, b = -lon * DEG / 2
  return [Math.sin(a)*Math.cos(b), Math.cos(a)*Math.sin(b),
          Math.sin(a)*Math.sin(b), Math.cos(a)*Math.cos(b)]
}

function rotation(from, to) {
  const dot = from.reduce((sum,v,i) => sum + v*to[i], 0)
  // Both signs describe the same pose. Choose the short arc across the date line.
  if (dot < 0) to = to.map(v => -v)
  const angle = Math.acos(Math.min(1, Math.abs(dot)))
  if (angle < 1e-6) return null
  const duration = 600 + 280 * angle / (Math.PI / 2)
  return {
    elapsed: 0, duration, to,
    at(t) {
      const u = t*t*(3-2*t)
      const a = Math.sin((1-u)*angle) / Math.sin(angle)
      const b = Math.sin(u*angle) / Math.sin(angle)
      return from.map((v,i) => a*v + b*to[i])
    }
  }
}

function camera([x,y,z,w]) {
  return [
    1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
    2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
    2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
  ]
}

const home = camera(orientation(overview))
function project(lon, lat, m = home) {
  const [x,y,z] = vector(lon,lat)
  return [
    CENTER + RADIUS * (m[0]*x + m[1]*y + m[2]*z),
    CENTER - RADIUS * (m[3]*x + m[4]*y + m[5]*z),
    m[6]*x + m[7]*y + m[8]*z,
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

// Convert the fixed geography once. Per frame only the camera matrix changes.
function geometry(rows) {
  const land = [], grid = []
  for (const [row, count, ...cols] of rows) {
    for (const col of cols) land.push(...vector(-37 + col * 360 / count, row * 180 / 138))
  }
  for (let lon = -180; lon < 180; lon += 20) {
    grid.push(Array.from({length:91}, (_,i)=>vector(lon,2*i-90)))
  }
  for (let lat = -75; lat <= 75; lat += 15) {
    grid.push(Array.from({length:181}, (_,i)=>vector(2*i-180,lat)))
  }
  return {land:new Float32Array(land), grid}
}

function paintMap(ctx, {land,grid}, m) {
  const light = ctx.createRadialGradient(199,170,80,CENTER,CENTER,RADIUS)
  light.addColorStop(0, "#fff")
  light.addColorStop(.78, "#fcfdff")
  light.addColorStop(1, "#edf2fa")
  circle(ctx, CENTER, CENTER, RADIUS, light)
  ctx.strokeStyle = "#d9e0eb"
  ctx.lineWidth = 1
  ctx.stroke()
  ctx.save()
  ctx.clip()
  ctx.beginPath()
  for (const line of grid) {
    let drawing = false
    for (const [x,y,z] of line) {
      if (m[6]*x + m[7]*y + m[8]*z < 0) {
        drawing = false
        continue
      }
      const u = CENTER + RADIUS * (m[0]*x + m[1]*y + m[2]*z)
      const v = CENTER - RADIUS * (m[3]*x + m[4]*y + m[5]*z)
      if (drawing) ctx.lineTo(u,v)
      else ctx.moveTo(u,v)
      drawing = true
    }
  }
  ctx.strokeStyle = GRID
  ctx.lineWidth = .72
  ctx.stroke()

  // Batch dots by depth, fading and shrinking those near the horizon.
  const bands = Array.from({length:16}, ()=>new Path2D())
  for (let i=0; i<land.length; i+=3) {
    const x = land[i], y = land[i+1], z = land[i+2]
    const depth = m[6]*x + m[7]*y + m[8]*z
    if (depth <= 0) continue
    const u = CENTER + RADIUS * (m[0]*x + m[1]*y + m[2]*z)
    const v = CENTER - RADIUS * (m[3]*x + m[4]*y + m[5]*z)
    const radius = 1.1 * Math.min(1, Math.sqrt(1.7 * depth))
    const band = bands[Math.min(15, Math.floor(depth * 16))]
    band.moveTo(u + radius,v)
    band.arc(u,v,radius,0,2*Math.PI)
  }
  ctx.fillStyle = "#101521"
  bands.forEach((band,i) => {
    ctx.globalAlpha = .5 + .5*i/15
    ctx.fill(band)
  })
  ctx.restore()
}

function illustration(ctx) {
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
function paintLocations(ctx, points, m, progress) {
  const focus = points[0]
  const markers = points.map(p=>project(p.lon,p.lat,m))
  ctx.save()
  for (let i = points.length - 1; i >= 0; i--) {
    const [x, y, depth] = markers[i]
    if (depth <= 0) continue
    const color = points[i].active ? BLUE : "#7a7a7a"
    const opacity = Math.min(1, depth * 7)
    if (points[i].training && progress != null) {
      ctx.globalAlpha = opacity * (1-progress)*.4
      circle(ctx,x,y,9+progress*26,color)
    }
    ctx.globalAlpha = opacity * .14
    circle(ctx,x,y,i ? 10 : 14,color)
    ctx.globalAlpha = opacity
    circle(ctx,x,y,i ? 5.5 : 7,"#fff")
    circle(ctx,x,y,i ? 3.5 : 5,color)
  }
  const [x, y, depth] = markers[0]
  if (depth > .82) {
    const label = focus.name + (focus.total>1 ? "  ×" + focus.total : "")
    ctx.globalAlpha = Math.min(1, (depth-.82)/.15)
    ctx.font = "520 16px Geist, system-ui, sans-serif"
    ctx.textAlign = "center"
    ctx.textBaseline = "middle"
    const width = Math.min(ctx.measureText(label).width,320) + 30
    const anchor = Math.max(width/2+5,Math.min(CENTER*2-width/2-5,x))
    ctx.fillStyle = "#111"
    ctx.beginPath()
    ctx.roundRect(anchor-width/2,y-58,width,34,7)
    ctx.fill()
    ctx.fillStyle = "#fff"
    ctx.fillText(label,anchor,y-40,width-24)
  }
  ctx.restore()
}

export function setupGlobe(canvas) {
  const ctx = canvas?.getContext("2d")
  if (!ctx) return
  const map = document.createElement("canvas")
  const base = map.getContext("2d")
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)")
  const controller = new AbortController()
  let earth, inView = false, frame, timer, previous, cached = false
  let points = [], target = overview, pose = orientation(overview), turn

  function draw(time) {
    if (turn) {
      turn.elapsed += Math.max(0, time - (previous ?? time))
      if (motion.matches || turn.elapsed >= turn.duration) {
        pose = turn.to
        turn = null
      } else {
        pose = turn.at(turn.elapsed/turn.duration)
      }
    }
    previous = time
    const m = camera(pose)
    ctx.clearRect(0, 0, CENTER * 2, CENTER * 2)
    if (turn) {
      paintMap(ctx,earth,m)
    } else {
      if (!cached) {
        base.clearRect(0, 0, CENTER * 2, CENTER * 2)
        paintMap(base,earth,m)
        if (!points.length) illustration(base)
        cached = true
      }
      ctx.drawImage(map, 0, 0, CENTER * 2, CENTER * 2)
    }
    if (points.length) {
      paintLocations(ctx, points, m, motion.matches ? null : (time % 1800) / 1800)
    } else if (!turn && !motion.matches) {
      paths.forEach((path, i) => pulse(ctx, path, (time / (6900 + 820*i) + .31*i) % 1))
    }
    // Full frame rate only during a turn. Idle cities need no animation.
    if (turn) frame = requestAnimationFrame(draw)
    else if (!motion.matches && (!points.length || points.some(p=>p.training))) {
      timer = setTimeout(() => { frame = requestAnimationFrame(draw) }, 28)
    }
  }

  function pause() {
    clearTimeout(timer)
    cancelAnimationFrame(frame)
    previous = undefined
  }

  function update() {
    pause()
    if (!inView || document.hidden || !earth) return
    const size = Math.round(canvas.clientWidth * Math.min(window.devicePixelRatio || 1, 3))
    if (!size) return
    if (canvas.width !== size || map.width !== size || map.height !== size) {
      canvas.width = canvas.height = map.width = map.height = size
      const scale = size / (CENTER * 2)
      base.scale(scale, scale)
      ctx.scale(scale, scale)
      cached = false
    }
    draw(performance.now())
  }

  function locate(event) {
    points = event.detail
    const next = points[0] || overview
    if (next.lon !== target.lon || next.lat !== target.lat ||
        (next === overview) !== (target === overview)) {
      target = next
      turn = rotation(pose, orientation(next))
      cached = false
    }
    update()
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
  canvas.addEventListener("locations", locate)
  fetch(new URL("./earth-dots.json", import.meta.url), {signal:controller.signal})
    .then(response => {
      if (!response.ok) throw Error("Couldn’t load the map.")
      return response.json()
    })
    .then(data => { earth = geometry(data); update() })
    .catch(error => { if (!controller.signal.aborted) console.warn(error.message) })

  return () => {
    canvas.removeEventListener("locations", locate)
    controller.abort()
    bounds.disconnect()
    visibility.disconnect()
    motion.removeEventListener("change", update)
    document.removeEventListener("visibilitychange", update)
    pause()
  }
}
