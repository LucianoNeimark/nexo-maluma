import {copyMessage} from "./contribute.js"
import {showNetwork} from "./swarm.js"

const LOCAL = "http://127.0.0.1:18967"
const STORAGE = "nexo.link.v1"
const encoder = new TextEncoder(), decoder = new TextDecoder()
const $ = selector=>document.querySelector(selector)
const headers = {"Content-Type":"application/octet-stream","X-Nexo-Bridge":"1"}
const join = (...bytes)=> {
  const data = new Uint8Array(bytes.reduce((n,b)=>n+b.byteLength,0))
  let offset=0
  for(const part of bytes) { data.set(new Uint8Array(part),offset); offset+=part.byteLength }
  return data
}
const signal = ms=>AbortSignal.timeout(ms)

function endpoint(slug) {
  if(slug==="") return LOCAL
  if(!/^[a-z0-9-]{1,63}$/.test(slug)) throw Error("Código inválido.")
  return "https://"+slug+".trycloudflare.com"
}
async function openSession(slug,code) {
  if(!/^[A-Za-z0-9_-]{64}$/.test(code)) throw Error("Código inválido.")
  const bytes = Uint8Array.from(atob(code.replace(/-/g,"+").replace(/_/g,"/")),c=>c.charCodeAt(0))
  const id = bytes.slice(0,16)
  const key = await crypto.subtle.importKey("raw",bytes.slice(16),"AES-GCM",false,["encrypt","decrypt"])
  const origin = endpoint(slug)
  return async(path,init={})=>{
    const message = {at:Math.floor(Date.now()/1000),method:init.method || "GET",path,body:init.body || ""}
    const iv = crypto.getRandomValues(new Uint8Array(12))
    const header = join(id,iv)
    const additionalData = join(encoder.encode("Nexo/request/"),id)
    const box = await crypto.subtle.encrypt({name:"AES-GCM",iv,additionalData},key,encoder.encode(JSON.stringify(message)))
    const response = await fetch(origin+"/rpc",{method:"POST",headers,body:join(header,box),
      credentials:"omit",redirect:"error",cache:"no-store",signal:init.signal || signal(125000)})
    if(!response.ok) {
      if(response.status === 401 && path!=="/claim") {
        sessionStorage.removeItem(STORAGE)
        if(document.body.classList.contains("linked")) location.reload()
      }
      throw Error("Falló el enlace.")
    }
    const packet = new Uint8Array(await response.arrayBuffer())
    const plain = new Uint8Array(await crypto.subtle.decrypt({
      name:"AES-GCM",iv:packet.slice(0,12),additionalData:join(encoder.encode("Nexo/response/"),header)
    },key,packet.slice(12)))
    const split = plain.indexOf(10)
    const meta = decoder.decode(plain.slice(0,split))
    const status = meta.slice(0,3), mime = meta.slice(4)
    return new Response(plain.slice(split+1),{status:Number(status),
      headers:{"content-type":mime,"cache-control":"no-store"}})
  }
}

const gate = document.createElement("section")
gate.id = "pair-mac"
gate.lang = "es-AR"
gate.innerHTML = `
  <div class="pair-top">
    <a class="brand" href="/"><img src="/logo.svg" alt="" width="30" height="30">Nexo</a>
    <div class="top-links">
      <button id="pair-contribute" data-contribute type="button" aria-label="Aportar sin VPN">Aportar<span>&nbsp;sin VPN</span></button>
      <a id="pair-team" href="/equipo/">Panel del equipo <span aria-hidden="true">↗</span></a>
    </div>
  </div>
  <div class="pair-shell">
    <div class="pair-copy">
      <div id="pair-menu">
        <h1>Entrená IA <span>en equipo.</span></h1>
        <p class="pair-idea">Conectá tu Mac con la de un amigo. Nexo reparte el entrenamiento según la capacidad y la conexión de cada una.</p>
        <div class="swarm-actions">
          <a href="/descargar/mac">Descargar para Mac <svg aria-hidden="true" width="18" height="18" viewBox="0 0 20 20"><path d="M10 2v11m-4-4 4 4 4-4M3 13v4h14v-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></a>
          <button type="button" id="swarm-invite">Copiar invitación <svg aria-hidden="true" width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round"><rect x="7" y="7" width="10" height="11" rx="2"/><path d="M4.5 13H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h7a2 2 0 0 1 2 2v.5"/></svg></button>
        </div>
        <p class="mac-delivery">Nexo-Mac.zip · @@MAC_SIZE@@ MB <span>·</span> <span>Apple Silicon · macOS 14+</span></p>
        <div id="swarm-copied" role="status"></div>
        <nav class="swarm-guides" aria-label="Guías de Nexo">
          <a href="/unirse/">Cómo sumarme</a>
          <a href="/coordinar/">Coordinar un equipo</a>
        </nav>
        <section id="swarm-network" aria-label="Cómo entrenar por capas con un amigo">
          <div id="swarm-diagram" aria-hidden="true"></div>
          <ol class="node-legend" role="list">
            <li>
              <h2><span>01</span> Preparen las Macs</h2>
              <p>Un solo ZIP para coordinar o sumarte. Descompriman <b>Nexo-Mac.zip</b> y conecten ambas Macs a <a href="https://tailscale.com/download/mac" target="_blank" rel="noopener noreferrer">Tailscale</a>.</p>
            </li>
            <li>
              <h2><span>02</span> Creá la sesión</h2>
              <p>Compartí tu Mac en <a href="https://login.tailscale.com/admin/machines" target="_blank" rel="noopener noreferrer">Machines → Share</a>. Abrí <code>Coordinar.command</code> y dejá abierta la Terminal con el código.</p>
            </li>
            <li>
              <h2><span>03</span> Invitá a tu amigo</h2>
              <p>Pasale el enlace y el código por privado. Tu amigo acepta el enlace, abre <b>Nexo.app</b>, pega el código y elige <b>Aportar</b>.</p>
            </li>
          </ol>
          <p class="swarm-follow">Dejen las dos Macs despiertas. <a href="/sesion/">Ver sesión en vivo <span aria-hidden="true">→</span></a></p>
        </section>
      </div>
      <section id="pair-help" aria-labelledby="start-heading" hidden>
        <a class="setup-link" href="#inicio">← Volver</a>
        <h1 id="start-heading" tabindex="-1">Entrená en esta Mac</h1>
        <p>Enseñale a Qwen a clasificar mensajes de clientes. Empezá con una Mac o <a class="pair-guide" href="/coordinar/">coordiná una sesión con tu equipo</a>.</p>
        <ol class="nexo-steps">
          <li><b>Prepará tu Mac</b><p>Necesitás Apple Silicon, Python 3.12 y la carpeta del proyecto Nexo.</p>
            <button type="button" id="request-project" class="subtle">Copiar pedido de acceso al proyecto</button>
            <div class="copy-notice" id="project-status" role="status"></div>
          </li>
          <li><b>Abrí el coordinador</b><p>En <code>examples/product/cloud</code>, hacé doble clic en <strong>Abrir Nexo Web.command</strong> y dejá la ventana abierta. La primera vez se descarga el modelo.</p></li>
          <li><b>Conectá y entrená</b><p>Permití el acceso a la red local si el navegador lo pide. Elegí <strong>Entrenar</strong>, importá tus datos y confirmá las rondas. Al final, elegí <strong>Probar modelo</strong>.</p></li>
        </ol>
        <button type="button" class="primary" id="retry-local">Ya abrí Nexo · Conectar mi Mac →</button>
      </section>
      <p id="pair-status" role="status"></p>
    </div>
  </div>
  <div class="pair-foot">
    <span>App con firma local, sin notarización de Apple.</span>
    <div class="pair-utilities">
      <button id="pair-local" type="button">Panel local</button>
      <details id="pair-other"><summary>Vincular pantalla</summary>
        <form>
          <p>Usá el código de un solo uso que generaste en Dispositivos del panel local.</p>
          <label for="pair-code">Código del panel</label>
          <input type="password" id="pair-code" autocomplete="off" spellcheck="false" required>
          <button class="primary" type="submit">Vincular pantalla</button>
          <div id="screen-status" role="status"></div>
        </form>
      </details>
    </div>
  </div>`
document.body.append(gate)
showNetwork($("#swarm-diagram"))
// Only fixed, public links are shareable. Never copy the current page URL.
copyMessage($("#swarm-invite"), $("#swarm-copied"),
  "¿Te sumás a entrenar conmigo en Nexo? Descargá el ZIP para Mac desde " +
  new URL("/descargar/mac", location.origin).href +
  " y descomprimilo. Te paso por privado el acceso de Tailscale y el código. " +
  "Abrí Nexo.app, pegá el código y elegí Aportar. Guía paso a paso en " +
  new URL("/unirse/", location.origin).href)
let connecting = false
copyMessage($("#request-project"), $("#project-status"),
  "Quiero entrenar mi primer modelo en Nexo. ¿Me compartís por privado la carpeta del proyecto con Abrir Nexo Web.command y las instrucciones para preparar mi Mac?")
function firstVisit() {
  const guided = location.hash==="#entrenar"
  $("#pair-menu").hidden=guided
  $("#pair-help").hidden=!guided
  $("#pair-other").open=false
  if (!connecting) $("#pair-status").textContent=""
  if (guided) $("#start-heading").focus({preventScroll:true})
  window.scrollTo(0,0)
}
window.addEventListener("hashchange",firstVisit)
firstVisit()

function controls(slug, rpc) {
  const button = document.createElement("button")
  button.id = "device-link"
  button.textContent = "Dispositivos"
  button.title = "Administrar conexión"
  const teamLink = document.createElement("a")
  teamLink.href="/equipo/"
  teamLink.id="agent-link"
  teamLink.textContent="Equipo"
  $(".topright").prepend(teamLink,button)
  const box = document.createElement("dialog")
  box.lang = "es-AR"
  box.id = "pair-controls"
  box.innerHTML = `<form method="dialog"><button aria-label="Cerrar">×</button></form>
    <h2>Dispositivos</h2>
    <p id="session-desc"></p>
    <section id="allow-share">
      <h3>Vincular otro dispositivo</h3>
      <p>Al generar el código, abrís un túnel temporal de Cloudflare para mensajes cifrados. Quien lo use podrá entrenar, probar y descargar resultados durante una hora. Usalo solo en un dispositivo de confianza.</p>
      <button id="pair-create" class="primary">Generar código privado</button>
      <div id="pair-issued" hidden>
        <p>Abrí esta misma web en el otro dispositivo y pegá el código en tres minutos. No lo publiques.</p>
        <input id="device-code" aria-label="Código privado" readonly type="password">
        <button id="pair-copy" class="btn">Copiar código</button>
      </div>
      <button id="pair-revoke" class="btn">Cerrar accesos remotos</button>
    </section>
    <p id="device-status" role="status"></p>
    <button id="pair-disconnect" class="btn">Desvincular esta pestaña</button>`
  document.body.append(box)
  $("#session-desc").textContent = slug ? "Sesión cifrada de hasta una hora." :
    "Sesión local de hasta ocho horas. Desvincular la Mac cierra los accesos remotos."
  $("#allow-share").hidden = !!slug
  button.onclick=()=>box.showModal()
  function clear() {
    $("#device-code").type="password"
    $("#device-code").value=""
    $("#pair-issued").hidden=true
  }
  box.onclose=()=>{ clear(); $("#device-status").textContent="" }
  let expire
  $("#pair-create").onclick=async()=>{
    const start = $("#pair-create")
    const status = $("#device-status")
    start.disabled = true
    status.textContent="Preparando enlace…"
    clear()
    try {
      const res = await rpc("/invite",{method:"POST",body:'{"consent":true}',signal:signal(40000)})
      if(!res.ok) throw Error()
      const {code} = await res.json()
      if(!box.open) return
      status.textContent=""
      $("#device-code").value=code
      $("#pair-issued").hidden=false
      clearTimeout(expire)
      expire=setTimeout(clear,180000)
    } catch { status.textContent="No se abrió el enlace. Comprobá que cloudflared esté instalado en la Mac." }
    finally { start.disabled=false }
  }
  $("#pair-copy").onclick=async()=>{
    try {
      await navigator.clipboard.writeText($("#device-code").value)
      $("#device-status").textContent="Código copiado."
    } catch {
      $("#device-code").type="text"
      $("#device-code").select()
      $("#device-status").textContent="Copiá el texto seleccionado."
    }
  }
  $("#pair-revoke").onclick=async()=>{
    clear()
    try {
      if(!(await rpc("/unshare",{method:"POST"})).ok) throw Error()
      $("#device-status").textContent="Accesos remotos cerrados."
    } catch { $("#device-status").textContent="No pudimos confirmar el cierre. Cerrá el conector en la Mac." }
  }
  $("#pair-disconnect").onclick=async()=>{
    sessionStorage.removeItem(STORAGE)
    try { await rpc("/disconnect",{method:"POST",signal:signal(5000)}) }
    finally { location.reload() }
  }
  document.addEventListener("click",async event=>{
    const a = event.target.closest("a[download]")
    if(!a || a.origin!==location.origin || !/^\/(api|red\/api)\//.test(a.pathname)) return
    event.preventDefault()
    try {
      const res = await rpc(a.pathname)
      if(!res.ok) throw Error()
      const download = document.createElement("a")
      download.href = URL.createObjectURL(await res.blob())
      const name = a.pathname.split("/").at(-1)
      download.download = ({adapter:"adapter.safetensors",patch:"nexo.patch",report:"report.json"})[name] || "nexo"
      download.click()
      setTimeout(()=>URL.revokeObjectURL(download.href),30000)
    } catch {
      $("#device-status").textContent="La descarga falló. Comprobá el resultado en la Mac."
      box.showModal()
    }
  })
}

async function connect(mode) {
  if(connecting) return
  connecting=true
  const notice=mode==="other" ? $("#screen-status") : $("#pair-status")
  notice.textContent="Buscando el coordinador…"
  const connectButton = $("#pair-local"), retry = $("#retry-local")
  connectButton.disabled=retry.disabled=true
  try {
    let slug="",code
    if(mode==="restore") {
      const saved = JSON.parse(sessionStorage.getItem(STORAGE))
      slug = saved[0]
      code = saved[1]
    } else if(mode==="other") {
      const token = $("#pair-code").value.trim()
      $("#pair-code").value=""
      const invite = token.split(".")
      if(invite.length!==2 || !invite[0]) throw Error()
      slug = invite[0]
      const claim = await openSession(slug,invite[1])
      const res = await claim("/claim",{method:"POST",signal:signal(15000)})
      if(!res.ok) throw Error()
      code=(await res.json()).key
    } else {
      const res = await fetch(LOCAL+"/pair",{method:"POST",headers,body:new Uint8Array(),
        credentials:"omit",redirect:"error",cache:"no-store",signal:signal(15000)})
      if(!res.ok) throw Error()
      code=await res.text()
    }
    const rpc = await openSession(slug,code)
    const state = await rpc("/api/state",{signal:signal(10000)})
    if(!state.ok || !Array.isArray((await state.json()).workers)) throw Error()
    sessionStorage.setItem(STORAGE,JSON.stringify([slug,code]))
    if(mode!=="restore" && location.hash!=="#aportar") history.replaceState(null,"","#entrenamiento")
    window.nexoFetch=rpc
    // The coordinator is already reachable. A failed dynamic import during a
    // rollout needs a fresh page, not a new pairing or another one-time code.
    try {
      await import("./app.js")
    } catch {
      const reload = document.createElement("button")
      reload.type="button"
      reload.className="subtle"
      reload.id="reload-panel"
      reload.textContent="Recargar el panel"
      reload.onclick=()=>location.reload()
      notice.replaceChildren("Tu Mac está conectada. Faltan archivos del panel.", reload)
      reload.focus()
      return
    }
    window.removeEventListener("hashchange",firstVisit)
    controls(slug,rpc)
    document.body.classList.add("linked")
    gate.remove()
  } catch {
    sessionStorage.removeItem(STORAGE)
    if(mode==="other") {
      notice.textContent="Revisá el código. Si venció, generá otro en la Mac."
    } else if(location.hash!=="#aportar") {
      if(location.hash!=="#entrenar") {
        history.replaceState(null,"","#entrenar")
        firstVisit()
      }
      notice.textContent="No encontramos el coordinador en esta Mac. Revisá que siga abierto y volvé a conectar."
      notice.scrollIntoView({block:"nearest"})
    }
  } finally {
    connecting=false
    connectButton.disabled=retry.disabled=false
  }
}
$("#pair-local").onclick=$("#retry-local").onclick=()=>connect("local")
$("#pair-other").addEventListener("toggle",()=>{
  if($("#pair-other").open) $("#pair-code").focus()
  else $("#pair-code").value=""
})
gate.addEventListener("keydown",event=>{
  if(event.key==="Escape" && $("#pair-other").open) {
    $("#pair-other").open=false
    $("#pair-other summary").focus()
  }
})
$("#pair-other form").onsubmit=event=>{event.preventDefault();connect("other")}
if(!["#aportar","#entrenar"].includes(location.hash) && sessionStorage.getItem(STORAGE)) connect("restore")
