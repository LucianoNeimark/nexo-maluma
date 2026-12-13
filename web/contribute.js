import {icon} from "./report.js"

// Only share the public guide. Never copy the URL of a session, an IP or a credential.
export const invitation = "¿Sumás tu Mac al entrenamiento del equipo? Necesitás una Mac con Apple Silicon y macOS 14 o posterior en nuestra VPN. Te paso Nexo-Nodo.zip, la IP y la clave por privado. Avisame cuando veas «Listo para entrenar».\nhttps://nexo-rondas.vercel.app/#aportar"
const request = "Quiero aportar mi Mac al entrenamiento. ¿Me pasás Nexo-Nodo.zip, la IP del coordinador y la clave de sesión por privado? También necesito saber a qué VPN conectarme."

export function copyMessage(button, feedback, message) {
  button.onclick = async()=>{
    try {
      await navigator.clipboard.writeText(message)
      feedback.textContent = "Copiado. Pegalo en el chat privado del equipo."
    } catch {
      // Some browsers block clipboard writes. Keep the exact same text selectable.
      const field = document.createElement("textarea")
      field.setAttribute("aria-label","Mensaje para copiar")
      field.readOnly = true
      field.rows = 5
      field.value = message
      feedback.replaceChildren("Copiá este mensaje y pegalo en el chat privado.",field)
      field.focus()
      field.select()
    }
  }
}

export function roleChoices(hosted) {
  return `<div class="role-choices">
    <a href="${hosted ? "/equipo/" : "#entrenamiento"}" id="${hosted ? "pair-team" : "home-start"}" aria-label="Entrenar mi modelo">
      ${icon("Layers3")}<span><b>Entrenar mi modelo</b><small>${hosted ? "Definí los aciertos que buscás e invitá a tu equipo." : "Elegí los ejemplos, sumá Macs y probá el resultado."}</small></span>${icon("ArrowRight")}
    </a>
    <button id="${hosted ? "pair" : "home"}-contribute" type="button" data-contribute aria-label="Aportar mi computadora">
      ${icon("Laptop")}<span><b>Aportar mi computadora</b><small>Prestá la potencia de tu Mac a otro equipo.</small></span>${icon("ArrowRight")}
    </button>
  </div>`
}

const cloud = !!document.querySelector('script[src="/connect.js"]')
const cloudRequest = "Quiero aportar mi Mac al entrenamiento en Nexo. ¿Me pasás por privado el código de aporte y el proyecto actualizado con Aportar-en-Nexo.command?"
const dialog = document.createElement("dialog")
dialog.id = "contribute"
dialog.lang = "es-AR"
dialog.setAttribute("aria-labelledby","contribute-title")
dialog.innerHTML = `
  <div class="phead">
    <h2 id="contribute-title">Aportar mi computadora</h2>
    <form method="dialog"><button class="bare" aria-label="Cerrar">×</button></form>
  </div>
  <div class="join-body">
    <p>Tu Mac procesa ejemplos y devuelve los ajustes al equipo. Podés desconectarte cuando quieras.</p>
    <div class="requirements">${icon("Laptop")} Mac con Apple Silicon · macOS 14 o posterior</div>
    ${cloud ? `<ol class="nexo-steps">
      <li><b>Pedí el código de aporte</b><p>Quien abrió el equipo lo genera en Nexo. Se comparte por privado y dura una hora.</p></li>
      <li><b>Conectá tu Mac</b><p>Con el proyecto actualizado y preparado, abrí <strong>examples/product/Aportar-en-Nexo.command</strong> e ingresá el código en la terminal. Funciona sin VPN.</p></li>
      <li><b>Dejá la ventana abierta</b><p>Nexo te asigna trabajo y confirma cada aporte. Para salir, presioná Ctrl+C.</p></li>
    </ol>
    <p>La Mac envía los ajustes del modelo y métricas de los ejemplos sintéticos a Nexo.</p>
    <details><summary>¿Usás el kit privado por VPN?</summary>
    <!-- private-kit -->` : ""}
    <ol class="nexo-steps">
      <li><b>Conectate a la VPN del equipo</b><p>Pedile a quien coordina <strong>Nexo-Nodo.zip</strong>, la IP privada y la clave de sesión.</p></li>
      <li><b>Abrí Nexo Nodo</b><p>Descomprimí el ZIP. Ingresá la IP y la clave solo en la app y elegí <strong>Conectar nodo</strong>.</p></li>
      <li><b>Avisale al equipo que ya estás</b><p>Cuando veas <strong>Listo para entrenar</strong>, dejá la app abierta. Para salir, elegí <strong>Desconectar</strong>.</p></li>
    </ol>
    <div class="join-result">${icon("CheckCircle2")}<span>Cuando la app diga <b>Aporte recibido</b>, tu trabajo llegó al coordinador.</span></div>
    ${cloud ? "</details>" : ""}
    <button class="primary" type="button" id="ask-invite">Copiar pedido de invitación</button>
    <div id="invite-copy" class="copy-notice" role="status"></div>
    <details><summary>¿Te asignaron un puesto de equipo?</summary>
      <p>Si tu invitación indica un puesto del 1 al 3, abrí <b>Aportar a Nexo.command</b> en lugar de Nexo Nodo. Ingresá la dirección, el puesto y la clave en la terminal. Al terminar la corrida se desconecta.</p>
    </details>
  </div>`
document.body.append(dialog)
const feedback = dialog.querySelector("#invite-copy")
copyMessage(dialog.querySelector("#ask-invite"),feedback,cloud ? cloudRequest : request)
function showContribution() {
  if (dialog.open) return
  feedback.replaceChildren()
  for (const details of dialog.querySelectorAll("details")) details.open=false
  dialog.showModal()
  dialog.scrollTop=0
}
document.addEventListener("click", event=>{
  if(event.target.closest("[data-contribute]")) showContribution()
})
function routeContribution() {
  if (location.hash==="#aportar") showContribution()
  else if (dialog.open) dialog.close()
}
dialog.addEventListener("close",()=>{
  if (location.hash==="#aportar") history.replaceState(null,"","#inicio")
})
window.addEventListener("hashchange",routeContribution)
routeContribution()
