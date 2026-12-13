// Joining as a worker never requires a dashboard session or a browser token.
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
    <p>Tu Mac procesa una parte del entrenamiento y devuelve los ajustes al equipo.</p>
    <ol>
      <li><b>Pedí una invitación</b><p>Necesitás la dirección privada del coordinador y la clave de sesión. Conectate a la VPN del grupo.</p></li>
      <li><b>Abrí Nexo Nodo en tu Mac</b><p>Ingresá la dirección y la clave en la app. Elegí <strong>Conectar nodo</strong> y esperá a ver <strong>Listo para entrenar</strong>.</p></li>
      <li><b>Dejá la app abierta</b><p>Tu Mac queda disponible para el próximo entrenamiento. Para dejar de aportar, elegí <strong>Desconectar</strong>.</p></li>
    </ol>
    <button class="primary" type="button" id="ask-invite">Copiar pedido de invitación</button>
    <div id="invite-copy" role="status"></div>
    <details><summary>¿Te asignaron un puesto de equipo?</summary>
      <p>Si tu invitación indica un puesto del 1 al 3, abrí <b>Aportar a Nexo.command</b> en lugar de Nexo Nodo. Ingresá la dirección, el puesto y la clave en la terminal. Al terminar la corrida se desconecta.</p>
    </details>
  </div>`
document.body.append(dialog)
const feedback = dialog.querySelector("#invite-copy")
document.addEventListener("click", event=>{
  if(!event.target.closest("[data-contribute]")) return
  feedback.textContent=""
  dialog.querySelector("details").open=false
  dialog.showModal()
})
dialog.querySelector("#ask-invite").onclick = async()=>{
  const message = "Quiero aportar mi Mac al entrenamiento de Nexo. ¿Me pasás por privado la dirección del coordinador, la clave de sesión y el paquete para conectar mi Mac?"
  try {
    await navigator.clipboard.writeText(message)
    feedback.textContent="Copiado. Pegalo en el chat privado del equipo."
  } catch {
    feedback.textContent=message
  }
}
