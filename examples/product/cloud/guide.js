// One public page URL only. Never include the current query, hash or a session secret.
const link = new URL("/unirse/", location.origin).href
const messages = {
  link,
  invite: "¿Me ayudás a entrenar un modelo de IA entre dos Macs? Nexo decide cómo repartir el trabajo al conectarnos. Seguí la guía en " + link + " Te paso por privado la invitación de Tailscale, el ZIP y la clave temporal.",
  request: "Quiero sumar mi Mac a la prueba de Nexo. ¿Me pasás por privado la invitación de Tailscale y Nexo-A.zip?",
  command: "./examples/product/Preparar-Nexo.command",
}
const notice = document.querySelector("#notice")
const dialog = document.querySelector("dialog")
let timeout
for(const button of document.querySelectorAll("[data-copy]")){
  button.addEventListener("click", async()=>{
    const kind = button.dataset.copy, text = messages[kind]
    try {
      await navigator.clipboard.writeText(text)
      notice.textContent = {link:"Enlace para aportar copiado", invite:"Mensaje copiado", request:"Pedido copiado", command:"Comando copiado"}[kind]
      notice.hidden = false
      clearTimeout(timeout)
      timeout = setTimeout(()=>{notice.hidden = true}, 2300)
    } catch {
      const field = dialog.querySelector("textarea")
      field.value = text
      if(!dialog.open) dialog.showModal()
      field.focus()
      field.select()
    }
  })
}
