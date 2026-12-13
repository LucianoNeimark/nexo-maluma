// Only copy public instructions. Never read the clipboard or the current URL parameters.
const link = new URL("/unirse/", location.origin).href
const messages = {
  link,
  invite: "¿Te sumás al entrenamiento de Nexo? Seguí la guía en " + link +
    " Te envío por privado Nexo-Swarm.zip, el acceso de Tailscale y el código para Aportar.command.",
  request: "¿Me pasás por privado Nexo-Swarm.zip, el acceso de Tailscale a tu Mac y el código de la sesión?",
  command: "./examples/product/Preparar-Swarm.command",
}
const notice = document.querySelector("#notice")
const dialog = document.querySelector("dialog")
dialog.querySelector(".close").addEventListener("click", () => dialog.close())
let timeout
for (const button of document.querySelectorAll("[data-copy]")) {
  button.addEventListener("click", async () => {
    const kind = button.dataset.copy
    const text = messages[kind]
    try {
      await navigator.clipboard.writeText(text)
      notice.textContent = {link:"Enlace copiado", invite:"Mensaje copiado", request:"Pedido copiado", command:"Comando copiado"}[kind]
      notice.hidden = false
      clearTimeout(timeout)
      timeout = setTimeout(() => { notice.hidden = true }, 2300)
    } catch {
      const field = dialog.querySelector("pre")
      field.textContent = text
      dialog.showModal()
      field.focus()
      const selection = window.getSelection()
      selection?.selectAllChildren(field)
    }
  })
}
