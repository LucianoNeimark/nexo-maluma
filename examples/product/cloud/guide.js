// Only copy public instructions. Never read the clipboard or the current URL parameters.
const link = new URL("/unirse/", location.origin).href
const messages = {
  link,
  invite: "¿Te sumás al entrenamiento de Nexo? Descargá la app y seguí la guía en " + link +
    " Te paso el código de invitación por privado.",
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
      notice.textContent = kind === "link" ? "Enlace copiado" : "Mensaje copiado"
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
