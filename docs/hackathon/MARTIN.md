# Martín · De una llamada a una API a un modelo propio

Actuá como responsable de producto e ingeniería de Nexo. Implementá el recorrido completo desde GitHub hasta una sustitución medible y reversible de una llamada a OpenAI o Anthropic. Avanzá por entregas funcionales y probadas hasta completar el recorrido. Seguí con el trabajo independiente si otra rama todavía no está disponible.

## Prepará tu rama

Leé `README-Nexo.md` y `docs/hackathon/README.md`. Verificá el estado de Git, identificá la base común indicada en el índice y creá o retomá `codex/martin-producto` desde esa base. Preservá los cambios ajenos. Editá exclusivamente `web/**`, `nexo/product/**`, `examples/product/**`, `tests/test_product*.py`, `tests/product/**` y `docs/producto.md`. El índice define los contratos compartidos. Max integra tu módulo en el coordinador y Luciano desarrolla el motor fragmentado.

## 1. Importá un repositorio real

Implementá `nexo.product.api.install(admin, *, runs)` como función síncrona que registra `/api/product/*` antes de los estáticos, solo en el panel local. Usá el mismo origen, JSON y `X-Nexo: 1` para los POST. Respetá los 8192 bytes por solicitud mediante importación local o fragmentos validados.

Ofrecé selección de repositorio y revisión con GitHub CLI autenticado o GitHub App de lectura. Fijá el SHA y permití analizar también una carpeta clonada. Evitá exponer credenciales al navegador, seguir enlaces fuera del árbol, ejecutar código importado o sacar código y trazas del equipo. Probá una importación real autorizada y una alternativa reproducible sin credenciales. Dejá un lanzador de desarrollo en `examples/product/` que monte tu módulo con el panel local para probarlo independientemente de las otras ramas.

## 2. Detectá y priorizá oportunidades

Analizá TypeScript y Python con parsers. Seguí imports, alias y funciones envoltorio hasta las llamadas a los SDK. Mostrá archivo, línea, proveedor, modelo, tarea, contrato de salida, evidencia y nivel de certeza. Marcá casos dinámicos para revisión. Probá llamadas directas, indirectas, comentarios, falsos positivos y contenido malicioso.

Empezá por una clasificación compatible con Nexo. Instrumentá un ejemplo propio y permití importar telemetría autorizada de volumen, tokens, caché, tarifa efectiva, latencia y errores por llamada. Separá mediciones y proyecciones. Calculá ahorro neto descontando proveedor residual, inferencia, operación, entrenamiento amortizado y correcciones. Ante datos faltantes indicá qué falta medir.

## 3. Entrená desde Play

Solicitá ejemplos propios autorizados, filtrá secretos y datos personales y explicá qué recibirán las Mac. Validá etiquetas, procedencia y duplicados entre particiones. Guardá en `runs/tasks/<task_id>/` los archivos `task.json`, `train.jsonl`, `eval.jsonl` y `test.jsonl` según el índice. Reservá la prueba final para después de calibrar el umbral.

Leé `capabilities.{resume,product,pipeline}` de `GET /api/state`. Mantené operativa la interfaz v1 si faltan capacidades. Conservá la demo con `{rounds:8}` y deshabilitá las opciones incompatibles. Para el motor de Max usá `/api/{state,start,stop,resume,classify}` y para el de Luciano `/api/pipeline/{state,start,stop,resume,classify}`. Enviá `{rounds:8,task_id}` al iniciar la tarea y `{checkpoint_id}` al retomar. Mostrá nodos, progreso, errores, `stages`, `metrics` y el último `checkpoint` con `id,round,rounds,partitions,resumable`. Admití valores nulos. Evitá inicios duplicados y mostrale al usuario qué motor ejecutó la corrida.

## 4. Sustituí la llamada y demostrá el resultado

Compará el flujo original, el modelo base y el ajustado con ejemplos independientes. Registrá calidad por clase, cobertura local, latencia p95 y costo por resolución correcta. Definí umbrales antes de evaluar. Bloqueá la promoción si fallan.

Aplicá el reemplazo en una copia descartable del ejemplo controlado. Conservá firma y esquema. Volvé al flujo original ante baja confianza, demora, respuesta inválida o caída. Probá con un proveedor simulado sin llamadas externas. Implementá modo sombra, activación gradual por bandera y reversión inmediata. Prepará localmente el diff, las pruebas y el texto del PR. No publiques el PR ni despliegues cambios.

## Verificá cada entrega

Probá el recorrido en navegador y los contratos con v1, ambos motores disponibles y fallas de red. Identificá qué verificaste con dobles y repetí la integración real cuando estén las ramas. Documentá comandos, resultados, limitaciones y reversión en `docs/producto.md`. Revisá el diff y hacé un commit por logro probado. Solo con autorización explícita hacé push a tu rama. No envíes mensajes ni publiques datos, modelos o repositorios.
