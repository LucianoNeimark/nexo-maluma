# Nexo · Tres Mac, un producto

[Estado del roadmap, evidencia y siguiente ensayo](CHECKPOINT.md) · 13 de diciembre de 2026

**Objetivo de hoy.** Importar un repositorio de GitHub, identificar una llamada a OpenAI o Anthropic y elegir Play. Entrenar en las tres Mac, demostrar una caída y su recuperación, medir calidad y costo, sustituir la llamada en un ejemplo funcional y revertir el cambio. Probar también un modelo dividido por capas con gradientes entre equipos y medir el límite real de memoria.

## Copiá tu prompt completo en el agente de tu Mac

| Responsable | Prompt | Rama | Archivos propios |
|---|---|---|---|
| Max | [Coordinación e integración](MAX.md) | `codex/max-resume` | Motor actual, contratos del servidor, tareas y checkpoints |
| Luciano | [Modelo fragmentado](LUCIANO.md) | `codex/luciano-split` | `nexo/pipeline/`, cliente, benchmarks y pruebas de paralelismo |
| Martín | [GitHub, Play y reemplazo](MARTIN.md) | `codex/martin-producto` | `web/`, `nexo/product/`, ejemplos y pruebas de producto |

Cada prompt asigna los archivos exactos. La [guía del MVP](../../README-Nexo.md) describe lo que funciona. El [roadmap](../../ROADMAP.md) da contexto técnico. Este documento define el contrato vigente. Avancen hasta el objetivo completo, con una versión demostrable en cada entrega. Las estimaciones previas quedan como referencia histórica.

## Arranque común

En una Mac sin el proyecto, ejecutar `git clone https://github.com/LucianoNeimark/nexo-maluma.git` y entrar con `cd nexo-maluma`. La app de nodo instalada sirve para participar en la demo anterior. Para programar hace falta el checkout.

Desde la raíz del repo, verificar que el remoto sea el correcto y preservar cualquier cambio local. Para un clon completo, la base común es el commit que incorporó este archivo. Comparar el SHA en las tres Mac.

```bash
git status --short --branch
git remote get-url origin
git fetch origin
BASE=$(git log -1 --diff-filter=A --format=%H origin/main -- docs/hackathon/README.md)
git show -s --oneline "$BASE"
```

Ejecutar **solo la línea propia** la primera vez, con el SHA verificado. Para retomar una rama propia existente usar `git switch nombre-de-rama` sin recrearla.

```bash
git switch -c codex/max-resume "$BASE"
git switch -c codex/luciano-split "$BASE"
git switch -c codex/martin-producto "$BASE"
```

Preparar Python 3.12 nativo en Apple Silicon, ejecutar `./nexo.sh setup` y `./nexo.sh test`. Probar en puertos locales separados del panel activo y con `NEXO_RUNS` apuntando a una carpeta de ensayo bajo `runs/`. Conservar el ZIP v1 de respaldo. No versionar claves, logs identificables, datos importados, tensores o pesos.

## Contrato de integración v1

### Conexión entre módulos

- Max crea `admin.state.training_lock = asyncio.Lock()` antes de registrar módulos. Cada motor toma el mismo bloqueo durante la corrida completa. Inicio y reanudación concurrentes devuelven 409 sin esperar en cola. Liberar siempre al terminar.
- Max llama sincrónicamente a `nexo.product.api.install(admin, *, runs)` y `nexo.pipeline.api.install(admin, *, runs, token)` usando argumentos por nombre y antes de `admin.mount("/")`. Cada módulo es opcional cuando todavía falta la rama. Si está presente y falla, exponer el error. Un módulo ausente no rompe v1.
- Martín registra `/api/product/*` en el panel local. Luciano registra `/api/pipeline/*` y devuelve una aplicación ASGI. Max monta esa aplicación en `/pipeline` en el listener VPN. Luciano autentica cada conexión en la ruta interna `/v1`, externa `/pipeline/v1`, por TCP 8766. Los clientes inician la conexión al coordinador. Los endpoints actuales `/worker/poll` y `/worker/result` se mantienen compatibles con v1.
- El panel sigue en loopback. Todos los POST administrativos usan JSON, el mismo origen, `X-Nexo: 1` y hasta 8192 bytes. Usar archivos locales autorizados o fragmentos validados para entradas mayores. Mantener credenciales fuera del navegador y de los reportes. Cada módulo puede declarar dependencias en su propia subcarpeta. Max integra las globales.

### Datos y API

`runs` es el Path efectivo de `NEXO_RUNS`. Martín publica atómicamente `runs/tasks/<task_id>/` con `train.jsonl`, `eval.jsonl`, `test.jsonl` y `task.json`. Cada línea de datos contiene `{"text":"Me cobraron dos veces","label":"pagos"}`. Para la primera tarea interoperable, mantener 1–300 caracteres, cuatro etiquetas y lotes de hasta 160 ejemplos por pedido v1. Usar varios lotes para datasets mayores. Reservar test para la evaluación final.

```json
{
  "schema": "nexo.task.v1",
  "task_id": "0123456789abcdef0123456789abcdef",
  "kind": "support_classification",
  "labels": ["envios", "pagos", "devoluciones", "cuenta"],
  "sha256": {"train.jsonl": "<hex>", "eval.jsonl": "<hex>", "test.jsonl": "<hex>"}
}
```

El ID usa 32 dígitos hexadecimales en minúscula. Los hashes cubren los bytes exactos de cada archivo y tienen 64 dígitos hexadecimales. Validar rutas, esquema y hashes en ambos motores. Sin `task_id` usar el corpus sintético del MVP. Para tareas nuevas extender el contrato con versionado y conservar este recorrido.

| Acción | FedAvg de Max | Capas de Luciano | Cuerpo del POST |
|---|---|---|---|
| Estado GET | `/api/state` | `/api/pipeline/state` | — |
| Play | `/api/start` | `/api/pipeline/start` | `{"rounds":8,"task_id":"…"}` · se puede omitir `task_id` |
| Detener | `/api/stop` | `/api/pipeline/stop` | `{}` |
| Retomar | `/api/resume` | `/api/pipeline/resume` | `{"checkpoint_id":"…"}` |
| Resolver | `/api/classify` | `/api/pipeline/classify` | `{"text":"Me cobraron dos veces","threshold":0.9}` |

- `GET /api/state` agrega `capabilities` con booleanos `resume`, `product` y `pipeline`. Un campo ausente equivale a falso. Martín mantiene la interfaz v1 como alternativa.
- Los dos motores devuelven al consultar, iniciar, detener y retomar los campos de estado actuales con `status`, `run`, `round`, `rounds`, `workers`, `history`, `error`, más `task_id` y `checkpoint` opcionales. Mantener los estados `idle|training|evaluating|completed|failed|stopped`. La unidad del motor por capas se documenta en `metrics.step`.
- `checkpoint` vale `null` o, por ejemplo, `{"id":"id-opaco","round":3,"rounds":8,"partitions":3,"resumable":true}`. Indica la última ronda confirmada. Ante 409 mostrar `detail` y refrescar. El navegador solo ofrece Retomar cuando corresponde. Evitar doble envío.
- El motor por capas agrega `stages` con filas `{"index":0,"from":0,"to":7,"node":"A","status":"ready","peak_mib":null}` e intervalos inclusivos. `metrics` admite `step`, `tokens_s`, `transfer_bytes`, `loss`, `parity_passed` y `mode` entre `local_processes` y `physical_macs`. Las mediciones faltantes van en `null`. Verificar nodos físicos antes de etiquetarlos.
- Clasificación conserva `route=local|fallback`, `label`, `confidence` y `run` cuando existen. El consumidor valida la versión y decide la derivación. En los ejemplos se simula el proveedor externo sin costo. La llamada sustituida se ejecuta de verdad contra Nexo.

## Sincronización continua

| Corte integrable | Max | Luciano | Martín |
|---|---|---|---|
| Contratos | Módulos opcionales, bloqueo y estado | Rutas, transporte autenticado y referencia | Importador, candidatos y panel compatible |
| Entrenamiento | Datos por tarea, checkpoints y reanudación | Forward y backward en etapas con paridad | Play, seguimiento, evaluación y costos |
| Resiliencia | Reasignación y transferencia del coordinador | Sustitución de una etapa, inferencia distribuida | Cambio de código, pruebas, sombra y reversión |
| Evidencia | Caída y recuperación en vivo | Memoria, tráfico y límite de capacidad | Calidad y costo por resolución correcta |

Cada persona realiza commits pequeños con rutas explícitas, verifica `git diff --cached --check` y revisa lo que va a subir. Con autorización, publicar desde su rama con `git push -u origin HEAD`. Informar el SHA, pruebas y limitaciones. Los tres pueden seguir avanzando mientras Max integra. Evitar force push y merges cruzados entre ramas individuales.

**Max integra** desde un árbol limpio. Crear la rama de integración una sola vez. En iteraciones siguientes volver a ella y traer solo las ramas disponibles con cambios verificados. Revisar los SHA remotos. Ante conflictos, detener el merge y revisar con el dueño.

```bash
git fetch origin
git switch -c codex/integracion-5h origin/main
git merge --no-ff --no-edit origin/codex/max-resume
git merge --no-ff --no-edit origin/codex/luciano-split
git merge --no-ff --no-edit origin/codex/martin-producto
git diff --check origin/main...HEAD
./nexo.sh setup
./nexo.sh test
NEXO_E2E=1 ./nexo.sh test tests/test_end_to_end.py
.venv/bin/python -m scripts.split_benchmark --local --stages 1 2 3
NEXO_RUNS=runs/ensayo ./nexo.sh server --nodes 3 --port 8875
```

El último comando mantiene abierto el [panel de ensayo](http://127.0.0.1:8875). Probar las pantallas con y sin módulos, la compatibilidad de v1 y los dos motores. Cerrar solo el servidor de prueba. Compartir la rama integrada revisada con `git push -u origin codex/integracion-5h`. Para validar el mismo SHA desde las otras Mac usar `git fetch origin` y `git switch --detach origin/codex/integracion-5h` con el trabajo propio guardado. Volver a la rama propia antes de corregir.

**Ensayo físico.** Coordinar el reinicio del servidor al terminar las corridas activas. Abrir `Nexo Coordinador.command` en el checkout integrado de Max y conectar los otros clientes con la clave vigente. Usar un proceso por Mac. Escanear el ejemplo, dar Play, cortar una Mac en la cuarta ronda, comprobar el relevo y validar predicción y reversión. Repetir en el modo por capas con el cliente de Luciano. Distinguir lo demostrado en procesos locales, en varias Mac y con un modelo que excede la capacidad individual. Conservar evidencia y el último SHA estable.

Max publica la integración final revisada en `main` con avance rápido cuando corresponda. Si otra persona avanzó `main`, integrar los cambios nuevos y repetir las pruebas. El equipo conserva la última versión que pasó la demo mientras sigue trabajando en la siguiente.
