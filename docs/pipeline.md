# Nexo por capas

El ensayo local entrenó Qwen2.5 0.5B a 4 bits en una Mac M4 de 24 GiB. Tras detener el servidor en el paso 8 y reanudarlo, completó 100 actualizaciones y acertó 35 de 40 consultas sintéticas. La comparación independiente de dos y tres etapas contra la referencia monolítica dio igualdad exacta en 100 pasos. El ensayo físico posterior de una época con tres Mac llegó a 14/40 y dejó una réplica recuperable. La comparación de precisión entre chips y el ajuste generativo de 14B se tratan por separado.

Base común `fb2bd6b119ba572d07414dcdee8606788f39afcd`, rama `codex/luciano-split`. El servidor de ensayo permite probar la integración antes del montaje de Max. El cliente de terminal es independiente del ZIP y de los endpoints v1.

## Ensayo rápido con Luciano, Max y Martín

Propuesta para el primer ensayo con el 0.5B. Luciano coordina en B, Max ejecuta A y Martín ejecuta C. Los nombres identifican etapas, por lo que pueden cambiar los equipos. Usen el mismo ZIP de código fuente extraído en una carpeta nueva o el mismo SHA de la rama. No sobrescriban sus checkouts de desarrollo. El ZIP de código no contiene Python ni pesos. En un checkout ya preparado alcanza con activar el modo offline. En la carpeta nueva ejecuten primero `./nexo.sh setup` con Python 3.12 nativo.

Con la VPN ya conectada, sustituyan `100.90.0.1` por la IPv4 privada de B y acuerden una clave temporal aleatoria por un canal seguro. Confirmen que el puerto 8766 está libre. Cada uno ejecuta sólo su línea desde la raíz, primero B. La clave se pide sin eco.

```sh
# Luciano, Mac B
HF_HUB_OFFLINE=1 NEXO_RUNS=runs/ensayo-vpn NEXO_SPLIT_NODES=A,local,C .venv/bin/python -m scripts.split_server --port 8875 --vpn-ip 100.90.0.1
# Max, Mac A
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.split_worker --name A --url http://100.90.0.1:8766 --replica-dir runs/replica-A
# Martín, Mac C
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.split_worker --name C --url http://100.90.0.1:8766 --replica-dir runs/replica-C
```

En otra terminal de B usen este control. Antes de iniciar deben verse A, local-1 y C disponibles, con `metrics.mode` igual a `physical_macs`. Al terminar la primera época deben aparecer `completed`, paso 20 y un checkpoint. Prueben entonces la consulta. Para el corte y relevo háganlo de nuevo con cinco épocas, según las secciones posteriores.

```sh
base=http://127.0.0.1:8875/api/pipeline
curl --noproxy '*' -fsS "$base/state"
curl --noproxy '*' -fsS "$base/start" -H 'X-Nexo: 1' -H 'Content-Type: application/json' -d '{"rounds":1}'
curl --noproxy '*' -fsS "$base/state"
# Esperar completed
curl --noproxy '*' -fsS "$base/classify" -H 'X-Nexo: 1' -H 'Content-Type: application/json' -d '{"text":"Me cobraron dos veces","threshold":0.9}'
```

Un puntaje inferior al umbral deriva la consulta. En una época la calidad todavía es baja. Para cerrar, detengan primero la corrida en B y después los clientes con Ctrl+C.

## Reproducir en una Mac

Desde la raíz del checkout, en macOS con Apple Silicon y Python 3.12 nativo. La primera preparación requiere los archivos fijados del modelo y las dependencias. En la Mac del ensayo se reutilizaron el runtime 3.12.16 y la caché de Nexo Nodo, verificados por `./nexo.sh setup`. Se usaron MLX 0.32.5 y MLX-LM 0.32.2. Las pruebas de Metal y TCP necesitan acceso a la GPU y a loopback.

```sh
git status --short --branch
git log -1 --diff-filter=A --format=%H origin/main -- docs/hackathon/README.md
./nexo.sh setup
export HF_HUB_OFFLINE=1
unset NEXO_SPLIT_NODES NEXO_SPLIT_CUTS NEXO_SPLIT_14B NEXO_SPLIT_BUDGET_MIB
./nexo.sh test tests/test_pipeline*.py
.venv/bin/python -m scripts.split_parity --steps 100
.venv/bin/python -m scripts.split_benchmark --local --stages 1 2 3
.venv/bin/python -m scripts.split_benchmark --local --stages 2 3 --rebalance
./nexo.sh test
NEXO_E2E=1 ./nexo.sh test
git diff --check
git diff --check fb2bd6b...HEAD
```

La suite previa al cambio pasó 61 pruebas y omitió la E2E optativa. Al cerrar, las pruebas del pipeline dieron 51 aprobadas y 5 omitidas. La suite completa dio 112 aprobadas y 6 omitidas. Con `NEXO_E2E=1` pasaron las 118 en 57,23 s. Ambos controles de Git terminaron limpios.

### Qué se midió el 13 de diciembre de 2026

Cada fila del benchmark usó una época, 20 pasos de 8 ejemplos, cuatro microbatches de 2, las mismas 160 filas barajadas con semilla 2026 y 11.605 tokens útiles. Después se clasificaron las mismas 40 consultas de evaluación, una por pedido, con los procesos ya cargados. Las tres configuraciones acertaron 14/40 en esta única época. La tabla corresponde a una pasada. En la repetición final se midieron 874, 896 y 853 tokens/s respectivamente, con los mismos aciertos. Pérdida media de entrenamiento 1,55257 y de evaluación 1,39324. Es un ensayo de rendimiento sin checkpoint por paso. Todos los procesos compartieron la misma GPU.

| Capas | Carga / entrenamiento (s) | Tokens/s | Cruces / tráfico total (bytes) | p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| 24 | 1,17 / 13,32 | 871,1 | 0 / 105.337 | 32,08 / 32,62 |
| 12/12 | 1,20 / 13,20 | 879,0 | 84.768.768 / 169.700.674 | 33,63 / 35,06 |
| 8/8/8 | 1,34 / 13,09 | 886,7 | 169.537.536 / 339.296.577 | 35,90 / 37,35 |

| Capas | Pico RSS por etapa (MiB) | Pico MLX por etapa (MiB) | Espera por etapa (s) | RSS controlador (MiB) |
|---|---:|---:|---:|---:|
| 24 | 710,2 | 586,8 | 0,056 | 148,3 |
| 12/12 | 515,3 / 302,1 | 403,5 / 328,5 | 0,141 / 0,132 | 148,3 |
| 8/8/8 | 449,9 / 237,1 / 237,2 | 345,3 / 271,2 / 266,4 | 0,189 / 0,284 / 0,177 | 148,3 |

Los picos por proceso son RSS de macOS y máximo asignado por MLX, en orden de etapa. Las dos mediciones pueden superponerse. El controlador informó RSS aparte. La espera es el tiempo transcurrido de las operaciones de etapa menos su tiempo de cómputo, sin incluir la cola entre microbatches. `idle_s` incluye además inactividad por dependencias. `transfer_bytes` suma las tramas de los pipes y los cuerpos HTTP si hay VPN, con activaciones y gradientes contados al entrar y salir del controlador. `boundary_bytes` cuenta una vez cada cruce lógico entre etapas. Las cabeceras de HTTP, TCP y VPN quedan fuera.

El rebalanceo evalúa todos los cortes contiguos. Usa tiempo por bloque y RSS o pico MLX, conserva en cada equipo el costo fijo observado y minimiza la mayor desviación respecto de las medias de memoria y tiempo. En otra ejecución con `--rebalance`, 12/12 pasó de 749 a 595 tokens/s con 10/14 y el mayor RSS de 515 a 482 MiB. Con tres procesos, 8/8/8 pasó de 553 a 631 tokens/s con 5/9/10 y el mayor RSS de 450 a 402 MiB. Todos acertaron 14/40. La variación entre ejecuciones impide afirmar aceleración. Para repetir esos cortes en el servidor usá `NEXO_SPLIT_CUTS=0,5,14,24` o `0,10,24` con la cantidad de nodos correspondiente. Los checkpoints exigen los cortes originales.

### Paridad numérica

El manifiesto `nexo.split.v1` contiene revisión, hashes de configuración y tokenizer, 628 tensores con forma, tipo, offsets, hash y etapa, configuración LoRA, Adam y cortes. Cada proceso verifica el archivo fijado en bloques de hasta 1 MiB, materializa únicamente sus tensores y crea solo sus bloques. La primera etapa mantiene los embeddings. La última lee las filas 32 a 35 de la tabla cuantizada compartida, sus escalas y sesgos, y aplica la normalización final. La salida son las cuatro clases A–D. No es un generador de texto. La referencia de una etapa se ejecuta en un proceso aparte. El controlador del pipeline no carga la red completa.

```sh
.venv/bin/python -c 'import json; from nexo.pipeline.manifest import build; print(json.dumps(build([0,8,16,24]), indent=2))'
```

Se fija A por capa con semilla 2026 y se entrena B de Q y V en cada bloque. Rango 8, escala 12 y Adam con corrección de sesgo y tasa constante 0,00015. Cada etapa recomputa su pasada en la vuelta. El último bloque calcula entropía cruzada y las etapas propagan el producto vector–jacobiano con `mx.vjp`. La referencia deriva la pérdida completa con `mx.value_and_grad`. El planificador solapa microbatches, vacía la ida y la vuelta, promedia los gradientes y espera todas las confirmaciones de Adam antes del siguiente paso. Un lote impar usa microbatches de uno para no sesgar la media.

El comparador usa cuatro filas por paso, dos microbatches de dos y el corpus original en orden cíclico. Digest de la tarea `af967d165acbce488fe97155847d1a75f0da2a8080370440c53cb62b2efc7e47`. Duración 104,83 s con las tres configuraciones consecutivas.

| Comparación contra 24 capas | Paso 1, máximo abs. / rel. | Pasos 1–100, máximo abs. / rel. | Primera etapa |
|---|---:|---:|---|
| 12/12 | 0 / 0 | 0 / 0 | Gradiente y B distintos de cero |
| 8/8/8 | 0 / 0 | 0 / 0 | Gradiente y B distintos de cero |

Cada máximo fue cero por separado en logits, pérdida, gradientes de B y adaptadores después de actualizar. Los valores FP16 viajan sin pérdida en FP32. Se usa ε = 2⁻²³ de FP32, tolerancia relativa 8ε y tolerancia absoluta 8ε en logits y pérdida, ε en gradientes y ε/128 en B por su menor escala. Se exige por elemento `|a-b| ≤ atol + rtol × |a|` y se registra `|a-b| / max(|a|, ε)`. Se rechazan formas o tipos distintos, no finitos y divergencias. Estas tolerancias evalúan el transporte y la acumulación con la misma precisión en la misma arquitectura.

## Servidor y contrato

Para una prueba sin VPN, en una terminal de la coordinadora, con un directorio de ensayo propio.

```sh
export HF_HUB_OFFLINE=1 NEXO_RUNS=runs/ensayo-integral
export NEXO_SPLIT_NODES=local,local,local
.venv/bin/python -m scripts.split_server --port 8875
```

En otra terminal de la misma Mac, definí las funciones y lanzá la corrida. `/start` admite de 1 a 12 épocas. Sin `task_id` usa el MVP.

```sh
base=http://127.0.0.1:8875/api/pipeline
pipeline_post() {
  curl --noproxy '*' -fsS "$base/$1" -H 'X-Nexo: 1' -H 'Content-Type: application/json' -d "$2"
}
pipeline_state() { curl --noproxy '*' -fsS "$base/state"; }
pipeline_post start '{"rounds":5}'
pipeline_state
```

`round` es el número de épocas terminadas. `metrics.step` es el número de pasos globales confirmados. Para 160 filas hay 20 pasos por época. `loss` es la pérdida del último lote. `parity_passed` se mantiene en `null` si esa corrida no tuvo referencia. `stages` usa intervalos inclusivos y `peak_mib` es RSS. `mode` sólo indica `physical_macs` con identificadores de arranque distintos comprobados entre los participantes. Son huellas declaradas por clientes de confianza, sin atestación de hardware.

Para reproducir la pausa, esperá a que exista el primer checkpoint y detené la corrida dentro de la primera época, guardá el ID y cerrá el servidor de ensayo con Ctrl+C. Volvé a iniciarlo con la misma carpeta, misma configuración y el mismo SHA. En la terminal de control usá `resume` con el ID guardado. Esperá `completed` antes de las consultas.

```sh
pipeline_post stop '{}'
checkpoint_id=$(pipeline_state | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["checkpoint"]["id"])')
# Después del reinicio
pipeline_post resume "$(printf '{"checkpoint_id":"%s"}' "$checkpoint_id")"
pipeline_state
# Una vez terminado
pipeline_post classify '{"text":"Me cobraron dos veces el pedido","threshold":0.9}'
pipeline_post classify '{"text":"Me cobraron dos veces el pedido","threshold":1.0}'
```

La corrida real con 8/8/8 se detuvo con el paso 8 confirmado. Reinició el servidor y terminó el paso 100 en 87,99 s en total. Aciertos por época 14, 22, 33, 33 y 35 de 40. Pérdida final de evaluación 0,65847. En diez pedidos independientes al servidor el puntaje fue 0,975858 para `pagos`. Nueve pedidos con umbral 0,25 se resolvieron en local y el último con umbral 1 devolvió `fallback` y etiqueta nula. Con carga de los procesos y verificación en cada consulta, p50 1.963 ms y p95 2.241 ms. Esta latencia en frío importa para el consumidor. La API evita servir una versión en actualización y deriva si faltan etapas, el motor está ocupado, la validación falla o el puntaje queda bajo el umbral.

Para integrar, Max crea `admin.state.training_lock = asyncio.Lock()` una sola vez. Antes del montaje raíz llama `vpn.mount("/pipeline", install(admin, runs=runs, token=token))` con `install` de `nexo.pipeline.api`. Ambos listeners deben compartir el bucle de eventos. El módulo mantiene el bloqueo desde la validación de inicio o reanudación hasta que termina el cierre de las etapas, incluso en caso de error. Un segundo inicio devuelve 409. El servidor v1 de la base tiene su propio motor completo. Usá el servidor de ensayo para medir el pipeline de forma aislada hasta integrar los dos motores.

Los POST administrativos requieren JSON de hasta 8192 bytes, `X-Nexo: 1` y mismo origen. Las tareas externas usan `runs/tasks/<task_id>` bajo el `NEXO_RUNS` efectivo. Se exigen 32 hexadecimales minúsculos, esquema `nexo.task.v1`, las cuatro etiquetas en orden, rutas sin enlaces simbólicos y SHA-256 sobre los bytes exactos de train, eval y test. Se confirma el digest de datos al reanudar. El motor mide cada época con eval. El panel de producto calibra el umbral en eval antes de medir test. El historial de entrenamiento y los nuevos checkpoints excluyen las métricas de test.

## Prueba física por VPN, pendiente

Usá el mismo SHA y `./nexo.sh setup` en cada Mac. En las tres terminales exportá `HF_HUB_OFFLINE=1`. Reemplazá 100.90.0.1 por la dirección privada de B. Para el ensayo usá una VPN cifrada y restringí el acceso al puerto 8766 a los participantes autorizados. Coordiná con Max antes de ocupar ese puerto. La CLI pide una misma clave aleatoria efímera de 24 a 256 caracteres ASCII, sin eco, o admite `NEXO_TOKEN` inyectado de forma segura. Mantenela fuera de la línea de comandos, los reportes y los canales de coordinación.

| Mac | Etapa | Comando desde la raíz |
|---|---|---|
| B, coordinadora | 8–15 | `NEXO_RUNS=runs/ensayo-vpn NEXO_SPLIT_NODES=A,local,C .venv/bin/python -m scripts.split_server --port 8875 --vpn-ip 100.90.0.1` |
| A | 0–7 y réplica | `.venv/bin/python -m scripts.split_worker --name A --url http://100.90.0.1:8766 --replica-dir runs/replica-A` |
| C | 16–23 y salida | `.venv/bin/python -m scripts.split_worker --name C --url http://100.90.0.1:8766 --replica-dir runs/replica-C` |

En B consultá `pipeline_state` y comprobá las tres etapas y `physical_macs`. Ejecutá las solicitudes de control anteriores. Para dos equipos usá `NEXO_SPLIT_NODES=A,local` en B y conectá A. Las etapas por defecto son 0–11 y 12–23. Para la referencia de un equipo usá `NEXO_SPLIT_NODES=local` y omití la VPN. Separá `NEXO_RUNS` entre modelos y topologías distintas.

Para medir con carga idéntica, cerrá solo el servidor de ensayo y los clientes. Iniciá el siguiente comando en B y conectá A y C como antes dentro de los 180 segundos. La prueba de una etapa ocurre en B y las demás requieren huellas distintas. Repetí la referencia local en A y C para identificar la Mac más rápida. Conservá los resultados de cada pasada, con la memoria de la etapa central y el controlador por separado.

```sh
.venv/bin/python -m scripts.split_benchmark --vpn-ip 100.90.0.1 --stages 1 2 3 --rebalance
# Referencia individual en A y C
.venv/bin/python -m scripts.split_benchmark --local --stages 1
```

Para contrastar la referencia de B con los gradientes de los equipos reales, cerrá el benchmark y ejecutá en B lo siguiente. Volvé a conectar A y C con el mismo procedimiento. Verificá que ambas comparaciones informen `physical_macs` y `parity_passed`. Se ejecutaron localmente dos pasos de este recorrido con dos clientes HTTP reales por loopback. Una discrepancia numérica en otra GPU requiere investigación antes de declarar paridad.

```sh
.venv/bin/python -m scripts.split_parity --vpn-ip 100.90.0.1 --steps 100
```

Cada cliente inicia los sondeos y entrega resultados por `POST /pipeline/v1`. La app interna autentica Bearer en `/v1`. El cuerpo binario NXP1 tiene tope de 32 MiB, cabecera JSON de hasta 1 MiB, descriptores y tensores contiguos en orden C. Se validan la sesión, corrida, etapa, versión, intento, ID de operación, formas, tipos y finitud. Un resultado repetido o vencido recibe 409. Los pesos quedan en disco en cada participante. La réplica incluye estados LoRA y Adam de todas las etapas, por lo que los nodos y sus soportes deben estar autorizados para conservarlos. Los identificadores de tokens y las activaciones también pueden revelar información de los ejemplos.

## Reproducir fallos y recuperar

```sh
export HF_HUB_OFFLINE=1
./nexo.sh test tests/test_pipeline_checkpoint.py tests/test_pipeline_transport.py
NEXO_E2E=1 ./nexo.sh test tests/test_pipeline_network.py tests/test_pipeline_handoff.py tests/test_pipeline_recovery.py tests/test_pipeline_api.py
```

- Se probó truncar y alterar partes, mezclar intentos e interrumpir el reemplazo atómico. El lector omite pendientes y recupera el último archivo íntegro.
- Se mató el proceso A por TCP local después de confirmar el paso 1, con un plazo de un segundo para el proceso muerto en la prueba. Se obtuvo `fallback`. D asumió la etapa y el paso 2 reprodujo historial, RNG, cursor, B, momentos, tasa, semilla y contador de la corrida ininterrumpida. En producción el plazo habitual por operación es 60 s.
- Con 11 ejemplos y dos épocas se interrumpió el acuse de la réplica al terminar el segundo lote. Se transfirió sólo la réplica del paso 1, cursor 8, a otra carpeta. Cambiar el digest impidió reanudar. Con los datos originales los cuatro pasos dieron los mismos arrays que la referencia.

Cada paso contiene la planificación de tasa constante, semilla por capa, estado PCG64 previo a la permutación vigente, cursor, digest de datos, modelo, versión de los adaptadores y estado de Adam. El motor confirma una época al terminar de evaluarla. Tras un reinicio selecciona el último checkpoint íntegro de los cortes configurados. Cada parte incluye el mismo plan. El controlador valida hashes, dimensiones y paso, y pide al primer cliente remoto que escriba, sincronice, relea y confirme el archivo completo. Después publica por reemplazo atómico `$NEXO_RUNS/pipeline/checkpoints/<sha256>.nexo`. Conserva las versiones anteriores. La réplica local, bajo `$NEXO_RUNS/pipeline-replica`, comparte disco con el original. Los 100 pasos locales ocuparon unos 238 MiB por copia. Una réplica recibida antes de fallar la publicación local puede estar adelantada. Conservá el ID confirmado por el panel fuera de la coordinadora.

**Relevo manual de etapa.** Durante la cuarta época cerrá A. Esperá `failed` y conservá el ID y los cortes. Sin otra Mac disponible, podés volver a habilitar la original. Para cambiarla por D, cerrá el servidor de ensayo, levantalo en B con la misma carpeta y `NEXO_SPLIT_NODES=D,local,C`, reconectá C y usá el comando de A en D con `--name D --replica-dir runs/replica-D`. Si cambió la sesión, renová la clave para todas. Usá `resume` con el ID confirmado. Cada reanudación genera un intento distinto. Se repite como máximo el paso inconcluso.

**Relevo manual de coordinación.** Detené o aislá la coordinadora anterior antes de habilitar la nueva. El sistema no elige líder automáticamente. Retirá el permiso VPN anterior, autorizá la dirección de la nueva coordinadora y rotá la clave. En una carpeta de ensayo vacía de la nueva B, prepará la misma base y los datos autorizados de la tarea original. Transferí por un canal autorizado el archivo con el ID confirmado, comprobá su SHA-256 y cargalo así, usando la ubicación de la réplica recibida.

```sh
export NEXO_RUNS=runs/relevo
.venv/bin/python - "$checkpoint_id" "runs/replica-A/$checkpoint_id.nexo" <<'PY'
import os, sys
from pathlib import Path
from nexo.pipeline import checkpoint
key, source = sys.argv[1:]
dest = Path(os.environ["NEXO_RUNS"]) / "pipeline/checkpoints"
checkpoint.save(dest, Path(source).read_bytes(), key)
print(checkpoint.load(dest, key).summary())
PY
```

Reasigná las funciones A, B y C a equipos con capacidad suficiente, iniciá los comandos por Mac con la nueva IP, la carpeta de relevo y los cortes originales. Reanudá sólo si `resumable` es verdadero. Un checkpoint final se puede consultar directamente. No se replican el corpus, las claves ni los pesos base.

## Capacidad de 14B

En esta Mac se verificó la [configuración](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8/config.json) y el [índice de Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8/model.safetensors.index.json) por SHA-256. Los 579 tensores de los ocho archivos BF16 suman 29.540.067.328 bytes. Aun cargando sólo cuatro filas de la cabeza independiente, la configuración residente requiere al menos 27.982.972.928 bytes (26,06 GiB) de pesos. La M4 informó 25.769.803.776 bytes físicos y 19.069.665.280 recomendados por MLX. El plan individual devolvió `cuts=null`. Estos números son para BF16 y embeddings residentes. Otra cuantización o descargar tensores a disco cambia la comparación.

La prueba estática y las pruebas con tensores BF16 pequeños validan el formato, la memoria presupuestada, la ruta diferencial de 48 bloques reducidos y la restauración. La ejecución completa de 14B, el pico real y la calidad en tres Mac siguen pendientes. No se descargaron los pesos grandes para el ensayo local.

### Prevalidar sin descargar pesos

Ejecutá esto en cada Mac con acceso a Internet sólo para los dos JSON públicos. Los cálculos posteriores son locales.

```sh
export NEXO_SPLIT_14B="$PWD/.cache/qwen14-bf16"
mkdir -p "$NEXO_SPLIT_14B"
revision=cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8
source_url="https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/resolve/$revision"
for file in config.json model.safetensors.index.json; do
  curl -fLsS --max-filesize 1048576 "$source_url/$file" -o "$NEXO_SPLIT_14B/$file"
done
.venv/bin/python -m scripts.split_capacity --qwen14 "$NEXO_SPLIT_14B/config.json" "$NEXO_SPLIT_14B/model.safetensors.index.json" --reserve-mib 3072
```

Compará las tres medidas reales. En B, para el cálculo conjunto agregá `--budgets-mib 18186 18186 18186` al comando anterior, sustituyendo los ejemplos por los presupuestos seguros de A, B y C. Un presupuesto es lo disponible para esta carga después de descontar el sistema y los demás procesos, con tope en el recomendado por MLX. No uses la RAM total como medida de RAM libre. Para acreditar capacidad adicional los pesos mínimos deben superar el mayor presupuesto individual medido.

### Ejecutar sólo con tres Mac compatibles

El perfil de 14B conserva el tokenizador y el prompt del MVP. Sus tres etapas abarcan 0–13, 14–30 y 31–47. Para esos cortes el mínimo estático con LoRA, Adam y 3 GiB adicionales es 11.923, 12.016 y 12.016 MiB, respectivamente. La reserva cubre temporales estimados y no garantiza que la carga entre. Si falta margen, no inicies el ensayo. El lector exige `NEXO_SPLIT_BUDGET_MIB` por equipo, además del límite de MLX. El control rechaza tres procesos en la misma Mac. Con 14B usá microbatch 1, hasta 128 tokens por ejemplo y una carpeta de resultados separada. El corpus sintético entra en ese límite.

Si se autoriza la descarga, con suficiente espacio libre y la misma revisión en las tres Mac, usá la variable `source_url` del paso previo. Los archivos compartidos por dos etapas se verifican en ambas, con materialización selectiva.

```sh
# Definí el conjunto que corresponde en cada equipo
shards="1 2 3"      # A
# shards="3 4 5"    # B
# shards="5 6 7 8"  # C
for number in ${=shards}; do
  file=$(printf 'model-%05d-of-00008.safetensors' "$number")
  curl -fLsS -C - "$source_url/$file" -o "$NEXO_SPLIT_14B/$file"
done
# El operador fija el presupuesto medido en esta Mac, en MiB
read -r 'NEXO_SPLIT_BUDGET_MIB?Presupuesto seguro medido en MiB: '
export NEXO_SPLIT_BUDGET_MIB
export HF_HUB_OFFLINE=1
unset NEXO_SPLIT_CUTS
```

El bucle anterior usa zsh. Asigná el valor numérico medido a `NEXO_SPLIT_BUDGET_MIB` antes de arrancar. Usá las tres terminales de la tabla VPN, conservando `NEXO_SPLIT_14B` y el presupuesto en cada Mac, con `NEXO_RUNS=runs/ensayo-14b` en B y directorios de réplica exclusivos. Cada nodo comprueba las huellas LFS de sus archivos antes de cargar. No se admite la referencia monolítica de 14B en este modo.

Ejecutá cinco épocas con `start`, interrumpí durante la cuarta, reanudá y verificá el paso 100. Guardá los estados antes y después del relevo, los picos de cada etapa, bytes, espera, tokens/s, aciertos y consultas con varios umbrales. Controlá la presión de memoria durante todo el ensayo y detenelo si crece fuera del presupuesto. El benchmark comparativo de una a tres etapas usa exclusivamente el 0.5B. Para volver a él, quitá `NEXO_SPLIT_14B` y `NEXO_SPLIT_BUDGET_MIB` de todas las terminales.

## Buscar oportunidades desde Terminal

Desde la raíz de Nexo con el entorno preparado, ejecutá el primer comando para probar la muestra. Reemplazá la ruta en los siguientes por un clon Git autorizado.

```sh
.venv/bin/python -m scripts.split_scan --sample
.venv/bin/python -m scripts.split_scan /ruta/al/clon --ref HEAD
.venv/bin/python -m scripts.split_scan /ruta/al/clon --json
.venv/bin/python -m scripts.split_scan /ruta/al/clon --usage-template > mes.json
.venv/bin/python -m scripts.split_scan /ruta/al/clon --usage mes.json
```

El escáner usa los contratos de `POST /api/product/scan` y `/api/product/estimate` en memoria. El modo local lee el commit, ignora cambios pendientes y evita ejecutar el proyecto o iniciar un servidor. No requiere GPU. La opción explícita `--github dueño/repo --ref rama` usa la conexión y los permisos de lectura de GitHub CLI.

La revisión `751a869` de Nexo dio dos llamadas a OpenAI en ejemplos de soporte, entre 159 archivos analizados. El escáner informó 15 omisiones. Lee Python y TypeScript, con un límite de 160 archivos locales o 80 de GitHub, 128 KiB por archivo y 4 MiB en total. Puede perder llamadas HTTP directas y código dinámico. Los hallazgos son ubicaciones de código. Su número no indica cuántas consultas se reciben por mes.

La salida propone ensayar en sombra el clasificador de soporte de cuatro etiquetas si la evidencia es alta. Deja las llamadas generativas y los modelos dinámicos para revisión. En cada grupo ordena primero las proyecciones cuantificables por ahorro mensual descendente. Nunca cambia el enrutamiento del proyecto.

Para estimar costos editá la plantilla con el mes AAAA-MM y conservá el SHA y los IDs de las llamadas medidas. Quitá las filas sin información. Poné `authorized` en `true` solo si tenés autorización, completá `source` con el origen agregado, `calls` con las consultas del mes, `billed_usd` con el gasto medido, la latencia p95 y los errores. En el escenario proyectado, indicá la fracción local entre 0 y 1, los costos mensuales de inferencia, operación y correcciones, el costo del entrenamiento, meses de amortización y errores previstos. El ahorro proyectado descuenta el gasto residual del proveedor y esos costos. Los valores ausentes quedan sin estimar. No guardes esa telemetría en Git.

### Mostrar la oportunidad de la bandeja de Kora

El generador crea un repositorio Git sintético, con una integración de Anthropic para redactar borradores, la guía `CREATOR` de la bandeja y tres consultas de evaluación. Usá una carpeta nueva en cada corrida. El primer comando funciona sin modelo ni GPU. El tercero requiere los pesos locales de la [bandeja](bandeja.md).

```sh
export HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.split_demo --output runs/bandeja-demo
.venv/bin/python -m scripts.split_scan runs/bandeja-demo/repo --json
.venv/bin/python -m scripts.split_demo --output runs/bandeja-local --infer
./nexo.sh test tests/test_pipeline_scan.py tests/test_pipeline_demo.py
```

El ejemplo reproduce el flujo de revisión. La versión de Opus en el código y la guía son ficticias. El programa guarda el SHA del repositorio y la evidencia en `result.json`. `--infer` llama al generador local de Nexo. El detector debe encontrar la llamada a Anthropic y dejarla para revisión. La consulta a la guía debe generar un borrador privado. El pedido de atención humana se deriva y el agradecimiento se deja sin respuesta. El analizador jamás ejecuta la integración encontrada.

En la M4, el repositorio sintético `0b17595b59c2` dio una coincidencia en `kapso/drafts.py`, línea 14, en 182 ms. Qwen3 4B a 4 bits reprodujo los dos pasos de la guía de revisión de videos en 1.567 ms de inferencia. Los dos controles evitaron la generación. Hubo cero llamadas a terceros y cero mensajes enviados. Es una observación individual. Para medir calidad se necesita la evaluación separada sobre el historial autorizado en la Mac del responsable. La prueba de capacidad de 14B se realiza aparte.

### Limitar el análisis a rutas concretas de un clon grande

Cuando el inventario local se trunca, elegí archivos confirmados relativos a la raíz. Incluí tanto el consumidor como los módulos donde se crean el cliente y las funciones auxiliares. La siguiente prueba identifica la misma llamada de la bandeja que el escaneo completo del ejemplo.

```sh
.venv/bin/python -m scripts.split_scan runs/bandeja-demo/repo --file kapso/drafts.py --file src/lib/env.ts
```

Se crea una vista temporal local con los objetos Git seleccionados, sin ejecutar archivos ni leer el árbol de trabajo. El informe conserva el SHA de origen y los identificadores de llamada de esa revisión. El análisis queda limitado a las rutas elegidas, con los mismos límites de tamaño. Requiere un clon independiente, sin enlaces ni almacenes compartidos. Una referencia a un modelo configurable necesita verificación con el responsable del despliegue.

### Comparar el transporte de los prefijos congelados

El canal HTTP negocia `compact-poll-v1` al registrarse el cliente. Ambos extremos conservan NXP1 para pares anteriores. El modo automático envía una representación de 16 bits solo si es posible reconstruir **todos** los bits del tensor FP32 original. Los demás tensores mantienen el formato completo. Los checkpoints conservan su formato original. Al entregar un resultado, la misma solicitud puede recibir la próxima operación durante un máximo de dos segundos. El coordinador ya puede consumir el resultado durante esa espera. Las operaciones de calibración y cierre se confirman por separado. Para desactivar ambas optimizaciones, iniciá el cliente o el coordinador con `NEXO_SPLIT_WIRE=legacy`.

```sh
export HF_HUB_OFFLINE=1
./nexo.sh test tests/test_pipeline_wire.py tests/test_pipeline_fast.py tests/test_pipeline_transport.py
.venv/bin/python -m scripts.split_jobs --rows 28 --tokens 310 --output runs/trafico-local.json
```

La última orden usa los pesos de Qwen3 4B a 4 bits ya disponibles. En una sola M4 de 24 GiB, dos procesos calcularon las capas 0–15 y 16–31 con el mismo lote sintético, por HTTP en loopback. Se excluye una fila de calentamiento. El tráfico suma los cuerpos de los mensajes del canal durante 28 filas. Los picos MLX incluyen carga y calentamiento.

| Modo | Bytes | Tiempo (s) | Tokens/s | Pico de las etapas (bytes) |
|---|---:|---:|---:|---:|
| Anterior | 266.733.196 | 23,057 | 376,47 | 1.581.064.328 y 1.364.975.752 |
| Automático | 133.402.992 | 23,072 | 376,21 | 1.581.064.328 y 1.364.975.752 |

Los SHA-256 de las salidas coincidieron para las dos etapas. Los 44.441.600 valores fueron finitos. El tráfico bajó 49,99 %. La diferencia de 16 ms en esta corrida no demuestra una mejora de tiempo local. Para medir el impacto en la VPN se necesita repetir con las mismas tres Mac, semilla, corpus, modelo y pasos, alternando los modos. Este ensayo mide los prefijos congelados. Excluye la actualización de LoRA en el sufijo.

### Volver a consultar un clasificador ya entrenado

`classify` comprueba la integridad del checkpoint en cada solicitud. En el perfil de 24 capas permite reutilizar la sesión hasta 30 s después del último uso. Al cambiar un participante, el nombre de nodo por sí solo no permite aceptar su resultado ni cerrar el nuevo proceso. Un cambio de sesión, pérdida del nodo o daño del checkpoint fuerza la retirada del modelo. Una predicción durante entrenamiento devuelve `fallback`. Antes de iniciar o reanudar un entrenamiento del motor se cierran los procesos de inferencia. El perfil de 14B se libera en cada consulta.

El ensayo físico original del clasificador en `754fe52` usó tres Mac, 160 ejemplos sintéticos, cortes en 8 y 16 y 20 pasos. El coordinador informó 161,3 s, 77,68 tokens/s y 480.283.613 bytes entre mensajes locales y remotos. La validación dio 14/40. La igualdad exacta que se observó con varios procesos de una Mac no se sostuvo entre chips. Ese ensayo usó la versión anterior del transporte.

En la Mac A se midió la ruta HTTP de administración con una copia del checkpoint de ese ensayo. La primera llamada tardó 1.583 ms. Las siguientes 20 solicitudes idénticas dieron p50 de 30,91 ms y p95 de 45,48 ms por rango superior. La respuesta se mantuvo idéntica y el umbral de 1 produjo `fallback`. Esta medición usa tres procesos locales, incluye la comprobación del checkpoint y excluye la VPN. Para repetir con una réplica propia del perfil de ocho capas por etapa, indicá la ruta de un archivo íntegro.

```sh
unset NEXO_SPLIT_NODES NEXO_SPLIT_CUTS NEXO_SPLIT_14B
export HF_HUB_OFFLINE=1
./nexo.sh test tests/test_pipeline_warm.py tests/test_pipeline_api.py
.venv/bin/python -m scripts.split_latency runs/replica-A-754fe52/247964c33a90*.nexo --count 20
```

La repetición del benchmark de entrenamiento de 20 pasos en una M4 produjo la misma pérdida de validación de 1,393242 y 14/40 aciertos en los tres casos. Estos tiempos de inferencia miden el paso por las etapas en el benchmark, sin la ruta administrativa anterior.

| Procesos locales | Entrenamiento (s) | Tokens/s | Bytes entre etapas | p50 / p95 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 13,68 | 848,24 | 0 | 32,15 / 34,50 |
| 2 | 12,81 | 906,00 | 84.768.768 | 34,25 / 36,01 |
| 3 | 13,41 | 865,18 | 169.537.536 | 36,34 / 38,42 |

### Control sintético de la bandeja antes del piloto privado

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.split_kora --output runs/prueba-creadores
HF_HUB_OFFLINE=1 ./nexo.sh test tests/test_pipeline_kora.py
```

Se preparan seis preguntas sobre guías ficticias, cuatro derivaciones y dos mensajes sin respuesta. El comando solo escribe en una carpeta nueva. `local.json` conserva borradores, tiempos y observaciones. `opus-prompts.json` identifica las mismas entradas por un hash conjunto. El script no llama a Opus. Si el responsable tiene respuestas autorizadas y verificadas, puede repetir en otra carpeta con `--opus archivo.json`, según el formato de `README.txt`. Para revisión ciega debe distribuir solo `blind.json` y conservar `key.json` separado hasta cerrar los votos.

En una M4 con Qwen3 4B a 4 bits, la carga llevó 2.062 ms. Las seis consultas a guías consumieron 1.657 tokens de entrada y 146 de salida, con p50 de 1.452,5 ms y p95 de 1.632 ms. Las seis incluyeron los conceptos pedidos. Cuatro cumplieron también el control de extensión y el resto de los filtros. Dos respuestas quedaron en una sola frase. En una respuesta marcada como válida, el modelo escribió «detalle» donde la guía decía «calendario». Es importante revisar los borradores además de los controles léxicos. Las seis derivaciones y abstenciones tomaron la ruta prevista sin inferencia. Las reglas de soporte, el volumen y los importes del negocio real quedan fuera de esta prueba.

### Presentar el ejemplo de Kora sin cargar pesos

Desde la raíz, con Python 3.9 o posterior, elegí un archivo de salida nuevo.

```sh
python3 -m scripts.split_showcase --recorded --output Kora.html
open Kora.html
```

Las flechas o las teclas 1, 2 y 3 recorren el hallazgo en el código, el borrador y la revisión. El HTML es autónomo. Reproduce la consulta ficticia «¿Cómo solicito la revisión de un video?» y dos controles. En la ejecución registrada sobre el repositorio sintético, el escaneo tardó 182 ms y encontró la llamada a Opus en `kapso/drafts.py:14`. Qwen3 4B a 4 bits generó el borrador en 1.567 ms (3.361 ms incluida la carga). No se llamó a Opus ni se envió el mensaje. Los tiempos corresponden a esa ejecución local. La prueba distribuida del 14B se mide aparte.

Para usar una medición propia, corré `HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.split_demo --output runs/kora-nueva --infer` con los pesos de 4B en caché. Luego ejecutá `python3 -m scripts.split_showcase runs/kora-nueva/result.json --output Kora-nueva.html`. El formato espera la pregunta, la guía y los controles del ejemplo sintético.

### Borrador distribuido de la bandeja después del ajuste 14B

Esta ruta opcional corresponde al motor generativo de Max en `7f9719c`. El clasificador de 24 capas tiene su propio ciclo de vida. Para el ensayo generativo, A usa `python -m nexo.drafts.worker14 --stage 0 --block-layers 6 --budget-mib 8192 --check`. B usa `python -m nexo.drafts.worker14 --stage 1 --budget-mib 4096 --check`. Para conectar desde disco, con margen para la etapa completa de B, reemplazá `--check` por `--url "$COORDINADOR_VPN"` e ingresá la clave en la terminal local. Si B necesita cargar por capas, usá el cliente de una capa de Martín. El verificador estándar de B dimensiona las cuatro juntas.

En C, después de que `train14.tune` publique el checkpoint, conservá los dos clientes, el bloqueo de entrenamiento y el tokenizer del ajuste. Pasale al generador el hash devuelto por el entrenamiento. Para un checkout separado del motor, extraé solo `nexo/pipeline/guide_decode.py` con `git show` a un directorio temporal y usá `from guide_decode import demo` con ese directorio en la ruta de importación.

```python
from nexo.pipeline.guide_decode import demo

result = await demo(hub, tokenizer, output, metrics["manifest_sha256"],
                    budget_bytes=metrics["budget_bytes"], block_layers=4, max_passes=6)
```

Las etapas 0–26 y 27–30 reciben una secuencia por pasada. La última Mac procesa 31–43 por grupos, libera esos pesos y carga 44–47 con LoRA y la cabeza de salida. La guía breve ficticia dice «En Contenido, elegí el video y tocá Solicitar revisión». El borrador tiene un máximo de 24 tokens incluido el fin de respuesta y diez minutos para generarlo. El cierre espera que se liberen los tensores en uso. La máscara causal permite verificar la propuesta en paralelo. Solo se aceptan decisiones del modelo hasta la primera discrepancia y se descarta el resto. Con `window=0, max_passes=24` se obtiene la referencia token por token. El redondeo BF16 puede afectar decisiones muy parejas. Si se pierde una etapa, cambia el checkpoint o se alcanza el límite sin fin de respuesta, no se devuelve un borrador parcial.

`result` incluye el texto sin enviar, tiempos, pasadas, tokens aceptados, bytes y picos MLX. Los picos de A y B incluyen el historial de esos procesos. El de C cubre las pasadas del borrador. La prueba CPU con 48 capas diminutas BF16 verificó los mismos identificadores que el modelo entero después de tres pasos de LoRA. Las pruebas con un predictor simulado también comparan 150 secuencias con la referencia. Estos controles no miden el tiempo ni la calidad del 14B físico.

### Resultado físico del 13 de diciembre de 2026

Tres Mac conectadas por Tailscale completaron el recorrido de Qwen2.5 14B Instruct BF16 de la bandeja. El cliente base fue `7f9719c` y la revisión del modelo fue `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`. A y B procesaron prefijos congelados y C ajustó LoRA sobre los últimos bloques. Para presentar la medición de capacidad junto al ejemplo independiente de 4B, ejecutá lo siguiente en la raíz.

```sh
python3 -m scripts.split_showcase --recorded --three-macs --output Kora-tres-Mac.html
open Kora-tres-Mac.html
```

| Equipo | Capas inclusivas | Bytes de pesos asignados | Ejecución |
|---|---|---:|---|
| A | 0–26 | 16.421.640.192 | Bloques de 6 capas, presupuesto de 8.192 MiB, mínimo calculado con reserva de 5.660 MiB |
| B | 27–30 | 2.202.148.864 | Archivo 5, una capa por vez, pico MLX comunicado de 544,96 MiB |
| C | 31–47 | 10.916.278.272 | Coordinador, procesamiento en grupos y ajuste de LoRA en las capas 44–47 |

El índice fija **29.540.067.328 bytes**, o 27,51 GiB, frente a los 24 GiB físicos medidos en A. Para verificarlo, sumá los pesos asignados de la tabla y compará con `sysctl -n hw.memsize`. Los cinco archivos completos verificados en A sumaban 19.850.774.144 bytes porque algunos incluyen tensores de otra etapa. La carga por grupos evita materializar el modelo entero. La comparación de memoria supone todos los pesos BF16 residentes a la vez. Quedan fuera las variantes cuantizadas y la ejecución individual leyendo por grupos.

El cliente B registró 10 resultados aceptados entre las 16:14:53 y las 16:19:27 ART. Los 274 s miden el intervalo entre la primera y la última aceptación. El conjunto tenía 8 entradas sintéticas de entrenamiento y 2 de validación. A las 16:22 el coordinador confirmó los 24 pasos, 16 tensores LoRA modificados y el adaptador verificado con prefijo de hash `3e91957cdf35`. El tiempo total informado fue 451,691 s. Esta corrida mide capacidad. El servidor de prueba de Max y los lanzadores específicos de B y C se ejecutaron en sus respectivas Mac. Para repetir el perfil de memoria exacto se necesitan esas variantes. El coordinador confirmó el ajuste de las últimas cuatro capas e integró la verificación de propuestas de la guía con su propia función de predicción.

**Inferencia tras el ajuste.** La primera conexión se interrumpió antes de que C recibiera la salida de B. Los clientes volvieron a conectarse al mismo coordinador y usaron el adaptador verificado. El borrador largo se interrumpió por presión de memoria en C y el breve alcanzó el límite de tiempo. Ninguno produjo un texto completo en esta prueba. El ejemplo de la pantalla 2 sigue siendo el registro independiente de 4B.

Entre las 16:26:12 y las 16:38:56, A calculó 15 pasadas. La mediana fue 29,66 s, el p95 por rango más próximo fue 30,93 s y el pico MLX fue 4.910.542.896 bytes (4,57 GiB). Se midió cada llamada local al controlador con reloj monotónico, desde que recibió el tensor hasta que devolvió el resultado. Estos tiempos excluyen la red y las demás Mac. Una respuesta puede requerir varias pasadas. Para reproducir, medí el tiempo alrededor de `Handler.execute` del cliente A en `7f9719c` y conservá solo la duración y `peak_bytes` sin registrar tokens, activaciones ni cabeceras.

### Entregar los pesos del ajuste sin imponer dónde ejecutar la inferencia

El ajuste se conserva como adaptador. Quien lo recibe necesita el modelo base `Qwen/Qwen2.5-14B-Instruct`, la revisión `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, el tokenizer y la misma plantilla de conversación del ajuste. El directorio exportado contiene las matrices entrenadas y la referencia a la base. No incluye los 29.540.067.328 bytes del modelo base. Para funcionar sin conexión hay que preparar esa revisión en el destino y verificar los ocho hashes indicados en `bundle.json`. La referencia del tokenizer designa el publicado por el modelo base. El responsable del ajuste debe contrastarla con el tokenizer que usó.

En la Mac propietaria del checkpoint, `CHECKPOINT` es el directorio publicado por el ajuste y `MANIFEST_SHA256` es el digest **completo** devuelto por `train14.tune` en `metrics["manifest_sha256"]`. Conservá ese digest por separado. El prefijo mostrado en la presentación es insuficiente.

```sh
export HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.split_export14 export "$CHECKPOINT" \
  --manifest-sha256 "$MANIFEST_SHA256" --output runs/entrega-14b
.venv/bin/python -m scripts.split_export14 verify runs/entrega-14b \
  --bundle-sha256 "$BUNDLE_SHA256"
```

Usá en la segunda orden el `bundle_sha256` que imprimió la primera. Conservá ese valor en un canal independiente de la carpeta entregada. El comando escribe solo en un destino nuevo con permisos privados. Trabaja con los 16 tensores LoRA y descarta los metadatos arbitrarios. No agrega pesos, claves, mensajes ni activaciones al repositorio. Conservá el checkpoint original para la recuperación del ensayo. La copia exportada es para inferencia.

- `mlx/` contiene `adapters.safetensors` y `adapter_config.json`. Para MLX-LM usá la ruta de este directorio como `adapter_path` con la base local correspondiente.
- `peft/` contiene `adapter_model.safetensors` y su configuración según el [formato de checkpoints de PEFT](https://huggingface.co/docs/peft/developer_guides/checkpoint). Aplicá `PeftModel.from_pretrained(base, ruta_peft, is_trainable=False)` sobre la base correspondiente en el entorno elegido.
- `bundle.json` fija la revisión, las capas, los hashes de la base, las cuatro piezas exportadas y la huella del manifiesto de entrenamiento. La verificación compara todas las matrices de ambas variantes.

MLX multiplica la actualización por ocho. La conversión transpone A y B, conserva FP32 y usa rango 8 y alfa 64 para conservar el factor [alfa/rango](https://huggingface.co/docs/peft/package_reference/lora). Afecta únicamente a las proyecciones Q y V de las capas 44–47. Las pruebas de CPU usan matrices sintéticas de las dimensiones reales. Se cotejan las ocho actualizaciones de proyección con tolerancia absoluta y relativa de 2 × 10⁻⁵ para admitir redondeo FP32 por orden de producto. Las matrices serializadas se comparan exactamente. Para aceptar un despliegue hay que cargar el adaptador real en el motor de destino y cotejar logits y respuestas de control con el mismo tokenizer y plantilla. Esta prueba de formato no certifica la equivalencia de un motor de inferencia.

```sh
HF_HUB_OFFLINE=1 ./nexo.sh test tests/test_pipeline_export14.py
```

El coordinador confirmó la exportación privada del checkpoint real de 24 pasos con el comando de `98eae15`. Se verificaron los 16 tensores de las capas 44–47 en MLX y PEFT. La Mac de Max conserva el archivo MLX con huellas independientes y la revisión del tokenizer. La inferencia en PEFT quedó pendiente. En la presentación con `--three-macs`, la tecla 4 muestra el reparto y la 5 muestra la entrega. El HTML no contiene matrices, conversaciones reales ni credenciales.

### Recepción de la copia privada de MLX

La máquina que recibe el ZIP también puede crear las dos carpetas de inferencia. No hace falta descomprimir el archivo manualmente. Este comando acepta el formato de cinco archivos usado por el coordinador. El SHA-256 esperado se toma de la constancia que entrega el remitente. Contrastalo por un canal independiente si necesitás autenticar la procedencia.

```sh
export HF_HUB_OFFLINE=1
ARCHIVE="$HOME/Downloads/Adaptador 14B.zip"
EXPECTED="$(awk 'NR==1 {print $1}' "$ARCHIVE.sha256")"
.venv/bin/python -m scripts.split_export14 from-zip "$ARCHIVE" \
  --archive-sha256 "$EXPECTED" --output runs/recibido-14b
```

En la recepción física se verificaron el hash exterior y los cuatro hashes internos. La huella de `tokenizer.json` coincidió con la revisión publicada de Qwen. Se repitió la conversión del archivo real en un directorio temporal y se obtuvieron las cuatro piezas idénticas byte a byte. En cuatro vectores FP32 de control por proyección (semilla 2026), la diferencia absoluta máxima entre las ocho actualizaciones de las dos representaciones fue cero. Esto comprueba el adaptador en forma aislada. Las activaciones y la salida del modelo completo requieren una prueba adicional en destino.

El manifiesto entregado registró 357 tokens de entrenamiento y un pico de 1.196.653.632 bytes MLX en C. Las capas congeladas se leyeron en grupos de dos y se ajustaron las cuatro finales. En las dos entradas de validación del ajuste la pérdida pasó de 7,7457 a 0,5891. La evaluación posterior de continuaciones utiliza otro conjunto.

### Comparación de continuaciones del 14B

El corte que Max confirmó a las 16:49 ART incluyó 9 de las 16 consultas sintéticas previstas. Para cada token se dio el prefijo correcto de referencia y se comparó la primera opción con el siguiente token esperado. El 14B base acertó 25 de 109 (22,9 %) y el ajustado 55 de 109 (50,5 %). La pérdida media por token fue 8,1546 y 2,0104 respectivamente. Cuando la tarea solo exigió elegir la palabra correcta frente a una alternativa, ambas versiones acertaron 9/9. Son datos parciales de predicción condicionada. No permiten cuantificar la calidad de una conversación libre ni comparar con Opus.

La tecla 6 de la presentación `--three-macs` muestra la comparación. Los contadores de pasadas locales y de mensajes aceptados no sirven para inferir el número de consultas evaluadas. La Mac A calculó 16 pasadas en la última sesión de evaluación y el coordinador cerró la conexión a las 16:55:13. Se necesitan los contadores del coordinador para informar el resultado completo.
