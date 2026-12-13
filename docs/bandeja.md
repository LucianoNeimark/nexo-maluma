# Bandeja de soporte · Qwen3 4B

La [bandeja local](http://127.0.0.1:8788/bandeja/) genera borradores para revisión humana a partir de una guía de creadores. Podés comparar el modelo base, un ajuste LoRA convencional y otro por capas. Cada consulta se resuelve en la coordinadora. No hay envío de mensajes, consultas a cuentas de clientes ni llamadas a un proveedor de IA.

## 1. Preparar cada Mac

Desde la raíz de Nexo, en macOS con Apple Silicon y Python 3.12 nativo, usá la misma revisión de Nexo en todos los equipos. La instalación inicial necesita conexión. El segundo comando descarga y verifica los archivos de `mlx-community/Qwen3-4B-Instruct-2507-4bit`.

```sh
./nexo.sh setup
.venv/bin/python -m nexo.drafts.weights
export HF_HUB_OFFLINE=1
```

## 2. Crear una guía ficticia en la coordinadora

Los próximos comandos usan una carpeta de ensayo nueva. Si ya existe `runs/local/drafts`, elegí otro valor de `NEXO_RUNS` dentro de `runs/`. Conservá la misma terminal para los pasos 2 a 4.

```sh
umask 077
export NEXO_RUNS=runs/local NEXO_DRAFT_BRAND=Taller
unset NEXO_DRAFT_SHARE_SHA256
D="$NEXO_RUNS/drafts"
mkdir -p "$NEXO_RUNS"
mkdir "$D"
export NEXO_DRAFT_REPO="$PWD/$D/guias"
git init -q "$NEXO_DRAFT_REPO"
mkdir -p "$NEXO_DRAFT_REPO/kapso/knowledge"
cat > "$NEXO_DRAFT_REPO/kapso/knowledge/creator-faq.json" <<'JSON'
[{"slug":"revision","audience":"CREATOR","title":"Revisión de videos",
  "content":"Para pedir la revisión de videos, abrí Taller y elegí Solicitar revisión."}]
JSON
git -C "$NEXO_DRAFT_REPO" add kapso/knowledge/creator-faq.json
git -C "$NEXO_DRAFT_REPO" -c user.name=Demo -c user.email=demo@example.invalid \
  commit -qm "Guía ficticia" --no-gpg-sign
export NEXO_DRAFT_REF="$(git -C "$NEXO_DRAFT_REPO" rev-parse HEAD)"
```

Con una fuente propia autorizada, apuntá `NEXO_DRAFT_REPO` al clon local y fijá `NEXO_DRAFT_REF` al SHA completo que contiene ese JSON. Se leen los artículos `CREATOR` del commit. El modelo que figure en `src/lib/env.ts`, si existe, es una referencia del código y puede diferir del desplegado. `NEXO_DRAFT_BRAND` es opcional.

## 3. Preparar ejemplos y comparar en una Mac

Cada fila combina el identificador de la guía, una consulta sintética y un borrador revisado. Usá preguntas distintas para entrenamiento, validación y evaluación. El límite por ejemplo es de 2048 tokens, incluyendo guía, instrucciones, respuesta y cierre. Este ejemplo mínimo sirve para verificar el recorrido. Para probar sólo la base podés saltar al paso 4. El ajuste por capas necesita el corpus y puede ejecutarse sin el ajuste convencional.

```sh
cat > "$D/curated.json" <<JSON
{"sha":"$NEXO_DRAFT_REF",
 "train":[["revision","¿Dónde pido una revisión?","Abrí Taller y elegí Solicitar revisión."]],
 "valid":[["revision","¿Cómo solicito la revisión de videos?","Entrá en Taller. Elegí Solicitar revisión."]]}
JSON
.venv/bin/python -m nexo.drafts.corpus --input "$D/curated.json" --output "$D/data"
.venv/bin/python -m nexo.drafts.finetune \
  --model .cache/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b \
  --data "$D/data" --output "$D/adapter" --steps 20

cat > "$D/eval.json" <<'JSON'
{"cases":[
  {"question":"¿Cómo pido la revisión de un video?","action":"reply","groups":[["Taller"],["Solicitar revisión"]]},
  {"question":"Quiero hablar con un asesor","action":"handoff"},
  {"question":"Muchas gracias","action":"no_reply"}]}
JSON
.venv/bin/python -m nexo.drafts.evaluate --input "$D/eval.json" --data "$D/data"
```

El evaluador compara `base` y `lora`. Exige al menos una frase de cada grupo, controla las derivaciones sin inferencia y muestra medianas e índices fallidos desde 1. Revisá los borradores contra las fuentes. Estos chequeos léxicos y la pérdida de validación por sí solos no demuestran calidad equivalente a otro modelo ni ahorro en producción.

## 4. Probar tres procesos en una Mac

```sh
./nexo.sh server --nodes 1 --port 8788
```

Abrí [Bandeja](http://127.0.0.1:8788/bandeja/), elegí escribir otra consulta y probá «¿Cómo pido la revisión de un video?». Usá **Entrenar en esta Mac** para ejecutar 20 pasos en tres procesos. Cuando termine, elegí **LoRA por capas** y **Generar borrador**. Desplegá **Guía consultada** para revisar la fuente.

También podés controlar el entrenamiento desde otra terminal de la coordinadora.

```sh
api=http://127.0.0.1:8788/api/drafts
bandeja_post() {
  curl --noproxy '*' -fsS "$api/$1" -H 'X-Nexo: 1' -H 'Content-Type: application/json' -d "$2"
}
curl --noproxy '*' -fsS "$api/status"
bandeja_post train '{"mode":"local_processes","steps":20}'
curl --noproxy '*' -fsS "$api/training"
```

Repetí el último comando hasta ver `completed` o `failed`. Con `completed`, probá el nuevo adaptador. Si recibís HTTP 409, esperá a que termine la tarea en curso.

```sh
bandeja_post reply '{"variant":"split","text":"¿Cómo pido la revisión de un video?"}'
```

`result.accion` indica `reply` para un borrador, `handoff` para intervención humana o `no_reply` para un saludo o agradecimiento. Compará con `excerpt` y revisá `audit.variant`, los tokens y los tiempos. Los filtros pueden equivocarse. La consulta admite hasta 500 caracteres.

La etapa 0 calcula las capas 0–15 y la 1 procesa las capas 16–31. Ambas están congeladas. La coordinadora usa sus activaciones para ajustar LoRA de rango 8 sobre Q y V en las capas 32–35. Sólo la respuesta y su cierre contribuyen a la pérdida. Las tres etapas locales comparten una Mac. La generación posterior carga el modelo completo y el adaptador elegido en la coordinadora.

## 5. Opcional · distribuir el ajuste entre tres Mac por VPN

El intercambio está desactivado de fábrica. **La etapa 0 recibe tokens reversibles que incluyen la guía, la pregunta y la respuesta.** Las activaciones de la etapa 1 también son sensibles. Usá sólo datos autorizados para esos equipos, una VPN cifrada y una clave temporal. Mantené corpus, credenciales, pesos y adaptadores fuera de Git y de los chats.

1. En la coordinadora, detené el servidor local con Ctrl+C. Revisá los archivos `train.jsonl` y `valid.jsonl` de `$D/data`. Para habilitar ese corpus, fijá la huella del manifiesto que contiene sus hashes. Reemplazá la IP de ejemplo por la IP privada de la coordinadora en las tres Mac.

```sh
export NEXO_DRAFT_SHARE_SHA256="$(shasum -a 256 "$D/data/source.json" | awk '{print $1}')"
unset NEXO_TOKEN
./nexo.sh server --nodes 0 --port 8788 --vpn-ip 100.90.0.1 --vpn-port 8766
```

2. La terminal de la coordinadora muestra una clave efímera. Mantenela fuera de la pantalla compartida. En cada Mac auxiliar completá la instalación, ejecutá `unset NEXO_TOKEN` y usá **una** de las dos líneas. Ingresá la clave cuando se pida. Estos clientes son específicos de la bandeja.

```sh
# Primera Mac auxiliar
.venv/bin/python -m nexo.drafts.worker --stage 0 --url http://100.90.0.1:8766
# Segunda Mac auxiliar
.venv/bin/python -m nexo.drafts.worker --stage 1 --url http://100.90.0.1:8766
```

3. Cuando ambos clientes estén conectados, usá la terminal de control del paso 4. El modo físico exige tres identificadores de arranque distintos declarados por los equipos.

```sh
bandeja_post train '{"mode":"physical_macs","steps":20}'
curl --noproxy '*' -fsS "$api/training"
```

Verificá `completed`, `mode`, `step` y `transfer_bytes` antes de presentar resultados. Un intento incompleto conserva el adaptador anterior. Para volver al uso local, detené los clientes y el servidor con Ctrl+C, ejecutá `unset NEXO_DRAFT_SHARE_SHA256` y repetí el paso 4.

En cualquiera de los modos podés repetir el comando del evaluador del paso 3 con `--variant split` para contrastar la base con el último ajuste por capas. Esperá a que termine cualquier otra tarea de GPU. El límite de este piloto es de 128 ejemplos por partición y 65.536 tokens entre ambas.

## 6. Medir dos Mac, tres Mac y una referencia local

La coordinadora admite los clientes de borradores de la revisión `12b9a21`. Usá la misma revisión de los pesos y el mismo manifiesto para todas las mediciones. El panel local permite consultar las etapas disponibles sin publicar sus identificadores. La columna de etapas indica qué índices deben aparecer en `remote_stages` de `GET /api/drafts/training`.

| Modo solicitado | Etapas remotas | Dónde se calcula el prefijo congelado | Dónde se ajusta LoRA |
|---|---|---|---|
| `local_processes` | Ninguna necesaria | Dos procesos locales | Coordinadora |
| `physical_pair` | Solo 0 o solo 1 | Una Mac auxiliar y un proceso local que termina antes del ajuste | Coordinadora |
| `physical_macs` | 0 y 1, con `physical_ready=true` | Una Mac auxiliar por etapa | Coordinadora |

El modo remoto se elige de forma explícita en la API. Si cambia el equipo al preparar los datos, el ajuste falla y se conserva el adaptador anterior. Los identificadores de arranque los informan los clientes. El transporte requiere equipos de confianza. La transferencia incluye mensajes y tensores de los dos prefijos, también el tráfico local cuando corresponde.

Para medir una pareja, con la fuente ficticia del apartado 5 y un solo cliente de borradores en la VPN, usá el siguiente comando y seguí la ejecución con el segundo.

```sh
bandeja_post train '{"mode":"physical_pair","steps":20}'
curl --noproxy '*' -fsS "$api/training"
```

Cuando el estado sea `completed`, guardá el valor de `elapsed_ms` y la carpeta que indica `active-split`. Repetí con `physical_macs` cuando se conecten los dos clientes. La versión convencional del apartado 3 tiene que usar idéntico corpus, semilla y número de pasos. Medí en milisegundos desde la carga del modelo hasta guardar el adaptador en ambos casos. Con los tiempos reales en `SINGLE_MS` y `SPLIT_MS`, usá el comparador.

```sh
PARENT="$D/split-$(cat "$D/active-split")"
.venv/bin/python -m scripts.compare_drafts \
  --single "$D/adapter" --split "$PARENT" \
  --single-ms "$SINGLE_MS" --split-ms "$SPLIT_MS"
```

El comparador verifica los hashes, la configuración, las formas y los 16 tensores entrenables. Reporta la diferencia máxima absoluta y la pérdida de validación. Un pico mide las asignaciones de MLX de un proceso. Los picos no incluyen toda la RAM de cada Mac. No se suman para estimar consumo físico. Conviene usar procesos recién iniciados para cada comparación. Las etapas congeladas se calculan una vez por ejemplo y se reutilizan en las siguientes épocas. Esta optimización también se puede usar en una Mac. Para aislar el efecto de la red, compará el modo físico con `local_processes`.

## 7. Continuar con ejemplos privados en la coordinadora

Conservá la ruta `PARENT` de la corrida sintética y su `manifest_sha256.split` del comparador. Para una segunda fuente, prepará en otra carpeta el corpus privado como en el apartado 3, sin habilitar la VPN. Verificá que `NEXO_DRAFT_REPO` y `NEXO_DRAFT_REF` apunten a la guía usada para esos ejemplos. El ajuste privado parte de los 16 tensores verificados, reinicia Adam y guarda un adaptador nuevo con las métricas y la procedencia de ambas pasadas. Requiere que la base cuantizada completa quepa en la coordinadora.

```sh
unset NEXO_TOKEN NEXO_DRAFT_SHARE_SHA256 NEXO_DRAFT_PILOT_RUN
export HF_HUB_OFFLINE=1
export NEXO_RUNS=runs/privado
D="$NEXO_RUNS/drafts"
ID="$(.venv/bin/python -c 'import uuid; print(uuid.uuid4().hex)')"
.venv/bin/python -m nexo.drafts.continue_local \
  --parent "$PARENT" --parent-sha256 "$PARENT_SHA256" \
  --data "$D/data" --output "$D/split-$ID" --steps 20
```

Para revisar el candidato sin modificar `active-split`, arrancá un panel de solo lectura. Comprobá en `GET /api/drafts/status` el origen, `split_sha256`, `parent_mode`, `parent_steps` y `split_steps`. En cada borrador generado, `audit.adapter_sha256` identifica el ajuste utilizado. Las derivaciones sin inferencia no tienen hash de adaptador.

```sh
export NEXO_DRAFT_PILOT_RUN="$ID"
./nexo.sh server --nodes 1 --port 8788
```

Para salir, detené el proceso y usá `unset NEXO_DRAFT_PILOT_RUN`. El piloto bloquea nuevos entrenamientos de borradores y rechaza una configuración que habilite compartir el corpus. El cambio solo afecta al generador de borradores del panel local.
