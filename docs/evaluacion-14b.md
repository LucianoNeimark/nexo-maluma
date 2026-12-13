# Evaluar Qwen2.5 14B en tres Mac

El coordinador ajusta LoRA sobre 8 ejemplos ficticios y valida con 2 más. La opción `--evaluate` incorpora otras 16 consultas sin guía sobre la aplicación ficticia Nube. La opción `--short-demo` pide un borrador breve con guía. Al combinar ambas, se guardan primero las 16 comparaciones. Así, una interrupción de la generación deja intacto el informe. Todas las consultas son fijas y están separadas de las conversaciones de soporte.

## Preparación

Cada Mac necesita los archivos verificados de su etapa del modelo BF16, configuración e índice en `.cache/qwen14-bf16`. Usá la revisión de `nexo.pipeline.large.QWEN14`. La coordinadora también necesita el tokenizador de la misma revisión. El proceso valida el SHA-256. Activá la VPN y elegí una clave compartida por un canal privado. El coordinador lee `NEXO_TOKEN` del entorno y los clientes pueden pedirla en la terminal.

| Mac | Capas | Trabajo |
| --- | --- | --- |
| A | 0–26 | Convierte los tokens en activaciones. |
| B | 27–30 | Procesa las activaciones de A. |
| C | 31–47 | Coordina, ajusta las capas 44–47 y evalúa el adaptador. |

Los presupuestos de los comandos son ejemplos en MiB. Medí la memoria disponible y ejecutá primero ambos clientes con `--check` en lugar de `--url` y su valor. Si la comprobación falla, ajustá la distribución o liberá memoria. Un equipo puede tener suficiente RAM instalada y poca RAM disponible para MLX.

## Iniciar

En las tres terminales, configurá `IP_C` con la dirección de la coordinadora dentro de la VPN. En C, desde la raíz del repositorio, elegí un directorio de salida y una señal que no existan todavía.

```sh
umask 077
.venv/bin/python -m nexo.drafts.cluster14 --bind "$IP_C" --port 8766 \
  --output runs/ensayo14 --start-file runs/ensayo14.go --steps 24 \
  --adaptive --budget-mib 6500 --short-demo --evaluate
```

En A, ejecutá un único cliente.

```sh
.venv/bin/python -m nexo.drafts.worker14 --stage 0 --block-layers 6 \
  --budget-mib 8192 --url "http://${IP_C}:8766"
```

En B, con el archivo local de la etapa, ejecutá un único cliente.

```sh
.venv/bin/python -m nexo.drafts.worker14 --stage 1 \
  --budget-mib 4096 --url "http://${IP_C}:8766"
```

Cuando `runs/ensayo14/status.json` indique `physical_ready: true`, usá otra terminal en C para iniciar el trabajo y mantené las dos máquinas conectadas hasta que termine la evaluación.

```sh
touch runs/ensayo14.go
```

## Cómo interpretar los archivos de salida

- `status.json` registra el entrenamiento. `active_ms` excluye la espera inicial y la descarga. Los picos MLX son por proceso. Las capas se leen por bloques, así que el tamaño total de los pesos no prueba un número mínimo de equipos.
- `adapter/manifest.json` identifica el adaptador. Verificá su SHA-256 contra `metrics.manifest_sha256` de la corrida original.
- `preview.json` registra la generación con guía. Solo un estado `completed` con cierre del modelo es un borrador completo. Las palabras propuestas por la guía se aceptan si el modelo predice esos mismos tokens.
- `evaluation.json` se guarda tras cada caso. Las 16 consultas se agrupan en ocho pares. Cada par invierte la palabra correcta y el distractor para reducir el efecto de la frecuencia de cada término. Las opciones no se presentan en la pregunta. El modelo recibe el prefijo correcto de la respuesta y se comparan las probabilidades de las dos continuaciones en la posición en que difieren.
- `base.correct` y `tuned.correct` cuentan preferencias estrictas. `pairs_correct` cuenta pares con dos aciertos. `nll` es la pérdida media por token de las respuestas de referencia, incluido el cierre. `top1_tokens` cuenta posiciones donde el token de referencia fue el más probable. Todas estas métricas usan los tokens de referencia anteriores. La generación libre se mide por separado.

La prueba se limita a la aplicación ficticia y a los formatos indicados. No mide calidad de atención a clientes, equivalencia con otro proveedor, velocidad frente a una Mac ni ahorro neto.

## Conservar el adaptador MLX

Guardá el SHA-256 de `status.json` al finalizar el ajuste y el valor de `metrics.manifest_sha256` por separado. Para crear un ZIP reproducible en una carpeta privada, usá las dos huellas guardadas como referencia.

```sh
umask 077
.venv/bin/python -m scripts.export_draft14 runs/ensayo14 runs/entrega14 \
  --status-sha256 "$STATUS_SHA256" --manifest-sha256 "$MANIFEST_SHA256"
(cd runs/entrega14 && shasum -a 256 -c 'Adaptador 14B.zip.sha256')
```

El ZIP incluye solo el adaptador MLX, su configuración, el manifiesto original, las huellas y una ficha con la revisión base y la referencia del tokenizador. La herramienta verifica también la copia extraída. El modelo base se obtiene por separado. Para cotejar el ZIP en otra máquina, conservá su huella por un canal independiente.
