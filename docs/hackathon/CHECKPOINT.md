# Nexo · Checkpoint del 13 de diciembre de 2026

**Corte de las 13:48 ART.** El equipo ya puede mostrar una clasificación entrenada con tres Mac, retirar un participante, retomar desde un checkpoint y revertir la integración de ejemplo. También puede generar borradores de soporte con un Qwen3 de 4B entrenado en tres procesos locales. **La próxima prueba es repartir las capas entre tres Mac físicas.**

Código evaluado en `7835895`. Integra la bandeja de `0530fa6` y los cambios de `main` hasta `0de13bd`, incluido el mapa de nodos y el uso del conjunto de prueba sólo después de calibrar el clasificador. Incluye [coordinación y recuperación](../recuperacion.md), [producto](../producto.md), [Empresas](../../empresas/README.md), [capas](../pipeline.md) y [bandeja](../bandeja.md). El código está separado de los pesos, las guías privadas, los adaptadores entrenados y las credenciales. Las métricas históricas corresponden a las versiones que figuran en cada ensayo.

**Verificación del código integrado.** En la M5 pasaron 582 pruebas y 22 subpruebas en 137,39 s, sin omisiones. Para repetir la corrida con los pesos locales preparados según las guías y la GPU disponible, ejecutá desde la raíz del repo lo siguiente.

```sh
HF_HUB_OFFLINE=1 NEXO_E2E=1 NEXO_LAB_E2E=1 NEXO_DRAFT_E2E=1 ./nexo.sh test -rs
```

## Qué podemos demostrar

| Hito del [roadmap](../../ROADMAP.md) | Estado | Evidencia y límite |
|---|---|---|
| Federación por VPN | Probado en tres Mac | M5, M1 Pro y M4. Ocho rondas con 160 ejemplos sintéticos por ronda. Cada equipo carga la base de 0,5B completa y se reparten los ejemplos. |
| Checkpoints y relevo de un nodo | Probado en tres Mac | Al retirar un nodo por API en la ronda 4 se aceptaron tres particiones de cuatro intentos. Se retomó desde la ronda 5 tras interrumpir la 6. Validación de 36/40 con y sin relevo. Las matrices finales difirieron entre chips. |
| Cambio de coordinadora | Probado en una Mac | Exportación cifrada, importación y restauración en otro proceso. Queda transferir el liderazgo entre equipos físicos y confirmar que sólo uno escribe. |
| GitHub → Play → cambio reversible | Probado en el ejemplo | Escaneo de Python y TypeScript, oportunidad, entrenamiento, evaluación, sombra y reversión. En la prueba final de clasificación sobre tres Mac hubo 15/40 en la base, 35/40 con LoRA y 36/40 con el simulador. El archivo original se recuperó byte por byte. |
| Clasificación por capas · Qwen2.5 0,5B | Probado en una Mac | Dos y tres etapas igualaron la referencia durante 100 pasos. Hay propagación de gradientes, checkpoints y reanudación. A y C seguían desconectadas del motor por capas al hacer el corte. |
| Generación por capas · Qwen3 4B | Probado en una Mac | Tres procesos. Dos calculan las capas congeladas 0–15 y 16–31. En la coordinadora se entrena LoRA en 32–35. El panel completó 20 pasos en 21,4 s. Los 16 tensores LoRA coincidieron exactamente con el ajuste completo. La inferencia carga el modelo completo en la coordinadora. |
| Modelo mayor que la memoria individual | Pendiente | Para 14B BF16 se verificaron configuración, índice y presupuesto teórico. Falta entrenar con los pesos reales y medir memoria, tráfico, latencia y recuperación. |
| Sustitución del proveedor | Pendiente | Hace falta comparar con el proveedor real sobre ejemplos independientes, revisar errores, medir costo por caso resuelto y ensayar la vuelta al proveedor. No se cambió tráfico de producción. |

## Dos recorridos para la presentación

1. **Clasificación distribuida.** En Repository, seleccionar el ejemplo de soporte, datos sintéticos, FedAvg y Play. Verificar una participación por equipo. Mostrar Stop y Resume desde la última ronda confirmada. Evaluar y probar Shadow mode y Roll back en la copia. [Pasos y ensayos físicos](../recuperacion.md).
2. **Borradores de soporte.** En la [bandeja de la coordinadora](http://127.0.0.1:8775/bandeja/) elegir **Primeras publicaciones**, generar con LoRA por capas y desplegar la guía. Después probar **Reclamo de pago** para ver la derivación. **Entrenar en esta Mac** ejecuta tres procesos locales. Para reproducirlo fuera de la coordinadora hay una [guía ficticia](../bandeja.md).

El generador usó 35 guías locales, 20 ejemplos sintéticos de entrenamiento y 4 de validación. La pérdida de validación bajó de 2,64 a 1,19. En 8 preguntas diferentes sobre las mismas guías, tanto la base como el ajuste pasaron 7 chequeos de conceptos. El ajuste omitió una zona horaria y el filtro retuvo la respuesta. Los 6 controles se resolvieron sin invocar el modelo. Son pruebas de funcionamiento. Queda evaluar calidad con revisión humana independiente.

La bandeja sólo propone borradores. La generación se comprobó con conexiones salientes bloqueadas. La API rechaza destinatarios y campos de envío. El intercambio de los ejemplos del generador por VPN está deshabilitado en la demo. La primera etapa remota recibiría tokens reversibles. Para el ensayo físico usen el corpus ficticio y mantengan los datos privados en la coordinadora.

## Siguiente ensayo en equipo

| Responsable | Acción propuesta | Criterio de cierre |
|---|---|---|
| Max | Mantener la coordinadora B con `NEXO_SPLIT_NODES=A,local,C`. Comprobar los tres puestos antes de iniciar una época sintética. | `metrics.mode=physical_macs`, `status=completed`, paso 20, checkpoint, pérdida, bytes y tiempo registrados. |
| Luciano | Conectar el cliente de clasificación `scripts.split_worker` como A. Comprobar la réplica y preparar el ensayo de corte de etapa. | La réplica se verifica y una etapa puede recuperarse desde el último paso confirmado. |
| Martín | Conectar el cliente de clasificación como C. Verificar Play, evaluación, bloqueo de corridas simultáneas y reversión del ejemplo. | El panel muestra el motor correcto, se puede clasificar y el ejemplo vuelve al estado inicial. |

Los roles A y C son del clasificador. La aplicación Nexo Nodo participa en FedAvg y por sí sola no cubre esas etapas. Desde la misma revisión en las tres Mac, con `./nexo.sh setup` completado, VPN conectada y Max en B, cada participante usa su línea. Reemplazar la IP de ejemplo por la privada de B. La clave se pide en la terminal.

```sh
# Luciano
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.split_worker --name A --url http://100.90.0.1:8766 --replica-dir runs/replica-A
# Martín
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.split_worker --name C --url http://100.90.0.1:8766 --replica-dir runs/replica-C
# Max, sólo lectura en el panel local
curl --noproxy '*' -fsS http://127.0.0.1:8775/api/pipeline/state
```

Seguir la [guía del motor por capas](../pipeline.md#prueba-física-por-vpn-pendiente) usando el puerto local del panel activo. Para el generador se usan otros clientes, `nexo.drafts.worker --stage 0` y `--stage 1`, y otro contrato de entrenamiento. Hacer ese ensayo por separado, con [la fuente ficticia y permiso explícito para el corpus](../bandeja.md). Antes de aumentar el tamaño del modelo, medir memoria y tiempos con una, dos y tres Mac a igual calidad.
