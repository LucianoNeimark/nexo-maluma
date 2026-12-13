# Nexo · Un modelo entre varias máquinas

**Para entrenar entre países hoy, usá el modo de Max si cada Mac puede cargar Qwen.** Si el modelo supera la memoria disponible, el experimento de esta página permite dividirlo en dos etapas. Ambas pueden ejecutarse en una Mac para comprobar los cálculos.

## Qué se distribuye

| | Nexo Nodo v1.0 | Experimento por capas |
|---|---|---|
| Quién carga los pesos | Cada Mac carga la base entera | A lee el embedding y las capas 0–15. B lee las 16–23 y la norma final |
| Qué hace cada equipo | Ajusta un adaptador con un lote distinto | A calcula vectores una vez. B entrena la parte adaptable |
| Qué viaja | Textos y 256 KiB de parámetros por sentido y ronda, antes de Base64 | Un archivo de 27,43 MB y su manifiesto para este corpus |
| Si se corta | Espera hasta 60 s por ronda y falla si falta un aporte | Una señal o un corte de prueba en B permite relanzar el proceso y repetir la ronda pendiente |

**El corte se hace justo antes de la primera capa que aprende.** El ajuste de Nexo modifica solo las matrices B de LoRA en Q y V de las últimas ocho capas. El gradiente termina ahí. A puede desconectarse cuando B recibe los vectores, las posiciones, las etiquetas y las cuatro filas del vocabulario necesarias para clasificar. Si se modifican los pesos del prefijo, hay que recalcular la caché.

## Cómo probarlo

Usá una Mac Apple Silicon con el entorno del repo preparado. La primera instalación descarga las dependencias y Qwen. En la raíz del proyecto, elegí un directorio nuevo para la prueba de corte.

```sh
./nexo.sh setup
.venv/bin/python -m nexo.lab --out runs/corte --rounds 3 --drop 2 --compare
.venv/bin/python -m nexo.lab --out runs/corte --rounds 8
```

El primer comando de laboratorio lanza A y B en procesos sucesivos y separados. B se corta después de calcular la ronda 2, antes de publicarla. El reemplazo retoma la versión 1. Con `--compare`, un tercer proceso carga la red completa desde cero y comprueba los parámetros, la pérdida y los aciertos. Omití esta opción en equipos donde el modelo entero no entre.

La segunda ejecución continúa hasta la ronda 8. Cada ronda deja un adaptador de Nexo en `versions/step-0000000N/adapter.safetensors`, con su hash y la identidad del experimento. Se mantiene el reinicio de Adam por ronda del Nexo original. Usá un único escritor por directorio. `metrics.json` describe la última ejecución y `new_rounds` cuenta sus rondas nuevas. El adaptador necesita la base de Qwen y la configuración de Nexo. No se publica en Internet automáticamente.

### Prueba con dos Mac

1. Usá la misma versión del repo y `./nexo.sh setup` en ambas. El prototipo todavía requiere los pesos completos en disco y los JSONL sintéticos en cada equipo. Cada etapa lee solo sus tensores con `pread`.
2. En A ejecutá `.venv/bin/python -m nexo.lab --stage prefix --out runs/par`.
3. Transferí únicamente `prefix.json` y `features.safetensors` de esa carpeta a `runs/par` en B por un canal privado entre los dos equipos de confianza. El archivo contiene etiquetas y representaciones de los mensajes. Su hash sirve para detectar corrupción y no autentica al emisor.
4. En B ejecutá `.venv/bin/python -m nexo.lab --stage tail --out runs/par --rounds 8`. Si se pierde B, un reemplazo necesita también las versiones confirmadas. Sin una copia externa, una pérdida de disco puede borrar el progreso.

El intercambio por archivo es independiente de la app de Max. No hay un servicio que busque máquinas remotas ni que traslade el trabajo entre países automáticamente. Si B deja de responder por 300 segundos o se corta por una señal, el supervisor local reintenta una vez. Los errores de código o de validación detienen la corrida.

## Qué medimos

Una corrida local en M1 Pro de 16 GB con Qwen2.5-0.5B-Instruct a 4 bits, 160 mensajes de entrenamiento y 40 de evaluación, todos sintéticos. Ocho rondas sin fallos, desde cero, primero la versión dividida y después la referencia. Las dos reutilizan los vectores y evalúan al principio y al final. El tiempo incluye arranque de procesos y, para la dividida, escritura de archivos y versiones. Excluye instalación, descarga y transferencia entre equipos.

| Métrica | Dos etapas sucesivas | Modelo entero |
|---|---:|---:|
| Tiempo total | 34,84 s | 27,18 s |
| Pico de memoria de MLX por proceso | 961 MB | 1.174 MB |
| Aciertos antes y después | 13 → 36 de 40 | 13 → 36 de 40 |
| Pérdida final | 0,16086 | 0,16086 |

Las 65.536 entradas entrenables coincidieron exactamente. En otra corrida de tres rondas con corte en la segunda, el error máximo también fue cero. El pico de MLX excluye otras asignaciones de RAM. Los pesos de A ocuparon 210,85 MB y los de B 67,14 MB. B necesitó más memoria total de MLX por los gradientes y el optimizador. Esta prueba comprueba el corte y la recuperación, sin demostrar que un LLM gigante entre, que la red acelere ni que se generalice a datos reales.

## Cuándo conviene separar

Para estos datos, 27.432.550 bytes tardarían como mínimo 2,19 s a 100 Mb/s o 21,95 s a 10 Mb/s, una sola vez. Una caché por corpus crece con la cantidad de tokens. Si sumar una máquina ahorra menos que transferir esos datos y coordinarla, conviene mantener la ejecución local. Si el modelo ya entra en una Mac, la versión de Max permite repartir ejemplos con poco intercambio. Entre países mediría tiempo hasta la misma calidad, bytes y esperas por ronda.

El selector opcional `--topology perfiles.json` simula un par compatible a partir de un presupuesto de pesos en bytes, velocidad estimada en GB/s y enlaces dirigidos con RTT y Mb/s. Usa el tamaño inicial de la caché de este corpus. El perfil local informa chip, memoria y CPU. La elección con perfiles sirve para simular una asignación y no despacha procesos en los equipos remotos.

```json
{
  "nodes": [
    {"name": "A", "budget": 230000000, "speed": 1.2},
    {"name": "B", "budget": 100000000, "speed": 1.8}
  ],
  "links": [{"src": "A", "dst": "B", "rtt_ms": 30, "mbps": 100}]
}
```

## Papers y código para seguir

| Experimento | Resultado aplicable | Código |
|---|---|---|
| [SplitFrozen](https://arxiv.org/abs/2503.18986) | Congela el primer tramo y entrena adaptadores en el segundo. Es el antecedente más cercano a nuestro corte. | [Implementación de Nexo](../nexo/stages.py) |
| [Just Talk Once, tabla 4](https://arxiv.org/html/2609.01457v1#S6) | En Qwen 0.5B y MMLU pasaron de 4,79 a 0,98 GB y de 252,69 a 45,57 minutos con una sola subida. Cambiaron también el objetivo y el corte, con dos A800 en el servidor. | [Just-Talk-Once](https://github.com/Edge-Intelligence-Lab/Just-Talk-Once) |
| [SWARM, tabla 2](https://proceedings.mlr.press/v202/ryabinin23a/ryabinin23a.pdf#page=7) | Cuatro capas xxlarge y latencia emulada. Por lote tardó 48,2 minutos frente a 108,8 de GPipe. Sin la demora añadida ganó GPipe. Sincronización medida aparte. | [SWARM](https://github.com/yandex-research/swarm) |
| [Prima.cpp, sección 4](https://arxiv.org/html/2504.08791v3#S4) | En inferencia doméstica con selección de dispositivos, 70B bajó de 10.120 a 674 ms por token frente a llama.cpp. En 8B empataron a 15 ms. | [prima.cpp](https://github.com/OpenCPIL/prima.cpp) |
| [MiniMesh](https://arxiv.org/abs/2612.03838) | Siete Mac mini M4 por Thunderbolt 4, 27B a 8 bits y 9,35 tokens/s en orig-64. Es generación local. | [MLX-LM](https://github.com/ml-explore/mlx-lm) es una referencia distinta de ejecución en Mac. |

Si las ocho capas adaptables tampoco entran en un equipo, habría que partir el tramo entrenable y devolver gradientes por la red. [mlx-train](https://github.com/MattBeton/mlx-train/blob/main/mlx_train/ppp.py) muestra ese mecanismo. [Petals](https://github.com/bigscience-workshop/petals/blob/main/src/petals/client/sequential_autograd.py) aporta el ejemplo remoto en PyTorch. Para el siguiente ensayo juntaría las capas entrenables en enlaces rápidos y sincronizaría los adaptadores entre regiones tras varios pasos locales, como experimento separado.
