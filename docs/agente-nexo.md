# Agente de Nexo

[Panel del equipo](https://nexo-rondas.vercel.app/equipo/) · [Cómo aportar](https://nexo-rondas.vercel.app/#aportar)

## Empezar

1. Quien administra el equipo abre el panel con `nexo-equipo.txt`. Es una credencial privada que permite iniciar, detener, invitar y descargar. Conservá el archivo fuera del repositorio.
2. Elegí un objetivo de aciertos sobre 40 y un máximo de 1 a 8 rondas. Con objetivo 0 se ejecutan todas las rondas. Podés iniciar sin nodos y cerrar el navegador. El agente conserva el pedido.
3. Generá un código de aporte y compartilo por privado con el grupo. El mismo código sirve para hasta cuatro nodos simultáneos durante una hora. Al reemplazarlo o revocarlo, los nodos anteriores pierden el acceso. Generar un código nuevo permite continuar una corrida pendiente.
4. Cada participante prepara una Mac con Apple Silicon, macOS 14 o posterior, el proyecto actualizado y Python 3.12. Desde la raíz, `./nexo.sh setup` instala dependencias y descarga el modelo. Después abre [Aportar-en-Nexo.command](../examples/product/Aportar-en-Nexo.command) y pega el código de aporte en la terminal. El cliente sale al terminar, al usar Ctrl+C o tras cinco minutos sin recibir trabajo.
5. Volvé al panel con tu archivo y verificá el resultado. Descargá el ajuste antes de iniciar otro entrenamiento. Nexo conserva la mejor ronda entrenada de la corrida actual. Si el modelo base cumple el objetivo, termina sin producir un ajuste.

La web también ofrece **Usar solo esta Mac** para el coordinador local y un kit por VPN para dividir las 24 capas entre equipos. El agente del equipo usa paralelismo de datos y un modelo completo por nodo. El kit de capas y el cliente anterior de VPN usan otros protocolos.

## Dónde corre

La función `/api/nexo` recibe solicitudes HTTPS de operadores y nodos. Un evento de entrada, una consulta o un resultado activa al agente. No hace falta mantener vivo el proceso de la Mac que fijó el objetivo. Si todos los nodos se desconectan, el entrenamiento espera. La primera solicitud posterior verifica las reservas vencidas y deja listo el trabajo pendiente.

La función mantiene un equipo y una sesión de validación aislada en objetos privados distintos de Vercel Blob. Cada uno contiene la meta, los identificadores aleatorios, la huella del código de aporte, el historial, las decisiones, las mediciones recientes, los lotes, las reservas y los ajustes LoRA. Los cambios se guardan con la versión anterior del objeto como condición. Si otra petición escribió antes, Nexo vuelve a leer y recalcula la transición. La lectura usa la representación sin comprimir para obtener un ETag fuerte.

El operador se autentica en la pestaña. El cliente de cómputo jamás recibe la clave de operador. Los nodos comparten el código temporal y deben ser de confianza. Se valida el tamaño y la finitud de los pesos, la revisión del modelo, la reserva y las métricas. Un participante autorizado podría mentir sobre sus tiempos o su evaluación. El sistema todavía no ofrece verificación independiente de cada aporte ni aislamiento para grupos públicos.

Solo se habilitó el conjunto sintético incluido, con 160 ejemplos de entrenamiento y 40 de validación. El nodo comprueba las huellas de ambos archivos y del modelo. Recibe índices y pesos, y envía ajustes o resultados de evaluación, tiempo y pérdida. La aplicación no envía los mensajes, la ruta del proyecto, ubicaciones ni archivos personales. Como en cualquier servicio HTTPS, la infraestructura recibe datos de conexión. Las 40 consultas se reutilizan para decidir cuándo parar. No equivalen a una prueba independiente de generalización.

## Qué aprende y cómo decide

El *world model* es un predictor estadístico que se actualiza con los resultados del equipo. El agente usa ese predictor para comparar planes. Qwen es el modelo que entrena el equipo mediante LoRA. Son dos aprendizajes distintos.

- Nexo pide evaluar la base y mide la primera ronda con un reparto parejo. Si falta historial de una Mac, evita presentar tiempos inventados.
- Para cada nodo conserva las cinco observaciones más recientes. Separa tiempo de cálculo por microbatch de la espera y entrega. Esos últimos tiempos incluyen red, almacenamiento y sondeo. No representan una medición de latencia de red pura.
- Para cada reparto, comprueba si la Mac conserva en caché exactamente los mismos ejemplos. Una evaluación también reemplaza esa caché. Prefiere mediciones tomadas con la misma cantidad de nodos y distingue el costo de preparar un lote nuevo del de reutilizarlo.
- El predictor limita la influencia de picos con la mediana y la desviación absoluta mediana. Descuenta el arranque cuando la segunda medición baja mucho. Si una Mac tarda más en calcular, el agente reduce la carga según el riesgo. Dos lecturas consecutivas coherentes permiten reconocer un cambio sostenido. Un segundo lote de rescate aporta información de cálculo sin sumar otra muestra de espera de red.
- El modelo estima cuánto tardaría el último nodo en devolver sus ajustes. Compara todos los repartos positivos de 20 bloques de ocho ejemplos. Con dos nodos son 19 alternativas, con tres son 171 y con cuatro son 969. Los bloques conservan el equilibrio entre etiquetas.
- El plan considera la variación observada y limita el máximo por participante a `ceil(1,25 × 20 / nodos)` bloques. Si la reducción estimada es inferior al 5 %, mantiene el reparto parejo. Guarda la predicción antes de recibir el siguiente resultado y luego registra el tiempo observado. El tiempo estimado de la alternativa uniforme sigue siendo una hipótesis.
- El cliente actualizado envía una señal cada 4 segundos mientras calcula y entrega el resultado. Tras 16 segundos sin señal, el siguiente pedido libera la reserva. Si hay otro nodo disponible, puede tomar esos mismos índices con una reserva nueva. La espera total incluye el sondeo y la entrega. Una salida informada libera el lote de inmediato. El límite absoluto es de 120 segundos, también para clientes anteriores sin señales.
- Nexo ignora resultados tardíos o duplicados y comprueba que los 160 índices aparezcan exactamente una vez. Promedia los ajustes ponderados por número de ejemplos y encarga la evaluación a un nodo disponible. El historial conserva tiempos, intentos y reasignaciones, sin almacenar credenciales de los participantes en el informe.
- Si hay al menos dos antecedentes con la misma secuencia de particiones y el mismo resultado anterior, se muestra la mediana de los aciertos de hasta ocho casos comparables. Se conservan las últimas 96 observaciones de este tipo. Solo la evaluación observada determina la parada por objetivo.

## Pruebas de recuperación con MLX y Vercel

La prueba usa dos procesos independientes en una sola Mac. El coordinador de producción guarda la prueba en la sesión de validación, separada del equipo habitual. El instrumento espera a que ambos nodos estén presentes, inicia el entrenamiento y termina abruptamente un proceso cuando recibe su lote de la ronda 2. Revoca la invitación al terminar. Descarga el mejor ajuste, repite localmente los mismos repartos sin cortes y compara las evaluaciones y los 65.536 pesos.

| Corrida | Lote recuperado | Desde última señal a reasignación en Vercel | Desde el corte hasta recibir el lote en la Mac | Mejor ronda |
| --- | --- | --- | --- | --- |
| 4 rondas, antes del cambio de caché | 80 de 160 | 17,091 s | 18,881 s | 4 · 37/40 |
| 8 rondas, con distinción de caché | 80 de 160 | 16,613 s | 18,864 s | 4 · 37/40 |

En ambas pruebas la segunda ronda necesitó tres intentos para dos lotes. Los 160 ejemplos se incorporaron una sola vez. El ajuste elegido coincidió peso por peso con la repetición sin cortes. La última ronda de la segunda prueba dio 35/40 y Nexo conservó la cuarta, con 37/40.

En [el informe de ocho rondas](recuperacion-mlx.json) los aciertos fueron 13, 24, 30, 33, 37, 27, 35, 35 y 35 sobre 40, contando la evaluación inicial. Reprodujimos el predictor de `18fee53` con los tiempos anteriores a cada decisión. En las seis rondas posteriores al corte, con el mismo reparto de 160 ejemplos para el único nodo disponible, el error absoluto medio bajó de 2,125 a 1,894 s (10,9 %). Mejoró en cuatro de seis. El mayor error fue de 5,38 s en la ronda 6. La primera ronda se usa para medir y la segunda se informa por separado porque la espera tras el corte alargó el entrenamiento a 26,7 s. Esta muestra pequeña evalúa el pronóstico de tiempo, sin medir una aceleración del entrenamiento entre varias Macs.

Estas corridas comprueban la caída de un proceso y la recuperación a través de Vercel. Queda por medir el comportamiento entre Macs físicas en redes diferentes.

## Comparación reproducible del predictor

En 10.080 predicciones sintéticas con semilla reservada, el error absoluto medio bajó de 0,421 a 0,364 s (13,6 %) frente a `18fee53`. El percentil 95 del error pasó de 2,601 a 2,543 s. La duración media simulada bajó de 2,447 a 2,410 s (1,5 %). El reparto uniforme tardó 2,952 s. Cada versión mantiene su propio historial sobre las mismas condiciones ocultas. Los cuatro escenarios son estabilidad, arranque lento, demora puntual de red y degradación sostenida. Esta simulación no mide la caché de MLX.

En la prueba de cambios repentinos (`cloud-benchmark.mjs --holdout`), el tiempo medio fue igual al reparto parejo con máquinas similares y un 26,8 % menor con velocidades distintas. Si la máquina más rápida y la más lenta intercambian velocidades justo después de decidir, la política tarda un 25,7 % más que el reparto parejo. Las mediciones anteriores no permiten anticipar todos los cambios.

```sh
node --test tests/product/cloud*.test.mjs
.venv/bin/python -B -m pytest -q tests/test_product*.py
.venv/bin/python -B tests/product/onboarding.py
base="$(mktemp -d)/previous.mjs"
git show 18fee53:examples/product/cloud/coordinator.mjs > "$base"
node tests/product/cloud-replay.mjs "$base" docs/recuperacion-mlx.json
node tests/product/cloud-sequence.mjs "$base" "$PWD/examples/product/cloud/coordinator.mjs" --holdout
node tests/product/cloud-benchmark.mjs --holdout
```

La prueba real requiere una Mac preparada y el archivo privado de operador. Guarda el informe y los pesos en `runs/remote/<corrida>/`. Entrena únicamente con los ejemplos sintéticos y se detiene si la sesión de validación ya está ocupada. Para comparar el predictor anterior con las mediciones reales, usá el archivo `$base` del paso anterior y el informe que indica la prueba.

```sh
.venv/bin/python -B tests/product/cloud_disconnect.py --run-private-test --rounds 8 \
  --operator-file "/ruta/privada/nexo-equipo.txt"
node tests/product/cloud-replay.mjs "$base" "runs/remote/<corrida>/report.json"
```

<details>
<summary>Mediciones de la versión anterior</summary>

En la prueba de producción con dos procesos sobre **una sola Mac**, el cliente que fijó la meta se cerró y los nodos se comunicaron directamente con Vercel. Una corrida interrumpida después de evaluar la base conservó su identificador y se reanudó con nodos nuevos. En la última de tres corridas con el modelo de tiempos, el agente obtuvo 13, 24, 30 y 37 aciertos sobre 40. La meta era 36 y el máximo eran seis rondas. Se detuvo en la tercera. El primer pronóstico de aciertos con dos antecedentes comparables fue 24 y se observaron 24. Un solo acierto de pronóstico no prueba la calidad del predictor.

| Corrida | Ronda | Reparto | Estimado | Observado |
| --- | --- | --- | --- | --- |
| 1 | 2 | 80 + 80 | 5,683 s | 4,834 s |
| 2 | 2 | 88 + 72 | 4,558 s | 5,259 s |
| 3 | 2 | 88 + 72 | 4,885 s | 5,153 s |
| 3 | 3 | 72 + 88 | 4,527 s | 5,626 s |

El error absoluto medio fue de 0,73 s en cuatro predicciones. Hacen falta más mediciones en redes y máquinas distintas para estimar el error en otros entornos.

</details>

## Operación y descarga

El despliegue se prepara con `python3 examples/product/cloud/build.py /ruta/nueva`. El proyecto requiere almacenamiento Blob privado y una variable sensible de producción `NEXO_COORDINATOR_KEY` de 32 bytes aleatorios codificados en base64url. La clave de operador se deriva mediante HMAC-SHA256 con el mensaje `nexo-owner-v1` y se codifica como base64url sin relleno con prefijo `nxo_`. Nunca publiques credenciales en el código, URLs o el paquete estático. Rotar la clave del servidor requiere reemplazar el archivo de operador. El cliente solo envía su código al dominio configurado de Nexo.

El archivo descargado contiene 65.536 valores float32 little-endian de las matrices B. Para convertirlo al formato de Nexo con las matrices A fijas, ejecutá este código con el entorno del proyecto en una Mac preparada, desde la carpeta donde esté el proyecto y el archivo descargado.

```python
from pathlib import Path
import numpy as np
from nexo.model import Model

model = Model()
weights = np.fromfile("nexo-lora.f32", dtype="<f4")
model.save(weights, Path("adapter.safetensors"))
```
