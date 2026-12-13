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

La función mantiene un equipo por despliegue de producción. Un único objeto privado de Vercel Blob contiene la meta, los identificadores aleatorios, la huella del código de aporte, el historial, las decisiones, las mediciones recientes, los lotes, las reservas y los ajustes LoRA. Los cambios se guardan con la versión anterior del objeto como condición. Si otra petición escribió antes, Nexo vuelve a leer y recalcula la transición. La lectura usa la representación sin comprimir para obtener un ETag fuerte.

El operador se autentica en la pestaña. El cliente de cómputo jamás recibe la clave de operador. Los nodos comparten el código temporal y deben ser de confianza. Se valida el tamaño y la finitud de los pesos, la revisión del modelo, la reserva y las métricas. Un participante autorizado podría mentir sobre sus tiempos o su evaluación. El sistema todavía no ofrece verificación independiente de cada aporte ni aislamiento para grupos públicos.

Solo se habilitó el conjunto sintético incluido, con 160 ejemplos de entrenamiento y 40 de validación. El nodo comprueba las huellas de ambos archivos y del modelo. Recibe índices y pesos, y envía ajustes o resultados de evaluación, tiempo y pérdida. La aplicación no envía los mensajes, la ruta del proyecto, ubicaciones ni archivos personales. Como en cualquier servicio HTTPS, la infraestructura recibe datos de conexión. Las 40 consultas se reutilizan para decidir cuándo parar. No equivalen a una prueba independiente de generalización.

## Qué aprende y cómo decide

- Nexo pide evaluar la base y mide la primera ronda con un reparto parejo. Si falta historial de una Mac, evita presentar tiempos inventados.
- Para cada nodo conserva las cinco observaciones más recientes. Separa tiempo de cálculo por microbatch de la espera y entrega. Esos últimos tiempos incluyen red, almacenamiento y sondeo. No representan una medición de latencia de red pura.
- El modelo estima cuánto tardaría el último nodo en devolver sus ajustes. Compara todos los repartos positivos de 20 bloques de ocho ejemplos. Con dos nodos son 19 alternativas, con tres son 171 y con cuatro son 969. Los bloques conservan el equilibrio entre etiquetas.
- El plan considera la variación observada y limita el máximo por participante a `ceil(1,25 × 20 / nodos)` bloques. Si la reducción estimada es inferior al 5 %, mantiene el reparto parejo. Guarda la predicción antes de recibir el siguiente resultado y luego registra el tiempo observado. El tiempo estimado de la alternativa uniforme sigue siendo una hipótesis.
- Una reserva dura 120 segundos. Una salida informada libera el lote antes. Un resultado tardío o duplicado no cuenta. Nexo promedia los ajustes ponderados por número de ejemplos y encarga la evaluación a un nodo disponible.
- Si hay al menos dos antecedentes con la misma secuencia de particiones y el mismo resultado anterior, se muestra la mediana de los aciertos de hasta ocho casos comparables. Se conservan las últimas 96 observaciones de este tipo. Solo la evaluación observada determina la parada por objetivo.

## Comprobaciones

En la prueba de producción con dos procesos sobre **una sola Mac**, el cliente que fijó la meta se cerró y los nodos se comunicaron directamente con Vercel. Una corrida interrumpida después de evaluar la base conservó su identificador y se reanudó con nodos nuevos. En la última de tres corridas con el modelo de tiempos, el agente obtuvo 13, 24, 30 y 37 aciertos sobre 40. La meta era 36 y el máximo eran seis rondas. Se detuvo en la tercera. El primer pronóstico de aciertos con dos antecedentes comparables fue 24 y se observaron 24. Un solo acierto de pronóstico no prueba la calidad del predictor.

| Corrida | Ronda | Reparto | Estimado | Observado |
| --- | --- | --- | --- | --- |
| 1 | 2 | 80 + 80 | 5,683 s | 4,834 s |
| 2 | 2 | 88 + 72 | 4,558 s | 5,259 s |
| 3 | 2 | 88 + 72 | 4,885 s | 5,153 s |
| 3 | 3 | 72 + 88 | 4,527 s | 5,626 s |

El error absoluto medio fue de 0,73 s en cuatro predicciones. Hacen falta más mediciones en redes y máquinas distintas para estimar el error en otros entornos.

El ensayo sintético `node tests/product/cloud-benchmark.mjs --holdout` usa otra semilla y 600 comparaciones por escenario con dos a cuatro nodos. En el escenario homogéneo el tiempo medio coincidió con el reparto parejo. Con equipos de velocidades diferentes fue un 26,7 % menor. Al intercambiar de golpe las velocidades extremas, el tiempo medio fue un 25,7 % mayor. Este último caso mide una limitación de anticipar cambios repentinos a partir del historial. Son tiempos simulados.

```sh
node --test tests/product/cloud*.test.mjs
node tests/product/cloud-benchmark.mjs --holdout
.venv/bin/python -B -m pytest -q tests/test_product_cloud_node.py tests/test_product_guides.py
.venv/bin/python -B tests/product/onboarding.py
```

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
