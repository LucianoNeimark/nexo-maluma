# Viabilidad técnica y económica

## Qué demuestra Nexo

Una empresa puede entrenar un clasificador de intenciones en las Mac de su equipo, descargar un adaptador pequeño y usarlo para tomar decisiones de enrutamiento. El ahorro de tokens aparece **durante la inferencia**, cuando una decisión local reemplaza una llamada que la empresa habría pagado. Entrenar sobre equipos ociosos puede reducir el alquiler de GPU, pero agrega costos de energía, disponibilidad, operación y desgaste. Hay que medir ambos rubros por separado.

Elegimos un caso de soporte de comercio electrónico porque cada consulta tiene una respuesta verificable entre cuatro opciones y un error se puede detectar. No se generan respuestas para clientes ni se usan datos de Mercado Libre. Los resultados solo cubren estos mensajes sintéticos.

## Cómo se reparte el cómputo

1. Cada Mac guarda una copia de [Qwen2.5 0.5B Instruct cuantizado a 4 bits](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit). La revisión y el SHA-256 de los pesos están fijados en [weights.py](../nexo/weights.py). [MLX LM](https://github.com/ml-explore/mlx-lm) ejecuta el modelo sobre Apple Silicon. El modelo debe caber en cada equipo.
2. El coordinador selecciona los nodos activos y divide las 160 consultas por categoría. Cada ejemplo aparece en un único lote por ronda. Las 40 consultas de evaluación quedan en la coordinadora.
3. Cada nodo procesa su lote, toma la representación del último token del mensaje ya formateado y calcula la entropía cruzada entre cuatro posibles tokens de respuesta A, B, C y D. Se usa el mismo prompt y el mismo vocabulario restringido para evaluar el modelo base y el ajustado.
4. Se congelan los pesos originales. El nodo entrena [LoRA](https://arxiv.org/abs/2106.09685) de rango 8, con escala 12, en las proyecciones de consulta y valor de los últimos ocho bloques. Guarda en RAM las activaciones de los primeros 16 bloques para reutilizarlas en rondas posteriores. Cada ronda local recorre su partición una vez en lotes de hasta ocho ejemplos con Adam. El estado del optimizador se reinicia con cada ronda.
5. El coordinador recibe las matrices entrenables y calcula el promedio ponderado por cantidad de ejemplos. Esta adaptación de [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html) usa la misma matriz A fija y determinista en todas las Mac. Si el ajuste de la capa es `escala × A × B`, promediar las B equivale a promediar los ajustes de peso. Si cambiaran A y B simultáneamente, esa igualdad podría fallar.
6. El coordinador evalúa el resultado global tras cada ronda. Guarda el adaptador final y el informe, y lo ofrece a [la API de clasificación](../README.md#integración). Se publica la última ronda solicitada. Los datos de evaluación no intervienen en el cálculo de gradientes ni seleccionan un punto de control.

La comunicación por ronda evita sincronizar gradientes después de cada minibatch. El tiempo total depende del nodo más lento y del intercambio de datos. Aumentar la cantidad de equipos reduce el trabajo por equipo y también el número de pasos locales. Esa variación puede cambiar la calidad.

### Presupuesto de red

Cada nodo recibe y devuelve 65.536 valores float32, **256 KiB por dirección y ronda**. Para 3 nodos y 8 rondas, las 48 transferencias suman 12 MiB binarios. Con Base64 son unos 16 MiB, más mensajes de entrenamiento, JSON, encabezados, sondeos y posibles reintentos. Es un cálculo del protocolo, no una medición de tráfico de VPN. El primer arranque de cada equipo descarga por separado los pesos de unos 278 MB y archivos del tokenizador. El adaptador exportado pesa unos 708 KiB porque incluye A, B y metadatos.

En este MVP, el coordinador **envía texto sintético** a los nodos. Las actualizaciones también podrían filtrar información. Los datos no permanecen exclusivamente en el dispositivo de origen. Para un piloto con información sensible habría que definir la política de datos, evaluar ataques sobre los gradientes y estudiar particiones locales, agregación segura y privacidad diferencial.

## Resultados medidos en una Mac M5 con 16 GB

Cada corrida usó 8 rondas sobre los mismos 160 ejemplos. La medición incluye la evaluación del modelo base, intercambio HTTP, entrenamiento, evaluaciones y guardado del adaptador. Excluye instalación, carga inicial del modelo y registro de los nodos.

| Configuración en un equipo físico | Segundos | Aciertos finales | Pérdida final |
|---|---:|---:|---:|
| Un nodo, 160 ejemplos | 14,97 | 36/40 | 0,370 |
| Tres nodos en procesos separados, 54 + 53 + 53 | 194,48 | 37/40 | 0,306 |
| Tres nodos en una cola de GPU, 54 + 53 + 53 | 12,60 | 37/40 | 0,306 |
| Repetición desde el panel con la cola compartida | 12,50 | 37/40 | 0,306 |

El modelo sin ajustar acertó 13 de 40 (32,5%) y registró una pérdida de 1,403. El resultado con tres nodos fue 92,5%, una mejora de 60 puntos porcentuales en esta prueba. Cada mensaje cambia la exactitud en 2,5 puntos. Los tres nodos de la demo predeterminada se turnan en una GPU. En el ensayo con procesos separados, la misma Mac tenía alta presión de memoria. Las corridas no permiten atribuir la diferencia de tiempo a una única causa ni afirmar que tres Mac físicas sean más rápidas que una.

Se probó además el despliegue con dos procesos MLX, dos puertos TCP locales y 80 ejemplos por nodo durante dos rondas. El puerto de nodos respondió 401 a pedidos sin clave y 404 al acceso al panel.

El 13 de diciembre de 2026 el equipo confirmó la conexión entre tres Mac físicas. Las [dos corridas por VPN](linea-base-vpn.json) terminaron con 36/40 aciertos cada una. Los reportes identifican procesos y chips. El [roadmap](../ROADMAP.md) propone repetir la medición con un proceso por equipo y latencias registradas para comparar rendimiento.

Se midieron también 40 solicitudes secuenciales a `/api/classify` con el modelo cargado, sin entrenamiento concurrente y con conexión HTTP reutilizada en el mismo equipo. La mediana fue 13,0 ms y el percentil 95 fue 16,3 ms. Estos tiempos no describen el rendimiento con concurrencia empresarial. Las diferencias pequeñas entre puntajes individuales y por lote pueden afectar casos cercanos al umbral.

[Mediciones de entrenamiento](mediciones.json) · [Resultados individuales en orden del archivo de evaluación](inferencia.json) · [Datos de evaluación](../data/eval.jsonl)

## Economía y control de calidad

Con un millón de clasificaciones mensuales, precios **hipotéticos** de USD 1 por millón de tokens de entrada y USD 4 por millón de salida, y USD 20 mensuales de coste local total, el escenario inicial costaría USD 77,65. Se cuentan 2.946 tokens de entrada en las 40 consultas usando el tokenizador de Qwen y la instrucción completa, más un token de salida por consulta. La facturación de un proveedor real puede contemplar un tokenizador diferente, caché, lotes y costes adicionales.

| Umbral | Clasificaciones locales | Errores locales | Ahorro mensual proyectado |
|---|---:|---:|---:|
| 90% | 36/40 | 2 | USD 49,65 |
| 95% | 29/40 | 1 | USD 36,33 |
| 99% | 21/40 | 0 | USD 20,80 |

El estimador calcula el coste externo de las consultas que superarían el umbral y le resta el presupuesto local. A 90%, quedarían USD 8 de API más USD 20 locales. Con el coste local supuesto fijo, el equilibrio estaría cerca de 287.150 clasificaciones mensuales. Si el coste local mensual supera USD 69,65 en ese escenario, se pierde el ahorro incluso antes de considerar errores. Una empresa que ya use reglas o un clasificador económico podría tener un coste inicial mucho menor.

**El riesgo principal es decidir mal con confianza alta.** En la muestra, una seña de preventa se clasificó como envío y una solicitud de permisos de cuenta como pago. El puntaje es un softmax entre cuatro etiquetas y no está calibrado. Con el umbral de 99% se observaron cero errores en solo 21 casos. Antes de automatizar decisiones, hay que validar en un conjunto independiente con casos de otras categorías, errores de ortografía, mensajes ambiguos y más de una intención. Las derivaciones de la demo no se envían a nadie.

## Paso siguiente para un piloto

- Medir el sistema actual. Registrar volumen, precio efectivo, tokens y coste por mensaje resuelto correctamente. Comparar con reglas, un clasificador ligero y el modelo base. Incluir energía, soporte, revisión y corrección de errores.
- Ejecutar 1, 2 y 3 Mac físicas sobre la misma VPN, con igual conjunto de datos y varias repeticiones. Medir latencia por ronda, tráfico real, uso de batería, fallos y tiempo hasta alcanzar la misma calidad. Ensayar pérdida de un nodo y latencia variable.
- El MVP funciona con adhesión manual y una clave de sesión compartida. Un despliegue corporativo requeriría identidad revocable por equipo, control de acceso, política de ejecución con alimentación externa y equipo ocioso, límites térmicos, validación de aportes y auditoría. La VPN por sí sola no determina quién debe participar.
- Para producción, servir el ajuste aprobado desde réplicas internas con capacidad previsible y derivar a revisión cuando corresponda. Promover nuevas versiones solo tras superar umbrales de calidad por clase, coste y latencia, con una versión anterior lista para restaurar.
