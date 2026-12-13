# Nexo · Roadmap para las tres Mac

[**Checkpoint del equipo · 13 de diciembre, 13:42 ART**](docs/hackathon/CHECKPOINT.md) · Ya se probó el entrenamiento federado con tres Mac y la recuperación de una ronda. Los dos modelos por capas pasaron pruebas locales. El siguiente ensayo distribuye las capas entre tres equipos físicos.

[Plan de ejecución y prompts por persona](docs/hackathon/README.md)

**Objetivo del piloto.** Elegir una llamada cara de un repositorio, entrenar un modelo propio en las Mac del equipo y entregar un cambio reversible que baje el costo por tarea resuelta sin degradar el servicio. La primera candidata es clasificar tickets de soporte. Permite medir aciertos, errores y derivaciones con el modelo que ya tenemos.

**Demo objetivo del piloto.** Importamos un repo de prueba, elegimos una llamada y pulsamos **Play**. Durante la cuarta ronda cerramos un nodo. Otra Mac termina su parte y el entrenamiento continúa. Al final aparecen la calidad frente al proveedor, el costo estimado y un cambio de código con pruebas. El tráfico real permanece con el proveedor hasta que aprobemos la versión.

[Hackathon](#alcance-para-la-hackathon) · [Plan por semana](#plan-de-entrega) · [Recuperación](#1-que-ninguna-caída-obligue-a-empezar-de-cero) · [Modelo fragmentado](#2-entrenar-un-modelo-que-excede-la-memoria-de-una-mac) · [Producto](#3-de-github-a-una-llamada-local) · [Primeras tareas](#primeras-seis-tareas-para-repartir-hoy)

## Qué probamos el 13 de diciembre de 2026

El equipo confirmó tres Mac físicas. El [resumen de dos corridas VPN](docs/linea-base-vpn.json) cuenta procesos, por lo que dos procesos de una misma Mac aparecen como dos nodos.

| Corrida | Procesos y ejemplos asignados | Ocho rondas | Aciertos antes → después |
|---|---|---:|---:|
| `8dcf5940` | M5 · 54, M5 · 53, M4 · 53 | 21,52 s | 12/40 → 36/40 |
| `7ee68358` | M5 · 40, M5 · 40, M4 · 40, M1 Pro · 40 | 22,89 s | 12/40 → 36/40 |

Cada proceso carga Qwen2.5 0.5B a 4 bits. [El entrenador](nexo/model.py) congela la base y ajusta la matriz B de LoRA en las últimas ocho capas. [El coordinador](nexo/coordinator.py) promedia adaptadores por cantidad de ejemplos. Los 160 ejemplos de entrenamiento y los 40 de evaluación son sintéticos. Falta demostrar aceleración, capacidad para un modelo mayor y ahorro en una aplicación real. En la última corrida hubo 37 aciertos en la ronda 7 y 36 en la 8. Conviene guardar cada ronda y elegir la versión con validación independiente.

## Alcance inicial para la hackathon

El [plan vigente para hoy](docs/hackathon/README.md) apunta al recorrido completo con ambos motores. Este recorte sirve como respaldo demostrable mientras avanzan las tres ramas en paralelo.

- **Coordinación.** Guardar el adaptador y la próxima ronda. Añadir un botón para reanudar manualmente después de un corte, conservando las particiones originales. Ensayar primero con todos los procesos de vuelta.
- **Modelo.** Usar un proceso por Mac, registrar el tiempo por ronda y preparar un lote fijo de prueba. Si sobra tiempo, comparar la salida de dos fragmentos en un equipo.
- **Producto.** Seleccionar una carpeta local con una llamada conocida a clasificación. Mostrar archivo, línea y etiquetas. Conectar Play al dataset sintético existente y comparar la predicción con una respuesta esperada. Mostrar un diff local como propuesta.

En la presentación, identificar como prototipos la detección limitada a una función y el costo simulado. Si el rescate manual todavía falla, mostrar la última corrida completa y marcar la recuperación como trabajo pendiente. La coordinación automática y el entrenamiento por capas tienen pruebas de aceptación separadas.

## Plan de entrega

Secuencia técnica por dependencias. Cada frente avanza al siguiente hito en cuanto pasa sus pruebas. La red y la memoria determinan hasta qué tamaño de modelo llegamos. El piloto de producto puede avanzar con un modelo chico mientras investigamos el límite de capacidad.

| Hito | A · Coordinación y recuperación | B · Modelo y red | C · Producto y adopción | Demostración de salida |
|---|---|---|---|---|
| Base | Identidad por Mac y por proceso. Historial de eventos. | Medir 1, 2 y 3 Mac. Probar tráfico ida y vuelta. | Repo de prueba con una clasificación y un caso que requiere revisión. | Vemos qué hizo cada Mac y el costo de comunicar dos etapas. |
| Primer flujo | Checkpoint por ronda, pausa y reanudación. | Separar la tarea del modelo. Partir Qwen chico y comparar inferencia. | Importar GitHub en lectura y detectar llamadas en TypeScript. | Reiniciar el coordinador después de la ronda 3 y continuar en la 4. Identificar la línea candidata. |
| Relevo | Reasignar particiones vencidas. Replicar estado. | Retropropagación en dos etapas. Medir gradientes y memoria. | Ficha de oportunidad, datos autorizados y Play sobre el motor actual. | Desconectar un trabajador durante Play y terminar sin duplicar datos. |
| Tres etapas | Transferencia manual de coordinación y credenciales por equipo. | Tres etapas con microbatches y evaluación distribuida. | Comparación en sombra, cambio de código, pruebas y vuelta al proveedor. | Continuar en otra coordinadora. Entrenar y comparar sin modificar tráfico real. |
| Capacidad | Recuperar una etapa en otra Mac y validar el estado global. | Escalar hasta superar la capacidad individual si las mediciones lo permiten. | Piloto gradual, costos reales y revisión de calidad. | Dos resultados independientes. Un reemplazo rentable y una prueba de capacidad distribuida. |

## 1. Que ninguna caída obligue a empezar de cero

El MVP original conservaba el último adaptador finalizado y exigía un conjunto fijo de participantes. El motor FedAvg integrado ya guarda rondas y reasigna particiones. La [guía de recuperación](docs/recuperacion.md) registra qué interrupciones se probaron y en qué equipos.

| Interrupción | Qué implementar | Prueba de aceptación |
|---|---|---|
| Se cierra el proceso | Al terminar de agregar y evaluar cada ronda, guardar adaptador, métricas y manifiesto. Escribir en una carpeta temporal, verificar hashes y publicar el manifiesto de forma atómica. Conservar el anterior. | Interrumpir la escritura de la ronda 4. Reiniciar desde la 3, completar ocho y comparar con la corrida sin cortes. Una interrupción pierde como máximo la ronda en curso. |
| Se duerme una Mac trabajadora | Separar la partición lógica del dispositivo. Asignar por corrida, ronda, partición e intento con vencimiento renovable. Reenviar el mismo lote y adaptador a otra Mac. Aceptar una sola contribución por partición. | Cortar una Mac en la cuarta ronda. Otra procesa el lote. El aporte tardío se descarta. La suma sigue siendo 160 ejemplos únicos por ronda. |
| Se pierde la coordinadora | Replicar el último estado confirmado y los datos autorizados fuera de esa Mac. Empezar con relevo manual, detener al líder anterior y otorgar una nueva generación de coordinación mediante un registro compartido que admita un único escritor. | Apagar la coordinadora, levantar el panel en otra Mac y reconectar los nodos. Un líder anterior que vuelve queda sin permiso de publicar resultados. |

El manifiesto identifica la base y el tokenizador por revisión y hash, configuración LoRA, versión del motor, datos y sus particiones, semillas, orden de lotes, ronda confirmada y próxima ronda. Rechazar datos que cambiaron aunque tengan la misma cantidad de filas. Los secretos quedan fuera. Adam se reinicia en cada ronda del motor actual. Para retomar entre pasos de optimización habrá que guardar también sus momentos, contador, tasa de aprendizaje, estado aleatorio y posición exacta en los datos.

**Dos detalles operativos.** Mantener separados el último checkpoint recuperable, el mejor candidato en validación y el modelo aprobado para servir. La VPN actual comparte una sola Mac por TCP 8766. Para transferir la coordinación hay que autorizar la nueva dirección y reconectar los clientes, o instalar un punto de encuentro estable. Copiar el adaptador deja esa parte pendiente.

## 2. Entrenar un modelo que excede la memoria de una Mac

Mantener dos modos seleccionables. **Por datos** usa réplicas completas y tolera mejor la latencia porque intercambia ajustes pequeños por ronda. **Por capas** distribuye una sola red y prioriza capacidad. El planificador elige por memoria disponible, calidad necesaria y tiempo estimado. Si ninguno cumple, muestra qué recurso falta antes de entrenar.

### Primer experimento con el modelo conocido

1. **Separar archivos y ejecución.** Generar un índice con revisión, rango de capas, forma, tipo, tamaño y hash de cada tensor. Cargar únicamente el fragmento asignado desde el arranque. Desacoplar el coordinador del modelo completo, incluida la evaluación. El ZIP actual lleva una sola base fija. El nodo nuevo necesitará una caché de fragmentos verificados.
2. **Probar la ida.** Una Mac recibe tokens y ejecuta los bloques 0–7, la coordinadora procesa 8–15 y la tercera resuelve 16–23, normalización y salida. Comparar puntuaciones con una Mac sobre los mismos lotes. Empezar con dos procesos locales, pasar a dos equipos y después a tres. Cada invitado abre un canal binario bidireccional autenticado hacia la coordinadora. Así se respeta la [topología de Tailscale](https://tailscale.com/docs/features/sharing) sin asumir conectividad entre invitados.
3. **Probar la vuelta.** Poner LoRA en al menos una capa de cada etapa y construir la referencia de una Mac con idénticas capas. Enviar activaciones hacia adelante y gradientes hacia atrás. Cada etapa calcula el producto vector–jacobiano local, acumula gradientes por microbatch y actualiza sus parámetros al completar el mismo paso global. Comparar pérdida, gradientes y pesos tras un paso, luego tras 100. Empezar con un caso pequeño FP32 y validar de nuevo con la base cuantizada. Registrar tolerancias por precisión antes de comparar.
4. **Recuperar una etapa.** Al final de un paso, con los microbatches ya procesados, cada etapa persiste adaptadores y estado del optimizador. Confirmar el manifiesto global cuando estén verificadas todas las partes del mismo paso. Si una falla, volver juntos al último paso confirmado y recargar la etapa en una Mac compatible. Si falta memoria, pausar hasta recuperar capacidad. Nunca combinar pasos diferentes.
5. **Subir de tamaño.** Usar 0,5B para paridad, luego probar 7–8B y evaluar 14B o más según los resultados y las licencias. Contar memoria real de pesos, escalas, activaciones, gradientes, optimizador, buffers temporales y sistema operativo. Medir el pico al cargar, entrenar, evaluar y servir. Incluir una prueba con el modelo fragmentado después de reiniciar.

**Por qué empezar por capas.** [MLX-LM 0.32.2 implementa el recorrido hacia adelante de Qwen2](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/qwen2.py#L138-L224) y una [carga distribuida](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/utils.py#L709-L812). Su [entrenador LoRA](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L232-L281) promedia gradientes entre réplicas. La vuelta entre etapas requiere prototipar y verificar el transporte de gradientes con [`mx.vjp`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.vjp.html). Tomamos [GPipe](https://arxiv.org/abs/1811.06965) como referencia para dividir lotes. Dejamos el paralelismo tensorial para una interconexión rápida y una arquitectura compatible.

### Dos cuentas que deciden la viabilidad

- **Memoria.** Al leer la cabecera de los pesos actuales, cada grupo de ocho bloques ocupa 64,03 MiB y la tabla de embeddings ocupa 73,03 MiB. La primera etapa ya tendría unos 137 MiB solo en pesos. La cabeza de salida comparte pesos con la entrada. En el clasificador se pueden extraer las cuatro filas necesarias. Para generar texto hay que presupuestar el acceso a toda la matriz. Dividir en tercios iguales es apenas el ensayo inicial.
- **Red.** Con un ejemplo de 512 tokens, dimensión oculta 4096 y dos bytes por valor, una activación ocupa 4 MiB. Dos fronteras con ida y vuelta suman 16 MiB por microbatch. A 100 Mbit/s efectivos, si se serializan las cuatro transferencias, son unos 1,34 s antes de cómputo y latencia. Es un escenario ilustrativo. El motor actual mueve 256 KiB por proceso y sentido **por ronda**. Medir la red de las tres Mac desde el primer día.

**Criterio para anunciar capacidad adicional.** Mismo modelo, contexto, precisión, adaptadores y lote efectivo. Demostrar con un presupuesto de memoria seguro que la configuración excede el de la Mac más capaz aun con microbatch mínimo y recomputación. Completar en las tres Mac 100 pasos, una evaluación y una reanudación. Registrar memoria pico, tokens/s, bytes por enlace, tiempo en espera y calidad. Medir velocidad aparte contra la mejor Mac en los tamaños que sí admite. Si domina la red, probar LAN cableada, rebalancear etapas o reservar la VPN para el modo por datos.

## 3. De GitHub a una llamada local

**Flujo del producto**

`Importar repositorio → Revisar oportunidades → Play → Evaluar → Probar en sombra → Aprobar cambio → Medir ahorro`

### Lo que vería el usuario

Ejemplo ficticio de una ficha de oportunidad para el primer piloto.

| Campo | Ejemplo |
|---|---|
| Ubicación | `src/support/route.ts:42` · `classifyTicket(text)` · OpenAI |
| Contrato | Texto breve en español → una de cuatro categorías. La aplicación valida el resultado antes de enrutar. |
| Evidencia | Llamada al SDK, prompt versionado, pruebas con las etiquetas esperadas. |
| Decisión | Candidata para ajuste local. Excluir mensajes largos o ambiguos hasta validarlos. |
| Uso y gasto | Sin estimar hasta importar trazas o aportar volumen y precios. Mostrar aparte la fuente y el período de cada estimación. |
| Play | Vista previa de datos permitidos, modelo, Mac elegibles, modo de entrenamiento, tiempo estimado y límites. Si falta información, indicar el dato necesario. |

### Qué construimos detrás de cada paso

1. **Importar.** Una GitHub App accede solo a repositorios seleccionados, con [lectura de contenidos](https://docs.github.com/en/rest/repos/contents#get-repository-content). Fijar commit y directorios. Analizar localmente sin instalar paquetes, ejecutar el repo ni enviar el código a otro modelo. Excluir secretos, archivos generados y dependencias. El token de GitHub queda en el servicio de importación.
2. **Detectar.** Analizar el árbol sintáctico de TypeScript y después Python. Resolver importaciones, alias y funciones intermedias hasta llegar a OpenAI Responses, Chat Completions, Anthropic Messages o HTTP directo. Agrupar por tarea y ruta, mostrar evidencia y declarar incertidumbre cuando haya llamadas dinámicas. Probar detección en repos de ejemplo con llamadas reales, simuladas y comentadas. Medir falsos positivos y omisiones.
3. **Priorizar.** Cruzar usos con telemetría autorizada por ruta y versión. Contar solicitudes, reintentos, tokens, caché, precio efectivo, latencia p95 y errores. Ordenar por ahorro esperado y riesgo. Empezar con clasificación y enrutamiento verificables. Extracción JSON viene después de habilitar generación de secuencias y validación de esquema. Las conversaciones abiertas, las herramientas que ejecutan acciones y las decisiones sensibles quedan en revisión humana.
4. **Preparar datos.** Definir una tarea versionada con esquema de entrada y salida, etiquetas, plantilla, métrica, restricciones y política de derivación. Hoy [el modelo](nexo/model.py) puntúa solo A/B/C/D y [el nodo](nexo/worker.py) limita texto y cantidad de filas. Generalizar ambos. Usar ejemplos propios autorizados y corregidos, pruebas o datos sintéticos verificados. Revisar permisos de uso antes de reutilizar respuestas de proveedores. Separar entrenamiento, validación y prueba ciega por cliente, conversación o tiempo. Eliminar duplicados e información privada antes de distribuir. Si faltan ejemplos, Play abre la importación de datos y deja la tarea en espera.
5. **Entrenar con Play.** Congelar la versión de la tarea, datos, modelo y código. Comparar con reglas simples, el modelo base y la solución actual. Seleccionar las Mac con memoria, alimentación, disponibilidad y permisos suficientes. Lanzar el trabajo distribuido, mostrar progreso, checkpoints y ETA, y permitir pausar, retomar o cancelar. Si una solución más chica ya cumple el objetivo, mostrarlo junto al costo de usar la mayor.
6. **Evaluar.** Elegir versión y calibrar el umbral en validación. Después ejecutar una prueba ciega contra etiquetas verificadas. Medir calidad por clase, cobertura local, errores graves, latencia y costo de la ruta completa, incluidas derivaciones. Si falla un criterio, conservar el proveedor y mostrar los casos a corregir. Una nueva iteración necesita una prueba independiente.
7. **Reemplazar.** Crear un servicio interno de inferencia con versión fijada y capacidad estable. Para modelos grandes, mantener las etapas necesarias disponibles o evaluar un modelo compacto para servir. Generar un cambio local con pruebas, compatible con los tipos y el formato de la función original. Ante un fallo, tiempo agotado, salida inválida o confianza insuficiente, volver al proveedor dentro del presupuesto de latencia y sin duplicar acciones. Preparar la bandera de activación apagada. Abrir un PR en borrador solo con autorización y [permisos de escritura separados](https://docs.github.com/en/apps/creating-github-apps/setting-up-a-github-app/choosing-permissions-for-a-github-app).
8. **Desplegar.** En sombra, el proveedor sigue respondiendo y Nexo solo registra diferencias. Con aprobación, pasar 5%, 25% y luego 100% del tráfico elegible si se sostienen los criterios definidos. Conservar una vuelta inmediata al proveedor y la versión local previa. Si la política de datos prohíbe enviar un caso al exterior, derivar a revisión interna. Mantener la administración del clúster separada del servicio de inferencia.

### Cómo sabremos si conviene el cambio

**Ahorro mensual neto = factura original comparable − factura residual − inferencia y operación local − entrenamiento amortizado − costo adicional de corregir errores.** Comparar el mismo volumen y mezcla de tareas. En sombra se siguen pagando las solicitudes originales. Mostrar por separado el ahorro proyectado y el efectivamente observado.

Propuesta inicial para acordar con el dueño del servicio antes de entrenar. Medir en un conjunto representativo independiente y fijar el tamaño de muestra según el margen de error aceptable. Si la evidencia no alcanza, seguir en sombra.

| Criterio | Condición para empezar el piloto gradual |
|---|---|
| Calidad | La diferencia de macro-F1 de la ruta completa frente a la actual queda dentro de 1 punto porcentual de degradación, considerando la incertidumbre. Cada clase crítica cumple su mínimo acordado. |
| Cobertura | Al menos 50% de los casos elegibles se resuelve localmente. Informar también la fracción sobre el tráfico total. |
| Costo | Proyección de ahorro neto de al menos 20% y costo por resolución correcta menor. Confirmar con consumo real antes de ampliar. |
| Operación | p95 dentro del objetivo del servicio. En pruebas de caída, clave revocada, corte de red y respuesta inválida siempre se conserva el contrato y se verifica la reversión. |

Antes de usar datos empresariales, reemplazar la clave compartida por identidades revocables por Mac, registrar quién puede procesar cada tarea, cifrar checkpoints y limitar retención. El nodo actual recibe los textos. La VPN protege el transporte y cada Mac autorizada procesa el contenido.

## Primeras seis tareas para repartir hoy

| Frente | Entrega concreta | Cómo se cierra |
|---|---|---|
| A1 · Coordinación | Añadir `device_id` estable por Mac, compartido por el lanzador y el cliente de la misma cuenta local, y `worker_id` por proceso al protocolo y al panel. | Dos procesos locales aparecen bajo la misma Mac y se detecta la duplicación de GPU. |
| A2 · Coordinación | Crear `nexo/checkpoints.py`, integrar en `train_rounds` y agregar pruebas de recuperación. | Interrumpir entre rondas 3 y 4, reabrir y comparar contra la ejecución de control. Probar también un archivo corrupto. |
| B1 · Modelo | Medir datos por ronda y transferencias de 4 MiB por cada enlace. Repetir cinco veces con uno, dos y tres equipos, un proceso por equipo. | Registrar mediana, dispersión, memoria y tiempo hasta igual calidad. Identificar limitantes de red y de cómputo. |
| B2 · Modelo | Crear un cargador de rangos de capas y una prueba de dos etapas para Qwen. | Comparar logits y gradientes en un lote fijo. Comprobar que ningún proceso materializa las 24 capas. |
| C1 · Producto | Crear un repositorio local de prueba con una función de clasificación, un wrapper de Anthropic y casos negativos. | El analizador identifica ubicación, proveedor, contrato y motivos de exclusión sin ejecutar el código. |
| C2 · Producto | Crear la ficha de oportunidad y conectar Play a una corrida versionada del clasificador existente. | Una entrada sin datos queda en espera. Una aprobada entrena, entrega métricas y produce un diff reversible con pruebas. |

**Decisión después del primer flujo.** Si la red limita el entrenamiento por capas, seguir con el piloto de clasificación por datos y repetir el experimento de capacidad con una red más rápida. Si el modelo chico alcanza los objetivos del producto, reservar el clúster fragmentado para tareas donde la mejora justifique su costo.
