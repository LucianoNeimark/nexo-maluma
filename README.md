# Nexo

Nexo conecta las Macs de tu equipo para ajustar Qwen. En el ejemplo, el modelo aprende a clasificar consultas de soporte sobre envíos, pagos, devoluciones y cuentas.

## Visualizá el cómputo compartido en la Mac

[Nexo Nodo 1.2](docs/nexo-nodo.md) muestra el aporte por nodo en una ronda de clasificación, el ensayo histórico de Qwen 14B en tres Mac y una simulación interactiva de hasta 64 equipos. Incluye un laboratorio de destilación que funciona sin conexión.

## Entrená con el agente de Nexo

Abrí [Nexo Equipo](https://nexo-rondas.vercel.app/equipo/) con el archivo privado de operador `nexo-equipo.txt`. Elegí una meta de aciertos y el máximo de rondas. Podés cerrar el panel. Nexo mantiene el pedido en la nube y reparte los ejemplos entre los nodos disponibles.

- **Invitá al equipo.** Generá el código de aporte y compartilo por privado con personas de confianza. Guardá el archivo de operador para vos.
- **Aportá tu Mac.** Con el proyecto actualizado y preparado mediante `./nexo.sh setup`, abrí [Aportar-en-Nexo.command](examples/product/Aportar-en-Nexo.command), ingresá el código en la terminal y dejá esa ventana abierta. Este modo funciona sin VPN.

El agente guarda los ajustes y las métricas del conjunto sintético. Para calcular cada ronda necesita al menos una Mac. La [guía del agente](docs/agente-nexo.md) explica qué aprende, qué mide y qué queda en la nube.

## Opción local

En una Mac con Apple Silicon y Python 3.12, hacé doble clic en [Abrir Nexo Web.command](examples/product/cloud/Abrir%20Nexo%20Web.command) y dejá la terminal abierta. Desde [Nexo en Vercel](https://nexo-rondas.vercel.app/) controlás el coordinador local. La primera prueba usa tres nodos en esa misma Mac.

- [Usar solo esta Mac](https://nexo-rondas.vercel.app/#entrenar) te guía para conectar el navegador con tu Mac. Pulsá **Entrenar**, elegí las rondas y confirmá con **Empezar a entrenar**. En esa misma ventana podés elegir **Usar mis propios datos**.
- Para el kit privado por VPN, abrí [Aportar mi computadora](https://nexo-rondas.vercel.app/#aportar) y elegí **¿Usás el kit privado por VPN?**. Conectate a su VPN e ingresá la dirección privada y la clave en **Nexo Nodo**. La app muestra **Listo para entrenar** cuando espera trabajo y **Aporte recibido** cuando el coordinador confirma tu aporte.

Para sumar otras Macs, abrí [Nexo Coordinador.command](Nexo%20Coordinador.command) en la VPN del grupo y usá el panel que abre. En **Invitar → Copiar invitación** obtenés un mensaje con la guía. Compartí `Nexo-Nodo.zip`, la IP y la clave de sesión por privado con las personas de confianza. Esperá a que aparezcan sus Macs en el gráfico antes de entrenar.

En cada ronda, FedAvg reparte los ejemplos y combina los ajustes de los nodos. Si hay un informe de Nexo Lab, **Última prueba por capas** muestra por separado la latencia y las capas que se asignaron en esa prueba.

Para usar el panel local, abrí **Nexo.command** o ejecutá `./nexo.sh demo`. El [piloto para equipos](http://127.0.0.1:8765/#comunidad) sigue en `/#comunidad`.

[Cómo aportar una Mac y probar la red](empresas/README.md) · [Guion para la primera empresa](empresas/PILOTO.md) · [Análisis del repositorio](docs/producto.md) · [Entrenamiento por capas](docs/pipeline.md) · [MVP de las tres Mac](README-Nexo.md) · [Roadmap](ROADMAP.md) · [Guía para el equipo](docs/hackathon/README.md)

## Diseño inicial y otros experimentos

La primera propuesta exploró cómo distribuir la búsqueda de soluciones para un problema industrial. El ejemplo del taller documenta esa etapa del proyecto.

[Demo](#demo) · [Arquitectura](#arquitectura) · [Entrenamiento](#entrenamiento) · [Coordinador](#coordinador) · [Pruebas](#pruebas) · [Repositorios](#repositorios) · [Plan de entrega](#plan-de-entrega)

## Demo

Un taller necesita cortar piezas de distintas medidas. Cada barra que se ahorra vale dinero. La comunidad propone órdenes de corte y un programa verifica que estén todas las piezas, que ninguna se repita y que cada barra tenga capacidad suficiente.

**La escena del pitch.** El jurado elige un pedido. En tres países, agentes con modelos locales prueban soluciones en paralelo. El jurado corta la conexión de uno. Se ve qué trabajo quedó pendiente, quién lo retomó y cuánto costó. Al final desconectamos la red y enfrentamos al modelo ajustado con el original en pedidos que ninguno vio durante el entrenamiento.

### Una prueba que se entiende en veinte segundos

Para barras de longitud 10 y piezas de longitudes 6, 5, 3, 2, 2 y 2, asumimos que el corte no consume material. Cada pieza se coloca en la primera barra donde quepa.

| Orden de llegada | Barra 1 | Barra 2 | Barra 3 | Resultado |
|---|---|---|---|---|
| 6, 5, 3, 2, 2, 2 | 6 + 3 | 5 + 2 + 2 | 2 | 3 barras |
| 6, 2, 2, 5, 3, 2 | 6 + 2 + 2 | 5 + 3 + 2 | Libre | **2 barras** |

Como las piezas suman 20, dos barras son el mínimo. Cuando se alcanza esa cota podemos cancelar intentos pendientes. En otros pedidos la cota puede ser inalcanzable. En ese caso manda el presupuesto de búsqueda.

Este es un banco de pruebas. Para un taller real habría que incorporar el espesor del corte, las medidas disponibles y los sobrantes reutilizables. [FunSearch](https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/) ya exploró heurísticas de empaquetado en línea. Acá conocemos el pedido completo y podemos reordenarlo.

## Arquitectura

```mermaid
flowchart LR
    M["Misión pública"] --> C["Coordinador y cola"]
    C --> A["Argentina · agente A"]
    C --> B["Brasil · agente B"]
    C --> E["España · agente C"]
    A --> V["Verificador"]
    B --> V
    E --> V
    V --> D["Soluciones válidas"]
    D --> T["Ajuste LoRA"]
    T --> X["Evaluación reservada"]
    X -->|Mejora| R["Modelo versionado"]
    R -->|Siguiente ronda| C
```

**Primera versión.** Una máquina estable del equipo aloja el coordinador, la API y PostgreSQL. Los participantes autorizados instalan un cliente y fijan sus límites de tiempo, consumo y memoria. El cliente abre una conexión saliente por HTTPS. Puede usar una red privada como Tailscale en un despliegue cerrado. La VPN conecta equipos. Para cambiar de país hay que asignar el trabajo a otra máquina física.

| Componente | Responsabilidad | Qué sobrevive a un corte |
|---|---|---|
| Coordinador | Registra nodos, verifica compatibilidad y asigna intentos con vencimiento. | Cola, versiones, presupuesto y registro de eventos en almacenamiento persistente. |
| Agente local | Ejecuta el modelo, propone un orden de piezas y reporta progreso. | Modelo en caché. El intento incompleto se puede repetir. |
| Verificador | Reconstruye el plan, calcula barras usadas y descarta respuestas inválidas o repetidas. | Soluciones verificadas, puntajes y procedencia. |
| Entrenador | Ajusta un adaptador con ejemplos aprobados y guarda pesos y estado del optimizador. | Último punto de control válido. |
| Evaluador | Compara versiones con entradas reservadas. Solo promueve la que supera el criterio acordado. | Historial de versiones y opción de volver a la anterior. |

### Qué pasa si cambia una GPU

1. **Alta.** El agente declara modelo, versión, memoria, disponibilidad y precio. Una prueba corta mide rendimiento real. Un nodo nuevo recibe trabajo cuando termina de cargar los pesos.
2. **Asignación.** La cola reserva un intento por un tiempo limitado. El cliente renueva la reserva mientras progresa. La identidad del intento incluye misión, pedido, versión del modelo, versión del verificador y semilla.
3. **Baja.** Si vence la reserva, el coordinador vuelve a ofrecer el intento. Usa una nueva generación de reserva para excluir respuestas tardías. Una restricción única por intento y una transacción evitan acreditar el mismo trabajo dos veces.
4. **Recuperación.** Si cae el coordinador, se pausa la asignación. Al volver, recupera las reservas y el presupuesto persistidos. Reiniciar el coordinador por sí solo no restaura un entrenamiento sin un punto de control.

<details>
<summary>Contrato propuesto entre el agente y el coordinador</summary>

| Operación propuesta | Datos mínimos |
|---|---|
| `POST /nodes` | Identidad autenticada, hardware, modelos disponibles, límites y resultado de calibración. |
| `POST /leases` | Devuelve un intento, su reserva y el vencimiento medido por el servidor. |
| `POST /leases/{id}/heartbeat` | Generación de la reserva, progreso, tiempo y bytes utilizados. |
| `POST /results` | Identidad del intento y de la reserva, salida estructurada y consumo observado. |
| `GET /missions/{id}/events` | Flujo de eventos para mostrar asignaciones, bajas, reintentos, validación y cambios de versión. |

Ejemplo de una asignación y su resultado. Los identificadores de piezas empiezan en cero para distinguir las tres piezas de longitud 2.

```json
{
  "task": {
    "mission": "cortes-v1",
    "case_id": 42,
    "capacity": 10,
    "lengths": [6, 5, 3, 2, 2, 2],
    "model_version": "v1",
    "verifier_version": "first-fit-v1",
    "seed": 17
  },
  "lease": { "id": "L72", "generation": 2, "ttl_seconds": 90 },
  "result": { "lease_id": "L72", "generation": 2, "order": [0, 3, 4, 1, 2, 5] }
}
```

El servidor calcula el puntaje. El trabajador solo propone la permutación. Una reserva vencida se rechaza aunque el resultado sea correcto. Si dos semillas producen el mismo plan, se registra el costo de ambas y se conserva una sola copia para entrenar.

</details>

## Entrenamiento

**¿De quién es el cómputo?** Hay tres configuraciones. Conviene etiquetarlas en la interfaz para que se sepa qué parte hizo cada equipo.

| Modo | Cómputo de cada participante | Qué viaja por Internet | Cuándo usarlo |
|---|---|---|---|
| **Inferencia por tareas + ajuste central** | Cada GPU ejecuta un modelo completo que le cabe en memoria. Un entrenador aparte ajusta el modelo común. | Problemas, respuestas y versiones. | Primera demo. Las GPU pueden ser distintas. |
| **Ajuste federado** | Cada sede entrena localmente una copia del mismo modelo base con su adaptador. | Actualizaciones compatibles y métricas de cada ronda. | Empresas que conservan datos en sus instalaciones. |
| **Modelo dividido por capas** | Cada equipo ejecuta una etapa de la misma red. | Activaciones por paso y también gradientes si se entrena. | Cuando el modelo no entra en una sola máquina. Conviene disponer de réplicas por etapa. |

En el primer modo, cada sede puede usar un modelo distinto. Se filtran las mejores soluciones, se eliminan duplicados y se entrena un modelo alumno con ellas. Esta es **destilación supervisada**. Más adelante se puede estudiar aprendizaje por refuerzo con recompensas verificables y una política compartida.

### Qué respalda cada camino

- [Petals, tabla 3](https://arxiv.org/html/2312.08361v1) distribuyó BLOOM-176B entre 14 servidores de Europa y Norteamérica. Un cliente obtuvo alrededor de 0,8 tokens/s en generación secuencial. Para tareas independientes preferimos pagar el viaje de red por intento completo.
- [INTELLECT-2](https://arxiv.org/abs/2505.07291) separó la generación de intentos, el entrenamiento por refuerzo y la distribución de pesos de un modelo de 32B. [Reliquary-4B](https://www.reliqua.ai/research/rollout-selection-mechanism/paper) reporta 6,6 millones de intentos usados y unos 4,6 enviados por cada uno aprovechado. Más contribuciones pueden significar mucho cómputo descartado.
- [Agora](https://arxiv.org/abs/2607.13332) documenta preentrenamiento de un modelo de 8,6B durante 40 días con 330 nodos contribuyentes a lo largo de la corrida. Es un precedente para otra escala de trabajo. [La guía de participación](https://pluralis.ai/contribute/) especifica restricciones de región, latencia y hardware.
- [DiLoCo](https://arxiv.org/abs/2311.08105) estudia entrenar varios pasos locales antes de sincronizar grupos. Sus resultados de comunicación dependen del experimento.

<details>
<summary>Si queremos que todas las GPU entrenen, ¿cuántos datos se intercambian?</summary>

Usaríamos [Flower en modo de despliegue](https://flower.ai/docs/framework/how-to-run-flower-with-deployment-engine.html) y una adaptación de [FFA-LoRA](https://arxiv.org/abs/2403.12313). Con LoRA, el cambio de una matriz de pesos se representa como el producto de dos matrices más pequeñas, B y A, con una escala común.

1. Cada participante parte de la misma base, del mismo adaptador y de la misma A congelada por proyección. Se comprueban sus identificadores y versiones.
2. La GPU local entrena B con retropropagación. Envía únicamente el cambio de B. Hay que filtrar explícitamente los tensores que se serializan.
3. El agregador combina cambios de la misma ronda ponderados por cantidad de ejemplos válidos. Si no reúne suficientes contribuciones, espera o reintenta desde el último estado confirmado. Evalúa antes de promover la nueva versión.

Con A idéntica, promediar B y luego multiplicar por A equivale a promediar los productos. Si cambian las dos matrices, la equivalencia falla en general. [FLoRA](https://arxiv.org/abs/2409.05976) estudia otra estrategia para adaptadores heterogéneos.

**Presupuesto ilustrativo.** Rango 8, solo las proyecciones de consulta y valor (Q y V), matriz B transmitida en BF16. Cada parámetro ocupa 2 bytes. La cuenta es capas × rango × (salida de Q + salida de V) × bytes. [Definiciones de las proyecciones](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py).

| Configuración | Cálculo por equipo y sentido | Subida por nodo | Tres nodos, ida y vuelta |
|---|---|---:|---:|
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) | 24 × 8 × (896 + 128) × 2 | 384 KiB | 2,25 MiB |
| [Qwen2.5-32B](https://huggingface.co/Qwen/Qwen2.5-32B/blob/main/config.json) | 64 × 8 × (5120 + 1024) × 2 | 6 MiB | 36 MiB |

Son bytes del adaptador, excluyendo pesos iniciales, metadatos, optimizador, transporte y reintentos. **Cada nodo debe poder ejecutar la base.** Para 32,5 mil millones de parámetros a 4 bits, el mínimo teórico de pesos ronda 16,25 GB decimales antes de activaciones y memoria adicional. Tres tarjetas de 8 GB no forman una tarjeta de 24 GB en este modo.

El [cliente de FlowerTune](https://github.com/flwrlabs/flower/blob/main/examples/flowertune-llm/flowertune_llm/client_app.py) entrena y devuelve el estado del adaptador. El [servidor](https://github.com/flwrlabs/flower/blob/main/examples/flowertune-llm/flowertune_llm/server_app.py) también carga el modelo para inicializar y guardar. El ejemplo estándar usa su propia configuración de LoRA. Hay que modificarla para reproducir esta cuenta y presupuestar la GPU del entrenador.

</details>

## Coordinador

La pregunta más valiosa es **cuándo dejar de gastar cómputo en un pedido**. Si ya alcanzó el mínimo teórico, se termina. Si no lo alcanzó, ¿conviene pedir otro intento, recuperar uno perdido o dedicar la GPU a otro taller?

Un *world model* es un modelo de cómo cambia el sistema al tomar una decisión. Una GNN es una arquitectura que procesa grafos. Pueden combinarse. El aprendizaje por refuerzo sirve para aprender una política de decisión. No hace falta implementar los tres para lanzar la red.

| Estrategia | Qué necesita | Cuándo la probaría |
|---|---|---|
| Cola con vencimiento | Disponibilidad, capacidad y reintentos. | Primer control. Asigna al primer nodo compatible libre. |
| Menor tiempo de finalización | Medianas por modelo, GPU y tamaño de tarea. | Segundo control. Suma espera, descarga, inferencia y envío. |
| XGBoost | Historial de ejecuciones, caché, costo, fallos y calidad previa. | Predecir duración y probabilidad de mejora antes de asignar. |
| Modelo del mundo + planificación | Un simulador que actualice cola, caché, disponibilidad, presupuesto y mejor solución. | Cuando traer un modelo o duplicar una tarea hoy afecta las opciones de la siguiente ronda. |
| GNN temporal | Un grafo cambiante de nodos, enlaces y dependencias, con trazas de varias topologías. | Si importa dónde están las réplicas o qué tareas comparten enlaces. Una cola de tareas independientes puede no necesitarla. |
| Política aprendida por refuerzo | Entorno calibrado, recompensa y límites de costo. | Solo si supera en trazas reservadas a los controles anteriores. |

### Cómo se toma una decisión

- **Estado.** Tiempo restante, mejor plan, distancia a la cota, intentos previos, modelo en caché, costo, rendimiento y probabilidad de desconexión por nodo.
- **Acciones.** Esperar, cortar la búsqueda, asignar, repetir en otro nodo o preparar una réplica. Se eliminan primero opciones incompatibles por memoria, permisos, datos o presupuesto.
- **Predicción.** Simular los próximos tres eventos de cada alternativa. Puntuar la probabilidad de llegar al objetivo de calidad antes del plazo y cobrar también descargas, duplicados y trabajos perdidos.
- **Ejecución.** Aplicar solo la primera acción. Registrar predicción y resultado, actualizar el estado y volver a elegir. Si el predictor pierde calibración, volver a la regla simple.

**Ejemplo de decisión.** Quedan 25 segundos. Una GPU libre responde en 10 segundos pero necesita 40 para descargar los pesos. Otra está ocupada 5 segundos, ya tiene los pesos y tarda 12 en responder. Elegimos la segunda. Esta cuenta se resuelve con una regla. La pregunta de investigación es si se puede anticipar cuándo la espera, el enlace o la calidad de los intentos van a cambiar.

Si se prueba una **GNN temporal**, los nodos del grafo representan equipos y tareas. Las aristas representan compatibilidad, dependencias o transferencias con su tiempo y costo. Cada evento actualiza la representación de los vecinos. Primero se evalúa si predice mejor que XGBoost en equipos nuevos. Después se mide si esa mejora cambia qué tarea se asigna y cuántos pedidos se resuelven.

[WorldMPC](https://arxiv.org/abs/2611.32520) estudia decisiones de ejecución y recuperación de agentes. [SkyNomad](https://arxiv.org/abs/2601.06520) incorpora precio, disponibilidad y migración entre regiones. [Oort](https://www.usenix.org/conference/osdi21/presentation/lai) y [AAS](https://arxiv.org/abs/2612.13278) estudian selección de participantes para aprendizaje federado. Aplicar estas ideas a una comunidad de GPU es la hipótesis que hay que probar.

<details>
<summary>Ejemplo calculado · una GPU más barata puede hacerte perder el plazo</summary>

Argentina aporta un nodo fijo. Elegimos un segundo nodo para seis rondas de 90 segundos, con un plazo de 12 minutos. España ya tiene el modelo. Brasil debe descargar 1 GB decimal, con un cargo de USD 0,04 y la GPU facturada durante la descarga. Las dos opciones tienen permiso para procesar el mismo lote público.

| Segundo equipo | USD/h | Descarga | Fin | Costo variable | ¿Llega? |
|---|---:|---:|---:|---:|---|
| España | 1,20 | 0 s | 9 min | USD 0,180 | Sí |
| Brasil a 50 Mbps | 0,60 | 160 s | 11 min 40 s | USD 0,157 | Sí |
| Brasil a 40 Mbps | 0,60 | 200 s | 12 min 20 s | USD 0,163 | No |

El tiempo de descarga en segundos se calcula como 8.000 dividido por los Mbps efectivos. Son dos escenarios alternativos para Brasil, con tarifas inventadas para ilustrar la decisión. Se excluye el nodo fijo y se supone igual rendimiento por ronda. Esta cuenta es determinista. Para justificar un predictor habría que demostrar que anticipa mejor las variaciones reales de la red.

</details>

## Pruebas

### Qué comprobamos localmente

Con tres procesos de CPU se probaron 200 pedidos sintéticos de 48 piezas, barras de capacidad 100 y doce órdenes candidatos por pedido. Se usaron dos heurísticas de colocación y diez variaciones con ruido sobre el orden inicial.

| Prueba | Observación | Límite |
|---|---|---|
| Desconectar un proceso tras aceptar un lote | Se reasignaron 80 intentos. Las dos ejecuciones terminaron con los mismos 2.400 resultados únicos. | La caída se conocía de inmediato. No se midieron desconexiones reales por Internet. |
| Pasar de 2 a 12 candidatos por pedido | Solo mejoraron 3 de 200 pedidos. El consumo total bajó de 4.665 a 4.662 barras. | Los diez intentos extra cuestan cómputo. Falta superar a un optimizador clásico con igual presupuesto. |
| Reproducir los intentos en orden y parar al alcanzar la cota, tras al menos dos pruebas | 1.656 evaluaciones en vez de 2.400 para las mismas 4.662 barras. | El 31 % se refiere a intentos evitables en esta muestra. Si ya se lanzaron todos en paralelo, el ahorro puede ser nulo. |

**La lección para el producto.** Antes de sumar GPU, eliminá trabajo inútil. El modelo del mundo tiene que superar a una cola que ya usa la regla de parada.

<details>
<summary>Reproducir el ensayo con Python 3.10 o posterior, sin dependencias</summary>

Guardá el bloque como `relevo.py` y ejecutá `python3 relevo.py` en un directorio vacío. Escribe `ensayo.csv` e imprime el resumen. El identificador de cada intento es el par pedido y variante. La semilla se deriva de ambos. Se inyecta una entrega repetida para comprobar que no cambie el número de resultados. El verificador compara identificadores de piezas, capacidad y soluciones. Esta prueba usa procesos locales y no descarga ni entrena un modelo.

```python
"""Prueba local de búsqueda y reintentos con tres procesos independientes.
Python 3.10+. No requiere red, GPU ni modelo. No estima el costo de un despliegue.
Uso: python3 relevo.py [directorio_salida]
"""

import csv
import hashlib
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

COUNT, TRIES, BOUND = 200, 12, 100


def lengths(i):
    r = random.Random(20261213 + i)
    return [r.randint(11, 80) for _ in range(48)]


def pack(xs, k, seed):
    ids = list(range(len(xs)))
    r = random.Random(seed)
    jitter = [0, 0, 2, 2, 4, 4, 7, 7, 12, 12, 20, 20][k]
    ids.sort(key=lambda j: -xs[j] + r.uniform(-jitter, jitter))
    bins, space = [], []
    for j in ids:
        candidates = [b for b, free in enumerate(space) if free >= xs[j]]
        if candidates:
            b = min(candidates, key=lambda v: space[v]) if k % 2 else candidates[0]
        else:
            b = len(bins)
            bins.append([])
            space.append(BOUND)
        bins[b].append(j)
        space[b] -= xs[j]
    return bins


def check(xs, bins):
    return sorted(j for b in bins for j in b) == list(range(len(xs))) and all(
        b and sum(xs[j] for j in b) <= BOUND for b in bins
    )


def work(key):
    i, k = key
    return pack(lengths(i), k, 10_000 * i + k)


def worker(pipe):
    while True:
        batch = pipe.recv()
        if batch is None:
            return
        pipe.send("accepted")
        if pipe.recv() == "start":
            pipe.send([(key, work(key)) for key in batch])


def run(interrupt):
    clients = []
    ctx = mp.get_context("spawn")
    for _ in range(3):
        main, child = ctx.Pipe()
        pc = ctx.Process(target=worker, args=(child,), daemon=True)
        pc.start()
        child.close()
        clients.append((main, pc))
    live = list(range(3))
    answers = {}
    retried = 0

    def receive(j):
        if not clients[j][0].poll(30):
            raise TimeoutError(j)
        return clients[j][0].recv()

    def record(rows):
        for key, val in rows:
            if key not in answers:
                assert check(lengths(key[0]), val)
                answers[key] = val

    def assign(j, jobs):
        clients[j][0].send(jobs)
        ack = receive(j)
        assert ack == "accepted"

    for t, start in enumerate(range(0, COUNT, 20)):
        jobs = [
            (i, k) for i in range(start, min(start + 20, COUNT)) for k in range(TRIES)
        ]
        parts = {j: jobs[u :: len(live)] for u, j in enumerate(live)}
        for j in live:
            assign(j, parts[j])
        retry = []
        if interrupt and t == 4:
            lost = clients[2][1]
            lost.terminate()
            lost.join(10)
            assert not lost.is_alive()
            live.remove(2)
            retry = parts[2]
            retried += len(retry)
        for j in live:
            clients[j][0].send("start")
        for j in live:
            record(receive(j))
        if retry:
            for u, j in enumerate(live):
                assign(j, retry[u :: len(live)])
                clients[j][0].send("start")
            for j in live:
                data = receive(j)
                record(data)
                record(data)  # repetir la entrega para comprobar deduplicación
    for j in live:
        clients[j][0].send(None)
        clients[j][1].join(10)
        assert clients[j][1].exitcode == 0
    for main, _ in clients:
        main.close()
    assert len(answers) == TRIES * COUNT
    digest = hashlib.sha256(json.dumps(sorted(answers.items())).encode()).hexdigest()
    return answers, digest, retried


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    out.mkdir(parents=True, exist_ok=True)
    normal, h0, _ = run(False)
    fallen, h1, retries = run(True)
    assert normal == fallen and h0 == h1
    table = []
    runs = 0
    optimal = 0
    total_alt = 0
    for i in range(COUNT):
        vals = [len(fallen[(i, k)]) for k in range(TRIES)]
        lb = (sum(lengths(i)) + BOUND - 1) // BOUND
        done = 0
        best = 999
        # Repetición secuencial sobre las propuestas en orden fijo, sin latencia.
        for value in vals:
            done += 1
            best = min(best, value)
            if done >= 2 and best == lb:
                break
        assert best == min(vals)
        optimal += best == lb
        total_alt += best
        runs += done
        table.append(
            [i, min(vals[:2]), min(vals), min(vals[:2]) - min(vals), lb, done, best]
        )
    result = {
        "intentos_hasta_cota": runs,
        "barras_con_corte": total_alt,
        "optimos_certificados": optimal,
        "pedidos": COUNT,
        "intentos_por_pedido": TRIES,
        "intentos_validos_unicos": len(fallen),
        "reasignados": retries,
        "resultados_identicos": h0 == h1,
        "sha256": h1,
        "mejoran_con_12": sum(v[3] > 0 for v in table),
        "barras_mejor_de_dos": sum(v[1] for v in table),
        "barras_mejor_de_doce": sum(v[2] for v in table),
    }
    with (out / "ensayo.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "pedido",
                "mejor_de_2",
                "mejor_de_12",
                "diferencia",
                "cota_inferior",
                "evaluaciones_con_corte",
                "resultado_con_corte",
            ]
        )
        w.writerows(table)
    print(json.dumps(result, ensure_ascii=False, indent=2))
```

</details>

### Qué tiene que demostrar una corrida internacional

1. **Definir el examen antes de empezar.** Reservar 60 pedidos inéditos y una meta de barras para cada uno. Separar las familias de pedidos entre entrenamiento, validación y examen final. Definir el plazo y el tope de gasto antes de comparar políticas.
2. **Medir la infraestructura.** Usar equipos autorizados de al menos dos países. Registrar versión y cuantización del modelo, bytes, tiempo en cola, descarga inicial, primer token, tiempo total y consumo por equipo. Doce tareas de calibración por nodo sirven para arrancar. Son pocas para estimar fallos raros.
3. **Comparar con controles.** Repetir con una GPU central, una cola con reintentos, el menor tiempo estimado y el planificador predictivo. Misma regla de parada, semillas, presupuesto y tareas. Comparar también contra búsqueda clásica. Inyectar el mismo corte de 30 s y repetir con tres semillas. Mantener separadas las pruebas reales y las reproducciones de trazas.
4. **Evaluar coordinación.** Medir pedidos únicos que cumplen la meta dentro del plazo. Contar una sola vez cada pedido, incluir el costo de duplicados y registrar latencia p95, fallos y costo por pedido resuelto. Conservaríamos el predictor si resuelve al menos un 15 % más de pedidos que el mejor control simple al mismo costo. Si el control resuelve cero, informar cantidades absolutas.
5. **Evaluar aprendizaje.** Con la red apagada, medir la primera solución del modelo original y la del ajustado en el mismo conjunto final, con igual límite de tokens. Informar planes inválidos, barras por pedido y resultados por familia. Si el alumno solo memoriza o empeora, conservar la versión anterior.

### Qué puede matar la idea

| Objeción | Cómo decidir |
|---|---|
| Una GPU central cuesta menos. | Incluir coordinación, esperas, transferencia, validación y energía. Si los datos pueden reunirse y una GPU gana en costo y calidad, usarla. |
| El mejor algoritmo de corte no necesita IA. | Medirlo. Un buen resultado clásico justifica la plataforma de cómputo, pero por sí solo no justifica entrenar el modelo. |
| Un voluntario devuelve basura o reclama trabajo ajeno. | Recalcular el puntaje, deduplicar y auditar una muestra. Una respuesta correcta acredita una solución, no demuestra qué hardware la produjo. Evitar pagos automáticos por cómputo declarado. |
| Una empresa no puede compartir sus ejemplos. | Despliegue privado entre participantes aprobados. Mantener los datos locales reduce su circulación, pero las actualizaciones pueden revelar información. Evaluar agregación segura y privacidad antes de usar datos sensibles. |

**Dos públicos distintos.** Para la comunidad, empezar con problemas públicos, entradas acotadas, datos con permiso de uso y resultados verificables. Los agentes solo aceptan operaciones predefinidas. El servidor del modelo queda local y la cola vive detrás de la API. Para empresas, el caso defendible es colaborar entre sedes cuando centralizar datos resulta difícil, como en el [prototipo industrial FLaME](https://www.isst.fraunhofer.de/en/fields-of-application/industrial-manufacturing/projects/FLaME.html).

## Repositorios

La ruta corta es **un servidor local de inferencia, una cola persistente, un verificador y una evaluación**. La lista distingue las piezas de implementación de los antecedentes para leer. Son alternativas, no dependencias instaladas.

### Lo primero que probaría

| Repositorio | Qué aprovecharía | Límite |
|---|---|---|
| [llama.cpp · servidor](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | Correr un modelo cuantizado cerca de cada agente y consultar la API local. | Cada nodo necesita memoria suficiente. |
| [pg-boss · colas](https://github.com/timgit/pg-boss/blob/master/docs/api/queues.md) | Trabajos persistentes en PostgreSQL, vencimientos y señales de actividad. | Solo en el coordinador. El agente remoto habla con nuestra API y el validador deduplica. |
| [FunSearch](https://github.com/google-deepmind/funsearch) | Leer las heurísticas y la evaluación de empaquetado en una dimensión. | Su variante en línea y nuestra variante con reordenamiento tienen reglas distintas. |
| [PEFT](https://github.com/huggingface/peft) y [TRL](https://github.com/huggingface/trl) | Entrenar el adaptador del alumno con soluciones verificadas mediante ajuste supervisado. | El examen debe quedar fuera de la selección de ejemplos. |
| [FlowerTune LLM](https://github.com/flwrlabs/flower/tree/main/examples/flowertune-llm) | Pasar del ajuste central a la agregación entre participantes. | La [configuración por defecto](https://flower.ai/docs/examples/flowertune-llm.html) simula clientes. Para equipos reales hay que usar despliegue. |
| [Tailscale](https://github.com/tailscale/tailscale) | Conectar sedes autorizadas en una red privada opcional. | Medir latencia y velocidad reales. [Un enlace puede usar un relé](https://tailscale.com/docs/reference/connection-types). |

### Redes de participantes e inferencia

| Proyecto | Qué mirar |
|---|---|
| [AI Commons](https://github.com/tartalonllc/ai-commons) | Antecedente directo de un coordinador que divide una tarea en trabajos para voluntarios. |
| [AI Horde](https://github.com/Haidra-Org/AI-Horde) | Cola distribuida para generación de imágenes y texto. Comparar selección de trabajadores y límites de uso. |
| [WebLLM](https://github.com/mlc-ai/web-llm) | Inferencia en el navegador con WebGPU para colaboradores sin instalación. Medir descarga y memoria antes de prometer acceso por QR. |
| [Pooled](https://github.com/Nehanth/pooled/blob/main/docs/architecture.md) | Capas de un mismo modelo en varios navegadores, con WebRTC. Útil para estudiar el costo de cada salto. |
| [Petals](https://github.com/bigscience-workshop/petals) | Partición de modelos grandes por Internet y recuperación cuando se pierden servidores. |
| [Hivemind](https://github.com/learning-at-home/hivemind) | Descubrimiento de pares y aprendizaje descentralizado. Alternativa al coordinador federado. |
| [PRIME-RL](https://github.com/PrimeIntellect-ai/prime-rl) y [Reliquary](https://github.com/reliquadotai/reliquary) | Separación de inferencia y entrenamiento, validación de intentos y recompensas verificables. |
| [Prime-DiLoCo](https://github.com/PrimeIntellect-ai/prime-diloco) | Grupos elásticos y sincronización con poca comunicación. [OpenDiLoCo](https://github.com/PrimeIntellect-ai/OpenDiLoCo) sirve de referencia histórica y avisa que dejó de mantenerse. |

### Planificación y modelos alternativos

| Implementación | Qué idea probar |
|---|---|
| [Gavel](https://github.com/stanford-futuredata/gavel) · [OSDI](https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak) | Medir rendimiento por combinación de GPU y tarea. Una misma tarjeta cambia de posición según la carga. |
| [Vidur](https://github.com/microsoft/vidur) · [paper](https://arxiv.org/abs/2405.05465) | Simular inferencia desde mediciones de hardware. Hay que agregar la disponibilidad y los enlaces de nuestra red. |
| [Oort](https://github.com/SymbioticLab/Oort) · [paper](https://www.usenix.org/conference/osdi21/presentation/lai) | Valorar velocidad y utilidad de los datos de un cliente federado. Reservar algo de exploración para nodos nuevos. |
| [XGBoost](https://github.com/dmlc/xgboost) | Primer predictor para telemetría tabular. Contrastar contra medianas por tipo de máquina. |
| [Decima](https://github.com/hongzimao/decima-sim) · [SIGCOMM](https://web.mit.edu/decima/content/sigcomm-2019.pdf) | Estudia grafos de tareas y aprendizaje por refuerzo en Spark. Usar [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) si las dependencias justifican una GNN. |
| [DreamerV3](https://github.com/danijar/dreamerv3) · [paper](https://arxiv.org/abs/2301.04104) | Referencia para aprender con futuros simulados. Requeriría modelar el entorno de entrenamiento y su recompensa. |
| [SkyPilot](https://github.com/skypilot-org/skypilot) · [NSDI](https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng) | Aprovisionar recursos propios o alquilados en varias nubes. El registro de voluntarios es una capa aparte. |
| [Ray](https://github.com/ray-project/ray) | Distribuir tareas dentro de infraestructura administrada por el equipo. Mantener a los voluntarios detrás de la API de trabajos. |

## Plan de entrega

| Frente | Primera entrega | Criterio de aceptación |
|---|---|---|
| Problema y datos | Generador, verificador y dos heurísticas. | Rechazar piezas duplicadas y sobrecapacidad. Reproducir el ejemplo de dos barras. |
| Red | Coordinador y dos clientes en ubicaciones distintas. | Cortar uno después de tomar una tarea y aceptar el resultado del reemplazo una sola vez. |
| Inferencia | Un modelo pequeño por nodo, con una salida estructurada. | Registrar planes inválidos y comparar calidad, tiempo y costo contra las reglas. |
| Interfaz | Pedido, barras, máquinas conectadas, versión, reintentos y presupuesto. | Ver en vivo qué máquina hizo cada intento y qué pasó al cortarla. |
| Aprendizaje | Adaptador central y examen reservado. | Repetir la evaluación sin colaboradores. Si no mejora, publicar el resultado negativo y mantener la versión inicial. |

**Orden de recorte.** Si queda poco tiempo, priorizar dos equipos reales, una desconexión visible y un resultado verificable. Dejar para después la migración predictiva, el ajuste federado y la GNN. Si se corre todo en una notebook, presentar el ensayo como una simulación local.

**Qué ofreceríamos como producto.** Un equipo publica su propio desafío con un verificador, suma colaboradores que deciden cuánto aportar y puede descargar el modelo resultante si pasa la evaluación y las licencias permiten distribuirlo. La promesa a validar es cuánto mejora ese modelo por hora de GPU aportada.
