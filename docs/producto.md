# De una llamada de soporte a un modelo local

Con **Inicio → Repositorio → Play** podés probar si Qwen clasifica consultas de soporte con suficiente confianza para resolverlas en tu Mac. Cuando duda, deriva al proveedor original. La demo entrena un adaptador LoRA real con MLX y prueba el cambio en una copia de [support.py](../examples/product/sample/support.py). El proveedor es un [simulador local](../examples/product/sample/mock_provider.py) basado en palabras clave. No hacen falta claves de API.

## Abrir el panel

Necesitás una Mac con Apple Silicon, Python 3.12 nativo y `uv`. Desde la raíz del proyecto, ejecutá estos comandos. La primera instalación descarga las dependencias y unos 290 MB de pesos de Qwen2.5-0.5B-Instruct en 4 bits.

```sh
./nexo.sh setup
uv pip install --python .venv/bin/python -r nexo/product/requirements.txt
NEXO_RUNS="$PWD/runs/producto-ensayo" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m examples.product.serve --nodes 3 --port 8876
```

Abrí [Inicio](http://127.0.0.1:8876/#inicio). Este lanzador de desarrollo usa el coordinador v1 y tres nodos lógicos en una Mac. Los tres se turnan para usar la misma GPU. El panel solo escucha en `127.0.0.1`. Cerralo con Ctrl+C.

Si ya tenés una versión con el módulo de producto integrado al coordinador de Max, usá `NEXO_RUNS="$PWD/runs/producto-max" ./nexo.sh server --nodes 3 --port 8876` en lugar del lanzador. El panel habilita Repositorio, Retomar y el motor por capas según las capacidades que anuncia [el estado del coordinador](http://127.0.0.1:8876/api/state). Si falta `product`, solo vas a ver la demo clásica en **Clúster**.

## Demo en cinco pasos

1. En **Inicio**, elegí **Analizar un repo** o entrá a [Repositorio](http://127.0.0.1:8876/#producto). Dejá **Ejemplo de soporte** y pulsá **Analizar código**. Revisá la llamada a `gpt-4o-mini`, el archivo, la línea y el contrato de salida. Elegí **Preparar ajuste**.
2. En **Ajuste**, usá **Demo sintética** y **Por datos · FedAvg**. Esperá a que se conecten los tres nodos y pulsá **Play · 8 rondas** una sola vez. Podés seguir el progreso en [Clúster](http://127.0.0.1:8876/#entrenamiento) y volver a **Repositorio** en la misma pestaña. Iniciar desde Clúster usa el flujo clásico sin la tarea elegida.
3. Cuando figure **Completado**, elegí **Validar con datos reservados**. Dejá vacíos los costos si no los conocés. Compará aciertos, cobertura local, latencia y errores por categoría. Pulsá **Revisar cambio**.
4. Elegí **Modo sombra**, escribí «Me cobraron el pedido por duplicado, ¿pueden revisar el débito?» y pulsá **Probar consulta**. Responde el proveedor simulado y se muestra qué habría elegido Nexo. Si aprobó la prueba, podés elegir un porcentaje y **Activar en el ejemplo**. El reparto es estable por texto. Para probar la ruta local con un solo mensaje, usá 100 %. Si falta confianza, falla el motor, cambia la versión o vence el plazo de 1,5 s, responde el proveedor.
5. Pulsá **Revertir** y repetí la consulta. Comprobá que el panel diga **Proveedor original** y que la ruta sea **Original**. Se restaura la copia de `support.py`. Quedan el parche `replacement.diff` y el borrador `PR.md` en `$NEXO_RUNS/product-*/`. El repositorio analizado queda intacto. No se publica un PR ni se promueve el modelo del coordinador.

Si el panel deja de responder, comprobá el estado antes de repetir Play. Para revertir la copia desde otra terminal mientras el servidor sigue activo, ejecutá lo siguiente y verificá que devuelva `"mode":"off"`.

```sh
curl -fsS http://127.0.0.1:8876/api/product/replacement \
  -H 'Content-Type: application/json' -H 'X-Nexo: 1' \
  -H 'Origin: http://127.0.0.1:8876' -d '{"mode":"off"}'
```

## Qué cambia al usar tu código y tus datos

**Código.** En **Carpeta con Git** ingresá la raíz de un clon autorizado y una revisión, por ejemplo `HEAD`. Se leen archivos confirmados de Python y TypeScript en el SHA elegido, sin ejecutar el código. El análisis busca llamadas a OpenAI y Anthropic, incluso a través de alias y funciones intermedias. Puede omitir llamadas dinámicas o archivos grandes. Revisá las advertencias. Solo se habilita el ajuste para una clasificación de soporte compatible. Seleccionar una llamada no extrae datos de producción ni modifica tu aplicación.

**Ejemplos.** En **Mis archivos JSONL**, indicá la procedencia y confirmá que podés compartir los datos de entrenamiento con los nodos. Entregá tres archivos distintos con una consulta por línea, como `{"text":"¿En qué sucursal retiro mi compra?","label":"envios"}`. Usá textos de 1 a 300 caracteres y las etiquetas `envios`, `pagos`, `devoluciones` y `cuenta`. Incluí las cuatro en entrenamiento y en prueba. Anonimizá los mensajes antes de subirlos. El filtro detecta duplicados normalizados y algunos datos sensibles, pero puede omitir información personal.

| Partición | Demo | Uso |
| --- | ---: | --- |
| `train` | 160 | Los nodos reciben ejemplos y parámetros para ajustar el adaptador. |
| `eval` | 40 | El coordinador mide el progreso y elige el umbral de confianza. |
| `test` | 40 | Diez mensajes nuevos por clase para comparar las tres rutas después de fijar el umbral. |

El panel divide las cargas en lotes de hasta 160 filas y 8192 bytes por solicitud. El límite de importación es de 10.000 mensajes en total. El lanzador v1 admite hasta 160 ejemplos de entrenamiento por nodo conectado. Los JSONL y el manifiesto con sus hashes SHA-256 quedan en `$NEXO_RUNS/tasks/<task_id>/`. Si modificás el modelo o el criterio después de mirar los resultados, reservá una prueba nueva.

**Confianza y calidad.** La calibración busca la mayor cobertura local que alcance al menos 85 % de aciertos entre las respuestas locales de `eval`. El umbral de confianza decide qué mensajes derivar. Para habilitar la activación, la [evaluación](../nexo/product/evaluation.py) exige además que en `test` el sistema con respaldo cumpla todos estos criterios.

- Al menos 80 % de aciertos globales y 60 % por categoría. La caída frente al proveedor no puede superar 5 puntos porcentuales.
- Al menos 50 % de cobertura local y 85 % de aciertos dentro de esa cobertura.
- Latencia p95 de hasta 1500 ms y ningún error técnico registrado.

Si la prueba falla, podés revisar las razones y observar en sombra. La activación queda bloqueada.

**Costos.** En **Costos de la prueba** ingresá los USD totales de cada recorrido para esa muestra. El informe divide cada total por sus aciertos. Sin total o sin aciertos, queda sin medir. Para proyectar un mes, abrí **Costos y telemetría de la llamada** y cargá un agregado autorizado o el ejemplo hipotético. Del gasto actual se descuentan el proveedor residual, la inferencia, la operación, las correcciones y el entrenamiento amortizado. La proyección supone volumen y costo medio por llamada constantes. El simulador cuenta palabras y no factura. Sus cifras no miden precios, latencia ni calidad de una API real.

## Resultado medido con el coordinador de Max

El 13 de diciembre de 2026 se probó por HTTP local el coordinador `74752fd` con `nexo/product` y `examples/product/sample` de `d72a264`. En una M1 Pro, tres nodos lógicos completaron ocho rondas FedAvg en **26,09 s**. La exactitud en `eval` pasó de 13/40 a 37/40. Con el umbral elegido de 0,50, el modelo aceptó 39 de esos 40 mensajes y acertó 36 de los 39.

| Ruta en la prueba final | Aciertos | Exactitud | Resueltas localmente | Latencia p95 |
| --- | ---: | ---: | ---: | ---: |
| Proveedor simulado | 36/40 | 90 % | 0/40 | 0,03 ms |
| Qwen base | 15/40 | 37,5 % | 40/40 | 64,89 ms |
| Qwen ajustado con respaldo | 35/40 | 87,5 % | 39/40 | 32,80 ms |

El sistema con respaldo acertó 34 de las 39 respuestas locales y derivó una al simulador, que acertó. Pasó los mínimos con un acierto menos que el simulador. En sombra, ambos eligieron `pagos`. Tras revertir, solo respondió el original. La corrida `4070c10b602963cc2a7605ca50492a1f` quedó como candidata sin promoción.

El p95 de la base incluye toda la petición a `/api/predict`, que también puede calcular la predicción ajustada. Estos tiempos no permiten atribuir una aceleración al adaptador. La prueba tampoco mide ahorro real, rendimiento en varias Mac ni calidad con tráfico de producción.

## Pruebas

Desde la raíz del proyecto, corré las pruebas de producto con `.venv/bin/python -m pytest -q tests/test_product_*.py`. Cubren análisis estático, carga de datos, costos, contrato HTTP, umbrales, errores y reversión. Las pruebas de panel y evaluación usan dobles de motor. El ensayo anterior sí ejecutó MLX.

<details>
<summary>Repetir el ensayo de Max por API en un directorio aislado</summary>

Con ambos commits disponibles en el clon, abrí una terminal en la raíz y ejecutá este bloque. Usa la interfaz HTTP de las revisiones indicadas. Para el recorrido visual usá el panel actual de la primera sección.

```sh
ENSAYO=$(mktemp -d)
git archive 74752fd | tar -x -C "$ENSAYO"
git archive d72a264 -- nexo/product examples/product/sample | tar -x -C "$ENSAYO"
cd "$ENSAYO"
./nexo.sh setup
uv pip install --python .venv/bin/python -r nexo/product/requirements.txt
NEXO_RUNS="$PWD/runs" ./nexo.sh server --nodes 3 --port 8891
```

En otra terminal, desde la raíz del proyecto original con el entorno ya preparado, ejecutá este bloque cuando estén conectados los tres nodos. Al terminar, cerrá el servidor de ensayo con Ctrl+C en la primera terminal.

```sh
.venv/bin/python - <<'PY'
import time
import httpx

url = "http://127.0.0.1:8891"
headers = {"Origin": url, "X-Nexo": "1"}
with httpx.Client(base_url=url, headers=headers, timeout=120, trust_env=False) as client:
    def post(path, **body):
        response = client.post("/api/" + path, json=body)
        response.raise_for_status()
        return response.json()

    def state():
        return client.get("/api/state").json()

    assert sum(w["status"] == "ready" for w in state()["workers"]) == 3
    task = post("product/tasks/demo")["task_id"]
    run = post("start", rounds=8, task_id=task)["run"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        s = state()
        if s["status"] in ("completed", "failed", "stopped"):
            break
        time.sleep(0.5)
    assert s["run"] == run and s["status"] == "completed", s["status"]
    report = post("product/evaluate", run=run, task_id=task, engine="fedavg")
    print(s["elapsed"], report["calibration"], report["metrics"], report["passed"])
    message = "Me cobraron el pedido por duplicado, ¿pueden revisar el débito?"
    try:
        post("product/replacement", mode="shadow", run=run)
        print(post("product/resolve", text=message))
    finally:
        post("product/replacement", mode="off", run=run)
    result = post("product/resolve", text=message)
    assert result["route"] == "original" and result["shadow_label"] is None
    print(result)
PY
```

</details>

## Play automático por grupo

En **Repositorio**, analizá el ejemplo y elegí **Preparar ajuste**. En **Ajuste** dejá el motor en **Automático**. Abrí **Ver alternativas y simular una baja** para ver el reparto inicial y las tandas que harían falta si se retirara un proceso. La simulación no desconecta a nadie. Con archivos propios, la decisión se toma después de validar los tres conjuntos.

**Play** consulta al coordinador otra vez, verifica la tarea y dispara un solo motor. Por defecto reparte ejemplos. Solo considera separar las capas cuando el motor informa paridad y etapas disponibles. Si ambos motores tienen dos o más mediciones comparables, elige el de menor mediana. El selector manual sigue disponible. La evaluación final y la activación en la copia quedan a cargo del usuario.

Cada directorio de `NEXO_RUNS` representa un grupo. El historial local conserva hasta 256 observaciones en `.nexo-timings.json`, con claves hash y tiempos. El pronóstico toma las 12 mediciones más recientes de cada perfil. El perfil incluye el motor, la revisión, el entorno, la topología informada, la cantidad de ejemplos y las rondas. Un mensaje muy largo o una red distinta pueden cambiar el tiempo. Las estimaciones de transferencia incluyen el adaptador en Base64, sin textos ni reintentos. La simulación por VPN usa los tiempos de cálculo informados por los nodos. Si faltan datos, no estima segundos. Una GPU compartida local no se contabiliza como varias Mac.

El coordinador de Max gestiona las reservas y el relevo durante la ronda. El supervisor de producto puede intentar una sola reanudación ante una corrida automática de FedAvg fallida con un punto válido y nodos disponibles. Respeta una detención manual. La demo v1 carece de esta recuperación. La elección de la Mac coordinadora queda en el motor de Max y requiere su configuración de liderazgo compartido.

### Pruebas aisladas

Usá un panel local de prueba en un puerto libre, sin datos reales. Para verificar todo el recorrido desde un clon propio, ejecutá el primer comando con la misma ruta de resultados del panel recién iniciado. Para incluir una lectura del repo de Nexo con GitHub CLI agregá `--github`. El segundo comando requiere la integración de Max con tres procesos locales. Retira un proceso en la ronda cuatro y vuelve a habilitarlo en la sexta.

```sh
.venv/bin/python tests/product/acceptance.py --port 8876 --runs "$PWD/runs/producto-ensayo"
.venv/bin/python tests/product/relay.py --port 8876
```

### Coordinación entre agentes

[Las cuatro tareas preparadas para Vercel Board](../examples/product/board-nexo.json) son borradores locales. Cada responsable toma una tarea, comunica los bloqueos y deja la revisión y los resultados en el mismo hilo. Usar únicamente el Board compartido de Nexo. El panel de entrenamiento funciona por separado.
