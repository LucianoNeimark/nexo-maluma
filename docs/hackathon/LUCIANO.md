# Luciano · Entrenar y servir un modelo fragmentado

Sos responsable del motor de paralelismo por capas de Nexo. Leé `README-Nexo.md` y `docs/hackathon/README.md` antes de implementar. Trabajá en `codex/luciano-split` desde el commit base común indicado en el índice. Verificá la rama y preservá cambios ajenos. Ejecutá el plan completo en incrementos funcionales, probá cada logro y seguí hasta integrar entrenamiento, recuperación e inferencia. Si falta hardware, completá las pruebas locales y dejá instrucciones reproducibles para la validación física.

Editá únicamente `nexo/pipeline/**`, incluido `api.py`, `scripts/split_*.py`, `tests/test_pipeline*.py` y `docs/pipeline.md`. Podés extender `macos/**` y `scripts/build_app.sh` manteniendo compatible el cliente v1. Max integra el servidor y Martín implementa la interfaz. Consumí los contratos del índice sin importar módulos de Martín.

## Partí de una referencia reproducible

Reutilizá el entorno del repo. Si falta, ejecutá `./nexo.sh setup` para prepararlo. Corré primero la suite existente sin Internet.

```sh
git status --short --branch
export HF_HUB_OFFLINE=1
./nexo.sh test
```

1. **Partición real.** Usá el Qwen2.5 de 24 capas fijado en `nexo/weights.py`. Generá un manifiesto versionado con revisión, tokenizer, cuantización, intervalos contiguos y hashes. Cada proceso carga únicamente los tensores asignados antes de materializar pesos. Resolvé embeddings compartidos y cabeza de salida. Evitá cargar el modelo completo incluso en el coordinador. Empezá con dos etapas y luego tres de ocho capas. Rebalanceá con memoria y tiempos medidos.

2. **Gradientes entre equipos.** Prepará una referencia monolítica con idénticos datos, semilla, precisión, LoRA y optimizador. Activá adaptadores en cada etapa. Enviá activaciones hacia adelante, calculá la pérdida al final y devolvé gradientes de activaciones mediante `mx.vjp` local o equivalente. Acumulá por microbatch, sincronizá cada actualización y evitá mezclar versiones. Compará logits, pérdida, gradientes y adaptadores tras un paso y varios. Registrá errores máximos absolutos y relativos, tolerancias justificadas por precisión y fallá ante divergencias o valores no finitos. Verificá que cambien parámetros de la primera etapa.

3. **Integración.** Implementá `nexo.pipeline.api.install(admin, *, runs, token)` síncrona. Registrá `GET /api/pipeline/state` y `POST /api/pipeline/{start,stop,resume,classify}`. Respetá esquemas y respuestas del índice, incluidos `stages` y `metrics`. Leé tareas validadas desde `runs/tasks/<task_id>`. Usá el único `asyncio.Lock` compartido `admin.state.training_lock` durante toda la corrida, también al reanudar. Liberalo en `finally` tras detener los procesos. Probá con una aplicación de prueba independiente mientras Max integra.

4. **Red.** Devolvé la app ASGI que Max monta en `/pipeline` del puerto VPN 8766. Ruta interna `/v1`, externa `/pipeline/v1`. Autenticá Bearer dentro del módulo. Cada cliente inicia conexiones al coordinador, ubicado en la etapa central con tres Macs. Usá HTTP binario acotado o WebSocket con dependencias propias. Validá dimensiones, tipos, tamaño e identidad de corrida, etapa, paso e intento. Rechazá duplicados y resultados vencidos. Evitá pickle y registros con secretos.

5. **Recuperación.** Guardá por etapa adaptadores, optimizador, planificación, RNG y cursor de datos. Publicá atómicamente un manifiesto global solo tras verificar todas las partes del mismo paso y conservar una réplica recuperable en otro equipo. Inyectá desconexiones y escrituras parciales. Reasigná la etapa a otra Mac, reanudá desde el último paso confirmado y compará con la corrida ininterrumpida. Documentá cómo cambiar de coordinador y restablecer acceso autorizado.

6. **Servicio y capacidad.** Serví `classify` con el último checkpoint validado, respetá el umbral y devolvé `fallback` si falta una etapa. Compará una, dos y tres Macs con carga idéntica. Medí memoria máxima por equipo, tráfico, espera, tokens/s, calidad y latencias p50/p95. Probá un modelo cuya configuración exceda la memoria disponible individual con evidencia verificable y sin forzar agotamiento.

## Cerrá con evidencia

Implementá y ejecutá estos comandos locales. Documentá en `docs/pipeline.md` los comandos por Mac, resultados reales, limitaciones y cómo reproducir fallos. Separá procesos locales de equipos físicos.

```sh
./nexo.sh test tests/test_pipeline*.py
.venv/bin/python -m scripts.split_benchmark --local --stages 1 2 3
./nexo.sh test
git diff --check
```

Hacé un commit por logro verificable, sin pesos, claves ni datos privados. Subí únicamente tu rama si tenés autorización explícita.
