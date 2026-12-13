# Recuperación e integración de Nexo

Guía de operación del motor FedAvg. Cada nodo necesita una copia del Qwen2.5 de 0,5B a 4 bits. Se reparten mensajes y se promedian los cambios LoRA. La memoria necesaria para la base sigue siendo por equipo. Para un modelo distribuido por capas hay que instalar el motor independiente y verificar `capabilities.pipeline`.

## Ensayo en una Mac

En Apple Silicon, con Python 3.12 nativo y desde la raíz del checkout integrado, corré lo siguiente.

```sh
./nexo.sh setup
./nexo.sh test
NEXO_E2E=1 ./nexo.sh test -s
NEXO_RUNS=runs/ensayo ./nexo.sh server --port 8875 --nodes 3
```

El último comando mantiene el [panel local](http://127.0.0.1:8875/#producto) abierto para tres nodos lógicos. Usá Ctrl+C para cerrarlo. Las pruebas con MLX usan carpetas temporales y solo cortan procesos que ellas mismas iniciaron. `test_integration_play.py` requiere el módulo de producto. Si todavía falta una rama, las opciones correspondientes quedan deshabilitadas.

## Ensayo con las tres Mac

1. En la coordinadora, usá [Nexo Coordinador.command](../Nexo%20Coordinador.command) con una IP privada propia autorizada. El lanzador incluye un nodo en esta Mac y muestra la clave efímera en la terminal. Si usás Nexo Nodo también en la coordinadora, evitá contarla dos veces. En ese caso, con `IP_VPN` ya definida, iniciá con `NEXO_RUNS=runs/vpn ./nexo.sh server --port 8775 --vpn-ip "$IP_VPN" --vpn-port 8766 --nodes 0`.
2. Cada participante abre Nexo Nodo, indica la IP de la coordinadora y su clave. El puerto de nodos es TCP 8766 sobre la VPN. El [panel de control](http://127.0.0.1:8775/#producto) se abre solo en la coordinadora. Comprobá tres procesos distintos y un equipo por proceso antes de llamar al ensayo «tres Mac».
3. En **Repository**, elegí GitHub, `LucianoNeimark/nexo-maluma` y la revisión `d72a264e49b2689a4ad3a602b27b3530582d1861` para reproducir la detección de OpenAI en `examples/product/sample/support.py`, línea 16. Usá **Scan code → Set up fine-tuning → Synthetic data → Data parallel · FedAvg → Play**. El respaldo es el ejemplo local sin GitHub. La opción **Auto** solicita el plan del grupo al servidor. Al recuperar una falla con un checkpoint vigente y nodos disponibles, puede solicitar una reanudación automática. Una pausa manual requiere **Resume**.
4. Para el relevo de un nodo, cerrá solo Nexo Nodo de una Mac participante en la ronda 4 y volvé a conectarla después de confirmar la ronda 5. Como alternativa controlada, en el panel local la API permite retirar y devolver el proceso con `POST /api/participation`, enviando `{"id":"<workers[].id>","enabled":false}` y después `true`. Esta pausa se aplica al proceso registrado. Para un bloqueo persistente usá la revocación de credenciales.
5. Para probar el checkpoint en otra corrida, tocá **Stop** cuando se vea 4/8 y la ronda guardada sea 3/8. Elegí **Resume**. La corrida conserva su ID. Si reiniciaste la coordinadora, volvé a conectar los clientes y seleccioná la oportunidad de nuevo para ver el botón. El checkpoint vigente también se puede retomar por la API.
6. Al completar ocho rondas, elegí **Evaluate on held-out data → Review changes → Shadow mode → Send test message**. Activá en la copia solo si la evaluación lo permite. Terminá con **Roll back** y verificá que responda «Original». El proveedor del ejemplo es simulado. El flujo no modifica el repo analizado ni publica un PR.

### Operación sin navegador

Desde la coordinadora, con el servidor en 8775 y la corrida pausada, este ejemplo retoma exclusivamente el checkpoint vigente.

```sh
.venv/bin/python - <<'PY'
import httpx
with httpx.Client(base_url="http://127.0.0.1:8775/api/", trust_env=False,
                  headers={"X-Nexo": "1"}) as panel:
    state = panel.get("state").raise_for_status().json()
    cp = state.get("checkpoint")
    if not cp or not cp["resumable"]:
        raise SystemExit("No hay un checkpoint disponible para retomar.")
    resumed = panel.post("resume", json={"checkpoint_id": cp["id"]}).raise_for_status().json()
    assert resumed["run"] == state["run"]
    print("Última ronda confirmada", cp["round"], "de", cp["rounds"])
PY
```

El control local acepta JSON de hasta 8192 bytes por POST con `X-Nexo: 1`. Un 409 exige refrescar el estado. Para una predicción normal consultá `/api/classify` con `text`, `threshold` y el `task_id` esperado. Nunca supongas que la tarea seleccionada sigue siendo la tuya. Un candidato se consulta explícitamente con `candidate_run`. El ejemplo usa ese mecanismo sin sustituir la versión aprobada. La promoción explícita por `/api/promote` con `run` vuelve a verificar los hashes. Con producto instalado exige el veredicto favorable de esa misma corrida FedAvg, tarea y partición de prueba. Después de reiniciar, repetí la validación si necesitás el veredicto en memoria. El corpus v1 sin `task_id` mantiene su publicación automática local.

### Qué se confirma

- Cada lote tiene hasta 160 ejemplos. Los índices de las particiones se fijan al inicio. Las tres del ejemplo tienen 54, 53 y 53 filas. Con dos nodos se procesan en tandas de dos y una desde el mismo adaptador. Cada partición aporta una sola vez, ponderada por sus filas y sumada en orden estable. Para auditar usá `history[1:].contributions` de cada ronda, `samples` e `attempts`. La ronda 0 mide la base.
- La reserva vence por defecto a los 15 segundos. Los clientes actuales renuevan cada dos segundos. El cliente v1 puede completar el lote sin renovar. Ajustá `--lease-seconds` al tiempo de la Mac más lenta, siempre por debajo de los 60 segundos de inactividad. Cada intento tiene un máximo de 120 segundos y las renovaciones solas no prolongan una espera sin resultados más de 180 segundos. Los reintentos llevan identificadores nuevos. Una entrega tardía o duplicada recibe 409.
- La unidad durable es la ronda evaluada. Un cierre dentro de la siguiente descarta sus resultados parciales. Adam vuelve a empezar por ronda. Se guarda otra vez el estado global al confirmar la ronda repetida, sin sumar dos veces el trabajo previo. Antes de confirmar la primera ronda todavía no se puede retomar.
- Bajo `NEXO_RUNS/checkpoints/` se publican por renombrado atómico el manifiesto y el adaptador verificado. La huella cubre datos de entrenamiento, validación y prueba, modelo, tokenizer, configuración LoRA, optimizador y semillas. Se conservan versiones anteriores para recuperar una válida ante corrupción. Revisá espacio libre en corridas largas. Un cambio de tarea o de receta invalida la reanudación.
- En las tareas de producto la validación y prueba quedan en la coordinadora. Los nodos reciben ejemplos de entrenamiento en claro dentro del túnel y parámetros. Solo participen equipos autorizados. Este entrenamiento comparte ejemplos y requiere confianza en los cálculos de cada participante. Mantené privados los datos, informes, IDs, claves, pesos y logs.

## Cambiar de coordinadora

### Transferencia manual

Detené la corrida en una ronda guardada. Registrá el ID. Exportá esa versión concreta en la primera Mac. Las rutas de salida deben ser nuevas y la clave debe quedar fuera de todo repositorio.

```sh
umask 077
mkdir -p "$HOME/.nexo"
K="$HOME/.nexo/replica.key"
F="$HOME/.nexo/transferencia.nexo"
.venv/bin/python -m nexo.checkpoints keygen --key "$K"
.venv/bin/python -m nexo.checkpoints export --key "$K" --runs runs/vpn --file "$F" --id "$CHECKPOINT_ID"
```

Apagá la primera coordinadora antes de habilitar la segunda. Transferí el archivo cifrado y la clave por mecanismos privados separados autorizados. El paquete incluye estado e índices. Para una tarea importada, prepará además en destino `runs/relevo/tasks/<task_id>/` con los cuatro archivos originales y sus permisos privados. El destino necesita la misma revisión del modelo y el mismo código. Usá un almacén de destino separado, sin otro servidor activo. Definí `K` y `F` en destino y asigná a `IP_VPN` la dirección propia de la nueva coordinadora.

```sh
./nexo.sh setup
.venv/bin/python -m nexo.checkpoints import --key "$K" --file "$F" --runs runs/relevo
NEXO_RUNS=runs/relevo ./nexo.sh server --port 8775 --vpn-ip "$IP_VPN" --vpn-port 8766 --nodes 1
```

El archivo se autentica al importar. Al iniciar se comprueban modelo, datos y particiones. Verificá que coincidan el ID y la ronda esperados. Reautorizá el destino en la VPN antes de conectar clientes, rotá las credenciales y elegí **Resume**. Las invitaciones limitadas a una máquina pueden no cubrir la nueva IP. En el relevo manual el cierre de la coordinadora anterior es responsabilidad del operador.

### Réplica cifrada y elección automática

El registro necesita un volumen autorizado con bloqueo `flock` coherente entre los equipos, visibilidad compartida inmediata y renombrado atómico. Las carpetas sincronizadas por copia no sirven para elegir un único líder. Usá directorios privados ya montados, la misma clave de 32 bytes con permisos 0600 en cada equipo y el mismo registro desde el inicio del ensayo. Cada Mac usa su propio `NEXO_RUNS`. Las claves de acceso de los nodos se configuran por separado.

```sh
export NEXO_REGISTRY="/Volumes/Nexo/registro"
export NEXO_REPLICA_DIR="/Volumes/Nexo/replicas"
export NEXO_REPLICA_KEY="$HOME/.nexo/replica.key"
export NEXO_RUNS="runs/relevo"
# Únicamente en la Mac de reserva, antes de iniciar su servidor
# export NEXO_STANDBY=1
./nexo.sh server --port 8775 --vpn-ip "$IP_VPN" --vpn-port 8766 --nodes 1
```

La primera coordinadora mantiene la exclusión y publica la generación. Al perderla se bloquean las escrituras. Cada réplica está cifrada y autenticada con ChaCha20-Poly1305 y se verifica antes de actualizar el registro. La reserva espera, adquiere el bloqueo, incrementa la generación y recupera el último checkpoint verificado o su predecesor. La elección es automática. Cambiar la IP en los clientes y dar **Resume** son acciones explícitas. La prueba entre procesos de una Mac no certifica la semántica de bloqueo de un volumen remoto ni tolerancia a particiones de red.

### Credenciales por nodo FedAvg

```sh
export NEXO_RUNS=runs/vpn
umask 077
mkdir -p "$HOME/.nexo"
.venv/bin/python -m nexo.worker credentials issue --output "$HOME/.nexo/nodo-1.key"
# Para revocar, usá el identificador público impreso al emitirla
.venv/bin/python -m nexo.worker credentials revoke "$ID_NODO"
```

Ejecutá la última línea solo al retirar el acceso. Repetí la emisión con un archivo distinto para cada equipo. En el nodo se ingresa la clave en el campo habitual. El servidor guarda el hash y consulta la revocación en cada pedido. Con `NEXO_REQUIRE_NODE_KEYS=1` antes de arrancar, la clave compartida deja de servir para FedAvg por VPN. El modo compartido sigue disponible para la demo v1 y no distingue identidades de equipo. No pongas claves en URLs, capturas, commits o argumentos de procesos.

## Evidencia del 13 de diciembre de 2026

Base común de respaldo `fb2bd6b`. El ZIP v1 se conservó. Código de Max `ace2f1b` y de Martín `bc4c73a`, integración verificada `41d1fff`. La referencia de integración con esa guía es `8da20d8`. La ejecución completa de `NEXO_E2E=1 ./nexo.sh test -s` pasó **234 pruebas en 76,96 s**. Los datos son sintéticos. Los números describen estos ensayos y no miden el ahorro de una empresa.

| Ensayo | Entorno | Resultado observado |
|---|---|---|
| Control y retiro de un nodo, `3416818` | M5, M1 Pro y M4 por VPN, una app v1 por Mac | 8 rondas. 36/40 en validación en 25,61 s continuos y 36/40 en 33,54 s con relevo |
| Transferencia manual de ese checkpoint | Segunda carpeta y otro proceso en la M5 | Exportación cifrada de la ronda 3, importación, continuación con dos nodos lógicos, historial idéntico hasta la 3 y 36/40 al final |
| Corte abrupto y retorno 3→2→3 | Procesos consecutivos en una M5 | SIGKILL en la ronda 4, reanudación desde la 3, segundo corte en la 6 y reanudación desde la 5. 37/40 en validación. Error máximo absoluto de LoRA B frente al control de 0 |
| Elección de reserva | Dos procesos y almacenes distintos, registro POSIX en la misma M5 | SIGKILL al líder durante la 4. La generación pasó de 1 a 2. Réplica cifrada de la 3 recuperada y 8 rondas completas con 37/40 |
| Producto en una sola GPU | Tres nodos lógicos en M5 | 38/40 en prueba final con 35 respuestas locales y 5 respaldos simulados. Se activó y se revirtió la copia |
| Primer ensayo de producto, `d2dd96f` | Chrome y tres Mac por VPN | 34/40 con respaldo. 33/39 locales correctas (84,62 %). El criterio del 85 % bloqueó la activación. Se confirmó sombra y reversión |
| Producto integrado, `41d1fff` | Chrome y tres Mac por VPN | 8 rondas en 26,70 s activos. 36/40 en validación. Prueba final de 35/40 locales, p95 de 9,96 ms, 0 derivaciones. Base 15/40, proveedor simulado 36/40 |

En la prueba de retiro se deshabilitó la participación de la M1 Pro ya trabajando en la ronda 4. Se observaron 4 intentos, 3 aportes aceptados y 160 ejemplos en esa ronda. Se interrumpió la 6 y se retomó la misma corrida desde la 5. Las cantidades de equipos que aportaron por ronda fueron 3, 3, 3, 2, 2, 2, 3, 3. Ninguna ronda perdió o duplicó una partición. Fue un retiro controlado por API. Los cortes abruptos se probaron en procesos locales.

La comparación de 65.536 coeficientes B usó `atol=1e-6` y `rtol=1e-4`. La corrida en una sola GPU pasó la tolerancia. Al reasignar el trabajo entre chips distintos se midió una diferencia máxima absoluta de **0,00739834** y falló esa tolerancia pese al mismo número de aciertos finales. La integración posterior asigna por credencial, chip y proceso para reducir la dependencia del orden de llegada. Sigue sin garantizar igualdad numérica al cambiar de GPU.

En el último ensayo GitHub leyó 47 archivos de `41d1fff` y avisó que omitió uno. Detectó `gpt-4o-mini` en el ejemplo. Se usó Play, se frenó en la ronda 4 y se retomó el checkpoint 3. Las ocho rondas registraron tres procesos, tres particiones únicas y 160 filas cada una. El umbral de 0,50 se eligió con 40 casos de calibración. En los 40 casos de prueba hubo 8/10 en envíos, 10/10 en pagos, 9/10 en devoluciones y 8/10 en cuenta. Se ejecutó sombra, se activó el 100 % de la copia de ejemplo, se obtuvo `pagos` desde Nexo y se revirtió. Se verificó igualdad byte por byte con el archivo original y modo `off`. El candidato quedó separado de la inferencia aprobada. La prueba se repitió sobre el mismo corpus sintético, por lo que hace falta otro conjunto independiente para estimar generalización. El sistema no superó al proveedor simulado en el último ensayo ni se midieron tarifas de API.

En la IP VPN se verificaron 401 sin clave en `/worker/poll` y 404 para `/api/state`, `/api/resume` y `/api/product/scan` aun con clave de nodo. No se configuró un registro compartido entre Mac ni se cambió el acceso de la VPN. La validación del motor por capas y de modelos que excedan una sola Mac queda pendiente de integrar la rama de Luciano. Las pruebas con dobles cubren el contrato, el montaje de rutas y el bloqueo de entrenamiento.

### Tablero y selección automática

El código de integración `f645a8d` incluye el tablero y el planificador de Martín hasta `383f82f`. Pasaron las **245 pruebas** con MLX activado en 82,73 segundos. En la integración intermedia `824263e`, el ejercicio de Play automático con tres nodos lógicos retiró un nodo en la ronda 4. El registro mostró 4 intentos y 3 particiones confirmadas. Se recuperaron tres aportantes en la ronda 6 y el ensayo terminó en 16,39 s. Para repetirlo, con un servidor local de ensayo en 8875 en reposo y tres nodos, ejecutá en otra terminal lo siguiente.

```sh
.venv/bin/python tests/product/relay.py --port 8875
```

En la instancia física, tras reiniciar con `f645a8d`, el planificador eligió FedAvg para los tres equipos. Calculó una tanda con tres Mac y dos tandas si sale una. En Chrome se volvió a analizar el commit `41d1fff` y se recuperó el mismo candidato de ocho rondas. Se repitió la evaluación sin volver a entrenar y se obtuvieron 35/40, con 100 % de cobertura y p95 de 28,45 ms mientras también se ejecutaban las pruebas en esta Mac. Se probó sombra y se revirtió. El archivo de la copia coincidía con el original. Estas latencias son mediciones locales puntuales y no constituyen una comparación de rendimiento con un proveedor externo.
