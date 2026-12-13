# Nexo · Entrenar y aportar cómputo

En **Nexo**, quien tiene una tarea aporta el problema y quien tiene una Mac disponible puede aportar cómputo. La tienda de este ejemplo es la primera usuaria del sistema. El mismo panel sirve para proyectos individuales y equipos.

## De un repositorio a un modelo

En una Mac con Apple Silicon y Python 3.12, abrí **Nexo.command** en la raíz del repo o ejecutá `./nexo.sh demo`. La primera preparación necesita Internet. Cuando termine, abrí el [panel local](http://127.0.0.1:8765/).

1. Seleccioná **Train a model → Repository** y pulsá **Scan code** con *Customer support example*. Nexo analiza la llamada en `examples/product/sample/support.py` sin ejecutarla. También admite GitHub y repositorios locales para el análisis.
2. **Train with the community** lleva al [entrenamiento compartido](http://127.0.0.1:8765/#comunidad). El ejemplo usa tres nodos lógicos de una Mac. Las tres modalidades ejecutan MLX de verdad. Elegí **Use my cluster** para trabajar con archivos aprobados y los equipos conectados al coordinador de Nexo.
3. Entrená con los 160 mensajes ficticios y compará los aciertos sobre 40 consultas aparte. Los nodos reciben lotes de 54, 53 y 53. El coordinador combina los ajustes de LoRA según la cantidad de ejemplos. La matriz A es fija. La evaluación compara contra el modelo base de Qwen, no mide ahorro frente a un proveedor.
4. En **Run history** podés probar un mensaje en español y descargar el informe, el adaptador y un parche reversible. El cambio apunta al contrato de [support.py](tienda/support.py). La ruta local requiere `NEXO_LOCAL=1` y el panel en ejecución. Si falla o el puntaje baja de 0,90, el proveedor original puede recibir el mensaje. [Prueba y reversión](tienda/README.md).

El ejemplo de la comunidad funciona con datos ficticios y sin claves de un proveedor. Un repositorio externo compatible permite probar la tarea sobre el ejemplo. Para adoptar el cambio en otro código, revisá su contrato y hacé una evaluación independiente. La interfaz se monta dentro de Nexo, comparte su cola de MLX, impide entrenamientos simultáneos y guarda los resultados locales en `runs/empresas/`. Los enlaces anteriores redirigen a **Community** y los parches ya descargados conservan su API.

## Cómo aportar tu Mac

Abrí **Contribute compute** para ver los saldos locales, los trabajos terminados y cómo entrar con un equipo real. Para experimentar, primero hacé una corrida de tres rondas en **Community**. El proyecto gasta nueve créditos de prueba. Cada nodo gana tres y puede usarlos en **Use credits** para financiar una ronda con las otras tres cuentas. El historial permite comprobar el reparto.

Para aportar a un trabajo por invitación, ambos equipos necesitan una VPN cifrada y la misma versión. Pedile al coordinador la dirección privada, el puerto y el puesto asignado. Recibí la clave por un canal privado. Abrí **Aportar a Nexo.command** en esta carpeta. Confirmá los datos de la tarea antes de ingresar la clave oculta. El asistente procesa un trabajo en modo comunidad, anuncia cada aporte recibido y termina. Ctrl+C desconecta el nodo. Esta invitación sirve para el modo `community` de abajo y usa un protocolo distinto al de **Layer split**.

## Arranque independiente

Para ensayar por VPN o iniciar solo la red, ejecutá `./nexo.sh comunidad` en la raíz. Se conserva el alias `./nexo.sh empresas`. El panel en español usa [el puerto 8790](http://127.0.0.1:8790/). Para procesar una copia local compatible, pasá `--repo /ruta/a/la/tienda`. Con `--isolated` corre un proceso de entrenamiento por nodo en la misma Mac, con mayor uso de memoria. Para el paquete portátil conservá la carpeta con los lanzadores al lado de **Nexo Nodo.app**.

## Quién aporta y qué recibe

| Modalidad | Qué reciben los tres nodos | Resultado |
| --- | --- | --- |
| Red privada | Los equipos de la empresa reciben los ejemplos ficticios que reparte el coordinador y el ajuste de partida. | La empresa conserva el modelo en su coordinador. |
| Entre empresas | Cada participante lee su lote local. Recibe el ajuste vigente y devuelve sus parámetros actualizados y la cantidad de ejemplos. | El coordinador obtiene el ajuste común para entregarlo a los participantes según su acuerdo. |
| Comunidad | Cada participante usa una partición ficticia incluida y verificada por SHA-256. El protocolo rechaza lotes arbitrarios en esta modalidad. | La empresa descarga el ajuste. Al completarse el trabajo se asigna un crédito de prueba por nodo y ronda. |

El saldo inicial de prueba es 120 por proyecto y revisión. Ocho rondas en Comunidad cuestan 24 créditos y asignan ocho a cada puesto. La cotización se valida antes de empezar. Un trabajo interrumpido no descuenta créditos. El informe final registra el reparto. Los cuatro perfiles de la demo comparten un saldo total fijo de 120. Solo el panel local permite cambiar quién paga. Por VPN los perfiles representan puestos dentro de una sesión de confianza. Los créditos carecen de valor monetario y no se transfieren entre instalaciones.

## Tres equipos de confianza

La modalidad por VPN es opcional. El coordinador conserva el panel en loopback y abre solo el canal de nodos en la IPv4 indicada. Usá una VPN cifrada, limitá el puerto 8791 a los participantes y verificá el túnel antes de empezar. El protocolo interno usa HTTP. La aplicación comprueba que la IP sea privada, pero desconoce si el túnel está activo.

Con el mismo checkout preparado en todas las Mac, elegí `private`, `federated` o `community`. Sustituí la dirección del ejemplo por la de la Mac que coordina.

```sh
.venv/bin/python -B empresas/iniciar.py --vpn-ip 100.90.0.1 --vpn-mode federated --open
```

La terminal muestra una clave efímera por puesto. Entregá cada clave únicamente a su participante por un canal privado. En cada equipo, usá su propio número de puesto, del 1 al 3, y la misma modalidad. Se puede ejecutar un puesto en la Mac que coordina. Este protocolo usa `nodo.py`, separado del cliente gráfico v1.

```sh
.venv/bin/python -B empresas/nodo.py --url http://100.90.0.1:8791 --slot 1 --mode federated
```

Ingresá la clave cuando la pida. El panel muestra los puestos conectados. Cada ronda espera hasta 120 segundos por los tres aportes. Si falta uno, se rechaza la ronda. Reiniciar el coordinador cambia las claves. En modo federado podés ensayar con archivos propios ficticios. Agregá `--require-local-data` al comando del coordinador y `--local-data /ruta/lote-ficticio.jsonl` al de cada nodo. El coordinador comprueba la modalidad y el tipo de lote al conectar. Rechaza la mezcla de ejemplos de la demo con archivos propios. Cada nodo declara el origen de los datos, sin enviar su ruta o el contenido del archivo. Admite entre 1 y 160 líneas con `text` de hasta 300 caracteres y una de las [cuatro etiquetas](datos/README.md) en `label`.

**Límite de confianza.** Esta versión usa un coordinador y tres participantes conocidos. Cada uno ve el ajuste que recibe. El coordinador ve los aportes individuales y estos podrían revelar información. Faltan agregación segura, defensas frente a aportes maliciosos y validación con empresas independientes. Mantené los datos de clientes fuera de las pruebas. Las credenciales de nodo no dan acceso al panel, a los informes ni a los parches.

## Pruebas

Desde la raíz, corré `./nexo.sh test empresas/tests`. Para probar MLX en los tres modos, abrí un panel local libre y ejecutá en otra terminal lo siguiente. La prueba crea tres trabajos, verifica las descargas, hace inferencia y descuenta los créditos de demostración de la corrida comunitaria. Podés usar `--output` al iniciar el panel para aislar esos resultados.

```sh
.venv/bin/python -B empresas/comprobar.py --rounds 8
```

Para una primera prueba comercial, usá el [guion del piloto](PILOTO.md).

## Medición local del 13 de diciembre de 2026

En una Mac con Apple Silicon se completaron ocho rondas por modalidad con los mismos 160 ejemplos ficticios y la misma evaluación. En las tres corridas el modelo pasó de 13 a 37 aciertos sobre 40. Al exigir un puntaje de 0,90 para decidir localmente, 33 consultas superaron el umbral y dos de esas 33 quedaron mal clasificadas. Las otras siete irían al respaldo si se activa el parche.

Los tres modos compartieron el mismo material a propósito para comprobar el protocolo. El resultado también se reprodujo con tres procesos privados separados y desde el panel integrado en Comunidad. Estas mediciones no demuestran aceleración frente a una sola máquina, ahorro frente al proveedor ni rendimiento en una empresa real.

La prueba adicional `NEXO_E2E=1 ./nexo.sh test empresas/tests` levanta el coordinador y tres procesos de nodo en una Mac. Usa dos puertos de loopback, rechaza tres intentos con datos de origen incorrecto, combina lotes ficticios de 2, 3 y 4 ejemplos durante dos rondas y comprueba que el informe y el estado no incluyan el texto de los ejemplos. Los procesos de prueba terminan al cerrar la corrida. Esta comprobación no usa una VPN externa.

Para comprobar el recorrido del navegador, ejecutá `.venv/bin/python tests/product/community.py` con Playwright y Chromium disponibles. La prueba intercepta las solicitudes en memoria. Verifica el análisis del ejemplo, el cambio de pantalla sin abrir pestañas y el uso de los créditos de un nodo para pagar una nueva corrida.
