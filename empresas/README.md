# Nexo Empresas

Una tienda ya clasifica consultas con una llamada a IA. Este piloto toma el ejemplo de [Tienda Sur](tienda/support.py), entrena un clasificador en tres nodos y entrega un ajuste LoRA, un informe por ronda y un parche reversible para la llamada original.

**El primer cliente es el repositorio de ejemplo.** El código se analiza en la Mac de quien coordina. Ningún nodo recibe el repositorio ni credenciales del proveedor. Las 200 consultas incluidas son ficticias. El piloto no hace llamadas al proveedor ni procesa dinero.

## Abrir el panel

Desde el panel principal de Nexo, seguí **Business pilot** al pie de la página. También podés abrir [la vista integrada](http://127.0.0.1:8765/empresas/) si usás el puerto predeterminado. Lee la función de `examples/product/sample/support.py`, usa la cola de MLX ya activa y guarda los resultados en `runs/empresas/`. Los entrenamientos del panel principal y del piloto se turnan. El piloto integrado usa nodos locales.

### Piloto independiente

En una Mac con Apple Silicon y Python 3.12, abrí **Nexo Empresas.command**. Desde la raíz del repositorio también podés ejecutar lo siguiente.

```sh
./nexo.sh empresas
```

La primera preparación desde Git necesita Internet y espacio para el entorno y los pesos de Qwen. Si recibiste la carpeta del piloto junto a **Nexo Nodo.app**, dejalas juntas y abrí el mismo lanzador dentro de la carpeta del piloto. Usa el motor instalado en la app.

El [panel local](http://127.0.0.1:8790) se cierra con Ctrl+C en la terminal. Una sola Mac alcanza para probar las tres modalidades. Por defecto simula tres participantes con un modelo compartido y tres cachés distintas. Cada lote se entrena de verdad, por turno, mediante MLX. Con `--isolated` se ejecutan tres procesos de entrenamiento y un coordinador en la misma Mac, con mayor uso de memoria.

## Recorrido de la demo

1. Abrí **Llamada detectada**. Revisá la ubicación en `support.py`, el modelo y la revisión. El analizador es estático y acepta el contrato específico de [este ejemplo](tienda/README.md). Para elegir otra copia compatible usá `--repo /ruta/a/la/tienda`.
2. Elegí una modalidad, dejá ocho rondas y pulsá **Iniciar entrenamiento**. Cada trabajo empieza en Qwen2.5 0.5B de 4 bits. Los 160 ejemplos se reparten en tres lotes de 54, 53 y 53. El coordinador promedia los ajustes de la matriz B de LoRA por cantidad de ejemplos. La matriz A es fija.
3. Mirá los aciertos sobre las mismas 40 consultas reservadas. Es una comparación con Qwen sin ajustar. Para comparar contra el servicio que usa la empresa hay que medirlo aparte.
4. Probá «Me cobraron dos veces el mismo pedido». Compará las dos etiquetas y los puntajes. Bajá el informe, el adaptador y el parche. Los resultados también quedan en `runs/`, separados por proyecto y revisión. El historial permite volver a una versión anterior.
5. Probá el parche en una copia con un cliente de prueba. El cambio se activa con `NEXO_LOCAL=1` y el panel en ejecución. Si el puntaje es inferior a 0,90 o el servicio falla, el código conserva la llamada original. **Esa ruta puede enviar el texto al proveedor de la empresa.** [Aplicación, prueba y reversión](tienda/README.md).

## Quién aporta y qué recibe

| Modalidad | Qué reciben los tres nodos | Resultado |
| --- | --- | --- |
| Red privada | Los equipos de la empresa reciben los ejemplos ficticios que reparte el coordinador y el ajuste de partida. | La empresa conserva el modelo en su coordinador. |
| Entre empresas | Cada participante lee su lote local. Recibe el ajuste vigente y devuelve sus parámetros actualizados y la cantidad de ejemplos. | El coordinador obtiene el ajuste común para entregarlo a los participantes según su acuerdo. |
| Comunidad | Cada participante usa una partición ficticia incluida y verificada por SHA-256. El protocolo rechaza lotes arbitrarios en esta modalidad. | La empresa descarga el ajuste. Al completarse el trabajo se asigna un crédito de prueba por nodo y ronda. |

El saldo inicial de prueba es 120 por proyecto y revisión. Ocho rondas en Comunidad cuestan 24 créditos y asignan ocho a cada puesto. La cotización se valida antes de empezar. Un trabajo interrumpido no descuenta créditos. El informe final registra el reparto. El saldo es local y sirve para ensayar el mecanismo de pago. No representa dinero, una cuenta transferible ni una garantía de cómputo.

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
