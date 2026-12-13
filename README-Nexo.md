# Nexo

**Entrenamiento distribuido para clasificar consultas de soporte en español.** Un coordinador reparte ejemplos entre MacBooks, combina los ajustes y sirve el clasificador en local. La demo usa 200 mensajes sintéticos de comercio electrónico. No requiere claves de proveedores de IA.

[Panel local](http://127.0.0.1:8765) · [Roadmap de las tres Mac](ROADMAP.md) · [Análisis y resultados](docs/analisis.md) · [Corpus](data/README.md) · [Guion de 90 segundos](#guion-de-90-segundos)

![Panel real después de ocho rondas](docs/panel.png)

**Experimento opcional** · [Dividir Qwen en dos etapas, recuperar una ronda y medir el resultado](docs/laboratorio.md). Se ejecuta desde la terminal, por separado de la app.

## Conexión rápida de tres MacBooks

**Quien coordina** abre `Nexo Coordinador.command` en la raíz de este proyecto. Confirmá la IPv4 de tu Mac en la VPN. El panel de la prueba física se abre en [127.0.0.1:8775](http://127.0.0.1:8775). El proceso crea un nodo local y escucha a los otros dos en la IP indicada por el puerto 8766. El comando `Nexo.command` sirve para la demo de una sola Mac en el puerto 8765.

**Cada participante** recibe el mismo archivo `Nexo-Nodo.zip` y debe estar en la misma VPN privada, en una Mac con Apple Silicon y macOS 14 o posterior.

1. Descomprimí el ZIP y abrí **Nexo Nodo.app**. El paquete ya incluye Python, MLX y los pesos de Qwen.
2. Escribí la IPv4 privada de la coordinadora, por ejemplo `100.90.0.1`, y la clave de sesión que aparece en su terminal. Si el puerto es distinto de 8766, usá `IP:puerto`.
3. Elegí **Conectar nodo** y esperá **Listo para entrenar**. La app asigna un identificador aleatorio como `Mac-24C701`. Dejala abierta hasta completar la última ronda. **Desconectar** o cerrar la ventana detiene el proceso.

Cuando aparezcan tres nodos en el panel del puerto 8775, iniciá una corrida. Los resultados de este modo se guardan en `runs/vpn/`. Si reiniciás el coordinador, se genera otra clave. Cada participante necesita la nueva clave.

La aplicación no configura una VPN ni verifica que el túnel esté activo. Usala solo con la dirección de un coordinador de confianza dentro de una VPN cifrada. En macOS, la configuración inicial de la [VPN de Tailscale](https://tailscale.com/docs/install/mac) y el consentimiento para usar la red pueden requerir intervención del usuario.

El ejecutable de la hackathon tiene firma local ad hoc. Carece de Developer ID y de notarización de Apple. macOS puede bloquear su apertura. Verificá el origen y el SHA-256 con quien coordinó la entrega y seguí las [indicaciones de Apple](https://support.apple.com/es-es/guide/mac-help/-mh40616/mac) y las políticas de tu organización. La firma local no acredita la identidad del autor.

## Generar el archivo para los nodos

Solo quien construye el ZIP necesita este paso. Usá una Mac con Apple Silicon y las herramientas de desarrollo de Xcode. Desde la raíz del repo ejecutá

```sh
./scripts/build_app.sh
.build/runtime/bin/python3.12 -B scripts/test_bundle.py
```

La primera compilación prepara el [intérprete portátil](docs/runtime.md), descarga los pesos fijados en `nexo/weights.py` y revisa su hash. El paquete resultante está en `dist/Nexo-Nodo.zip`. El archivo `dist/Nexo-Nodo.zip.sha256` permite comprobarlo. El ZIP incluye únicamente el cliente, sus dependencias, pesos y licencias. Los archivos grandes están excluidos de Git. La prueba descomprime el ZIP en otra carpeta, valida la firma y arranca dos clientes Swift contra un coordinador local con un tercer nodo. Comprueba el rechazo de una clave incorrecta, entrena dos rondas con MLX y espera la desconexión.

Si ya compilaste la app en esta Mac, `Nexo Coordinador.command` aprovecha ese entorno. En un clon nuevo sin compilar, la coordinadora necesita la instalación de Python que se describe a continuación. Los participantes solo necesitan el ZIP.

## Arranque en una Mac

Usá una Mac con Apple Silicon, macOS compatible con las versiones fijadas de MLX y Python 3.12 nativo. Probado en una M5 con 16 GB y Python 3.12.10. La primera preparación descarga dependencias y unos 290 MB de archivos del modelo. Dejá al menos 2 GB libres para la instalación y las cachés.

Abrí **Nexo.command** con doble clic o ejecutá desde esta carpeta

```sh
./nexo.sh setup
./nexo.sh demo
```

Si falta Python 3.12, podés instalarlo con `brew install python@3.12`. Si el ZIP perdió los permisos de ejecución, usá `chmod +x nexo.sh Nexo.command`. Una vez preparado, el entrenamiento y la inferencia funcionan sin Internet. Para cerrar el servidor iniciado en la terminal, usá Ctrl+C.

La demo levanta tres nodos lógicos en una Mac. Usan HTTP local, entrenan de verdad y se turnan para usar una sola GPU. La opción `./nexo.sh server --nodes 3 --isolated` crea procesos separados con una copia del modelo por nodo y consume más memoria. Con `./nexo.sh server --nodes 1` podés medir el caso de referencia. El subcomando `server` deja el panel en [127.0.0.1:8765](http://127.0.0.1:8765) sin abrir una ventana.

## Alternativa por Terminal para dos o más Mac por VPN

1. Prepará cada Mac con la misma versión del proyecto y `./nexo.sh setup`. Usá equipos autorizados y una VPN privada **ya conectada**. Si están armando una red para el equipo, la [guía de Tailscale](https://tailscale.com/docs/how-to/quickstart) explica cómo incorporar los dispositivos. Nexo no instala ni configura la VPN.
2. Copiá la IPv4 que la VPN asignó a la Mac coordinadora. Reemplazá `100.90.0.1` en ambos comandos. Cerrá cualquier demo anterior en ese puerto.
3. En la coordinadora, iniciá un nodo local y el puerto de nodos remotos.

```sh
./nexo.sh server --nodes 1 --vpn-ip 100.90.0.1
```

4. En la otra Mac, ejecutá el siguiente comando e ingresá la clave efímera que aparece en la terminal de la coordinadora. Mantenela fuera del historial, las capturas y la pantalla del jurado. Usá un nombre distinto para cada nodo.

```sh
./nexo.sh worker --url http://100.90.0.1:8766 --name Mac-02
```

5. Verificá en el panel **de la coordinadora** que aparezcan los nombres y chips correctos. Iniciá el entrenamiento cuando todos estén disponibles. Para que la coordinadora solo agregue, evalúe y sirva, elegí `--nodes 0` con `--vpn-ip`. El máximo total es de ocho nodos por corrida.

El panel queda limitado al equipo local. Solo el puerto 8766 en la dirección indicada admite los pedidos autenticados de los nodos. El transporte es HTTP dentro del túnel. Limitá el ingreso por las reglas de la VPN a los equipos de la demo. Nexo comprueba el rango privado de la IP, pero no puede verificar que el túnel esté activo. La opción `--vpn-port` cambia el puerto de los nodos y `--port` cambia el del panel. También se admite un secreto aleatorio `NEXO_TOKEN` inyectado en el entorno de ambos procesos.

Cada nueva corrida parte del modelo base. Los nodos tardíos esperan a la siguiente. Si falta un aporte durante 60 segundos, la corrida falla y conserva el último ajuste completo. Un nodo ocupado puede terminar su lote al detener la corrida. El coordinador descarta los resultados vencidos. Si una Mac se desconecta, esperá que figure sin conexión y volvé a iniciar el entrenamiento con las restantes.

## Guion de 90 segundos

| Tiempo | Qué mostrar | Qué decir |
|---|---|---|
| 0–15 s | Red de cómputo | “Una tienda clasifica mensajes de soporte antes de asignarlos a un equipo. ¿Cuántas de esas decisiones podemos tomar dentro de la empresa?” |
| 15–35 s | Iniciar 8 rondas | “Repartimos 160 mensajes. Cada nodo devuelve 256 KiB de parámetros por ronda. La coordinadora pondera cada aporte por la cantidad de ejemplos”. |
| 35–50 s | Curva y tabla de nodos | “Comparamos contra el mismo Qwen sin ajustar usando 40 consultas distintas”. Mostrá los aciertos que indique la pantalla. |
| 50–70 s | Probar modelo → Pagos | “Me cobraron el pedido por duplicado, ¿pueden revisar el débito?” En la corrida documentada, la predicción pasó de Envíos a Pagos. |
| 70–90 s | Costos | Mové el umbral de 90% a 99%. Mostrá cuántos pedidos quedan en local, los errores y el costo mensual bajo los supuestos elegidos. |

Si hay una sola Mac, decí que se están ejecutando tres nodos lógicos en un equipo. Para una demo sin red, prepará el modelo y ejecutá una corrida completa antes de salir. También quedan capturas del [panel](docs/panel.png), la [comparación](docs/comparacion.png) y los [costos](docs/costos.png).

## Integración

La API local acepta consultas de hasta 300 caracteres. El consumidor decide qué hacer con `fallback`. Nexo nunca reenvía el mensaje.

```sh
curl --noproxy '*' -sS http://127.0.0.1:8765/api/classify \
  -H 'X-Nexo: 1' -H 'Content-Type: application/json' \
  -d '{"text":"Me cobraron el pedido por duplicado, ¿pueden revisar el débito?","threshold":0.9}'
```

| Ruta | Función |
|---|---|
| `POST /api/classify` | Ejecuta solo el modelo ajustado. Devuelve `route=local` y la etiqueta cuando supera o iguala el umbral. Si falta un ajuste o el puntaje es bajo, devuelve `route=fallback` y `label=null`. |
| `POST /api/predict` | Recibe `{"text":"…"}` y compara las cuatro categorías en el modelo base y el último ajuste. |
| `GET /api/state` | Muestra nodos, rondas, tiempos, métricas y disponibilidad del adaptador. |
| `POST /api/start` y `POST /api/stop` | Aceptan `{"rounds":8}` y `{}` respectivamente. Usá las mismas cabeceras del ejemplo. |
| `GET /api/adapter` | Descarga el último adaptador completo con ambas matrices LoRA y metadatos. |

Los archivos quedan en `runs/<id>/adapter.safetensors` y `runs/<id>/report.json`. Nexo restaura el último resultado compatible al arrancar. Para probar otro conjunto de datos, usá una carpeta de resultados nueva, por ejemplo `NEXO_RUNS=runs/piloto ./nexo.sh demo`. Mantené las cuatro etiquetas del [corpus](data/README.md), con 1 a 160 ejemplos de entrenamiento y otro conjunto para evaluar.

## Verificación

```sh
./nexo.sh test
NEXO_E2E=1 ./nexo.sh test
```

El segundo comando incluye la prueba con GPU que abre dos puertos de loopback, usa un nodo local y un proceso externo, completa dos rondas y comprueba la inferencia y el archivo descargado. Ejecutalo después de `./nexo.sh setup`. Las pruebas no necesitan contactar otros equipos.

La interfaz incluye las licencias de [DM Sans](web/DM-Sans-LICENSE.txt) y [Lucide](web/Lucide-LICENSE.txt). Los pesos base de [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) tienen licencia Apache 2.0. El lanzador descarga la [conversión para MLX](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) por separado.
