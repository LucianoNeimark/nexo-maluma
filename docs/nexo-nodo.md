# Ver la red en Nexo Nodo 1.2

Abrí **Nexo Nodo.app** en una Mac con Apple Silicon y macOS 14 o posterior. Podés explorar el ensayo, el simulador y el laboratorio sin clave, internet ni GPU de entrenamiento. Solo **Conectar Mac** inicia una sesión de trabajo con un coordinador privado.

## Demo en un minuto

1. En **Ensayo 14B**, elegí la Mac A, B o C en el gráfico. La tabla resalta su tramo de Qwen2.5 14B en la prueba física anterior. Las tres procesaron 10 entradas ficticias cada una. Los 24 pasos del ajuste duraron 7 min 32 s. El adaptador LoRA se ajustó en C, en las capas 44 a 47.
2. En **Simular red**, elegí 3, 8, 12, 24, 48 o 64 nodos. Mirá cómo se suman y cómo cambia tu porcentaje. Seleccioná un nodo y pulsá **Simular salida**. Conserva los ejemplos que ya aportó. **Simular regreso** vuelve a sumarlo. Podés pausar y reiniciar.
3. En **Laboratorio**, pulsá **Iniciar simulación**. El mapa permite comparar regiones ficticias, consultar el reparto por memoria y potencia, y simular una interrupción. Se conserva el último grupo de casos confirmado. El consumo se calcula en función de vatios y segundos supuestos.

En el ensayo, los porcentajes indican cantidad de capas sobre 48. El tamaño de los pesos y el pico de memoria de MLX por proceso son medidas distintas. Se leyeron capas por bloques. El ensayo demuestra que se repartió el trabajo en tres equipos. No permite concluir que otra configuración requiera tres equipos o que sea más rápida. Ver [metodología de 14B](evaluacion-14b.md).

El laboratorio ajusta un clasificador local para imitar preferencias entre dos palabras, con las probabilidades registradas en 16 casos de Qwen 14B. La coincidencia se calcula sobre esos mismos casos. La red y la latencia son simuladas. La prueba no evalúa generación libre ni reemplazo de un proveedor de IA.

## Ver aportes reales

Usá el coordinador de clasificación de esta revisión y una sesión de **Nexo Nodo** por equipo en la VPN de confianza. Ingresá la IPv4 privada del coordinador y la clave vigente. El puerto predeterminado es 8766. También se acepta una IPv4 seguida de puerto. El coordinador puede ser distinto de la Mac que muestra la demo. Esta app usa el protocolo de clasificación de Qwen2.5 0,5B. Los clientes del ensayo 14B y las invitaciones de Swarm usan otros protocolos.

**Mi red** muestra hasta ocho procesos registrados, contando los locales. Dos procesos en una misma Mac cuentan como dos nodos. La tabla se actualiza al consultar trabajo. Durante un cálculo largo, la app indica si hace más de seis segundos que espera una lectura nueva. Con un coordinador anterior, la conexión puede funcionar sin mostrar la tabla.

- **Ejemplos** cuenta únicamente el trabajo que el coordinador aceptó en la ronda mostrada. La barra indica su porcentaje sobre el total visible.
- **Cómputo** suma los segundos informados por ese nodo. **Ejemplos/s** divide el trabajo aceptado por ese tiempo. Un guion indica que todavía no se puede calcular.
- **Tiempo sumado** puede superar el tiempo de reloj porque los equipos trabajan en paralelo. La app no mide FLOPS ni porcentaje de GPU.
- **Esta Mac** identifica la sesión actual. Las demás se identifican con números que pueden reutilizarse después de retirar un registro. La vista compartida omite nombres, IP, ubicación y ejemplos.

La ubicación y la opción de mantenerse despierta con corriente están desactivadas al abrir el formulario. **Desconectar** o cerrar la ventana detiene el proceso de esta Mac. Cambiar de pestaña deja la sesión activa.

## Compilación y verificación

Con el entorno de desarrollo de Nexo preparado en macOS, ejecutá desde la raíz del repositorio lo siguiente.

```sh
./scripts/build_app.sh
.venv/bin/python scripts/test_bundle.py
node --test tests/distil-*.cjs
python3 scripts/build_distil_page.py "dist/Laboratorio Nexo.html"
```

La compilación genera la app, el ZIP y su SHA-256 en `dist/`. La firma es local. El ZIP carece de notarización de Apple. La prueba abre un coordinador temporal de loopback y verifica ambas sesiones de escritorio y un nodo local durante dos rondas con datos ficticios. Esa prueba usa una sola Mac. El HTML se puede abrir sin conexión.
