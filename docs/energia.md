# Energía del nodo en macOS

En **Nexo.app** o **Nexo Nodo.app**, activá **Mantener despierta solo con corriente** antes de aportar. La opción arranca desactivada y vale para esa sesión. La pantalla puede apagarse. Conservá la tapa abierta y la app en ejecución. No hace falta instalar Amphetamine.

## Qué hace cada Mac

- Consulta la fuente de alimentación local mediante IOKit y la presión térmica que informa macOS al iniciar y cada cinco segundos mientras está despierta.
- Con corriente y estado térmico nominal o moderado, evita el reposo automático del sistema durante la sesión, incluida la espera de trabajo. No cambia ajustes globales ni mantiene la pantalla encendida.
- Al pasar a batería, perder la lectura de alimentación o detectar presión térmica seria o crítica, libera la actividad y detiene el proceso de aporte. Si la sesión empieza en esas condiciones, espera antes de lanzar el primer proceso.
- Tras un minuto de lecturas favorables vuelve a intentar la conexión con la misma invitación. Una nueva alerta reinicia la espera. Si macOS está dormido, el sondeo se retoma al despertar. El nodo no enciende la computadora, no fuerza el funcionamiento con la tapa cerrada ni modifica ventiladores o frecuencias.
- **Desconectar** cancela el reintento, incluso durante la pausa. Cerrar la app o terminar la sesión también libera la actividad. El cliente conserva el código para reconectar solo en memoria durante la sesión. El control no transmite la fuente de energía ni el estado térmico.

## Mac coordinadora

En la carpeta del ZIP nuevo, usá `./Coordinar.command --keep-awake` en Terminal. Pasá la opción en primer lugar. macOS mantiene la coordinadora despierta por inactividad hasta que sale ese proceso. La pantalla puede apagarse. Usá corriente externa durante toda la sesión. A diferencia de los participantes, este modo sigue activo en batería y no interrumpe al coordinador por temperatura. macOS conserva sus protecciones de hardware.

El doble clic habitual en `Coordinar.command` mantiene el comportamiento anterior. El control de pausa y reconexión requiere la app nativa actualizada. No se aplica al participante de Terminal ni a ZIP anteriores.

## Contrato con el coordinador

La pausa cierra el proceso local. En la app de aportes se solicita primero la interrupción con SIGINT. Si el proceso sigue en ejecución tres segundos después, se solicita su terminación con SIGTERM. El coordinador observa una desconexión o el vencimiento de la reserva de trabajo. No hay un mensaje nuevo ni una garantía de entrega del lote en curso. El nodo vuelve a registrarse y puede tener una identidad nueva. La invitación y la sesión deben seguir vigentes. Ante un rechazo, el usuario tiene que volver a conectarse.

La recuperación del entrenamiento depende del motor. Para comprobarla en reparto por capas, anotá el último paso confirmado, desenchufá un participante con esta opción habilitada y verificá que el coordinador pueda continuar desde el último estado válido con los recursos que queden. Volvé a enchufarlo y comprobá que su regreso no duplique un resultado. Si no hay memoria suficiente para reubicar las capas, la sesión puede quedar esperando o vencer.

## Verificación local

Ejecutá `python3 -B tests/test_mac_power.py` en macOS con Swift 6. La prueba usa señales de energía simuladas y un proceso local sin conexión. Comprueba el arranque con batería, una interrupción térmica, la espera, el reingreso y la cancelación. Para verificar la actividad real durante una sesión con corriente, ejecutá `pmset -g assertions | grep Nexo`. Buscá `PreventUserIdleSystemSleep` y comprobá que desaparezca al desconectar.

## Cómo serviría para destilación continua

Un primer caso es clasificar consultas de soporte. Un modelo maestro autorizado asignaría etiquetas a consultas nuevas. Los nodos podrían generar o verificar etiquetas en lotes independientes. El coordinador descartaría duplicados, enviaría casos dudosos a revisión y entrenaría el modelo chico con ejemplos aceptados. Un conjunto de prueba separado, etiquetado por personas, permitiría comparar la nueva versión contra la vigente y rechazar regresiones por categoría.

El control energético habilita sesiones largas en las apps. La generación recurrente de etiquetas, la cola de destilación y la comparación automática contra la versión vigente quedan pendientes. El ajuste supervisado actual por sí solo no prueba destilación.
