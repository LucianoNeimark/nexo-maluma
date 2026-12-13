# Primera prueba con una empresa de comercio electrónico

**Pregunta para la persona que dirige soporte.** ¿Cuántas consultas podríamos derivar al equipo correcto en nuestras máquinas sin aumentar los errores de asignación?

## Qué ofrecer

Un piloto acotado de clasificación de soporte. La empresa recibe la integración revisable, el adaptador y un informe con las consultas que se podrían clasificar localmente, las que seguirían con el proveedor y los errores.

Empezá con una tienda que ya derive pedidos a envíos, pagos, devoluciones y cuenta. En la primera reunión, mostrá el repositorio de Tienda Sur y pedí que alguien de operaciones proponga tres casos ficticios difíciles. Invitá también a quien mantiene el código.

## Guion de dos minutos

1. «Esta función manda cada consulta al proveedor. Podemos probar si una parte se resuelve acá». Abrí la llamada detectada.
2. «Podés entrenar con tus equipos, colaborar con otra empresa o pedirle ayuda a la comunidad». Mostrá cómo elegir la modalidad antes de pulsar **Entrenar**. Abrí **Aportar** para explicar cómo sumarse por invitación.
3. Abrí una corrida completa. Compará los aciertos con el modelo inicial y fijate cuántos errores sobreviven al umbral. Probá un mensaje que te dicten.
4. «Te llevás el ajuste y el cambio de código. Si el modelo duda, sigue el circuito actual». Mostrá el parche y su opción de desactivación. No actives tráfico real en la reunión.

## Cómo decidir si conviene seguir

- **Día 1.** Acordar categorías, errores críticos, tiempo de respuesta aceptable y calidad actual de las derivaciones. Dejar asentado quién controla el modelo y qué pueden usar los nodos.
- **Días 2 y 3.** Probar con ejemplos ficticios revisados por soporte. Separar entrenamiento, calibración y una prueba final nueva. Incluir mensajes ambiguos y fuera de tema. Nunca elegir el umbral con el lote final.
- **Días 4 y 5.** Comparar sin intervenir en el flujo real. Medir aciertos por categoría, porcentaje resuelto localmente, errores de las decisiones locales, latencia p95 y cantidad de consultas que siguen con el proveedor.
- **Cierre.** Avanzar solo si se cumplen los límites acordados y se mantiene la calidad del proceso actual. Si empeora una categoría crítica, conservar el flujo existente. La prueba de 40 casos del panel solo sirve para demostrar el mecanismo.

Antes de usar información real, revisar tratamiento de datos, autorización, aislamiento y seguridad con cada participante. El segundo paso posible es un acuerdo entre empresas para entrenar un ajuste común. La comunidad abierta requiere además verificación independiente del trabajo y controles para rechazar aportes inválidos o repetidos.
