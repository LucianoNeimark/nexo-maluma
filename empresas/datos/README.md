# Consultas de soporte para comercio electrónico

Las 200 consultas son ficticias, escritas en español de Argentina y otros países de América Latina para la demo de Nexo. No contienen datos de clientes. Cada línea es un objeto JSON en UTF-8 con el mensaje en `text` y una sola categoría en `label`.

| Categoría | Qué pide la persona | Entrenamiento | Evaluación |
| --- | --- | ---: | ---: |
| `envios` | Recibir, rastrear o retirar el pedido original | 40 | 10 |
| `pagos` | Pagar, financiar, facturar o revisar cargos | 40 | 10 |
| `devoluciones` | Cancelar, devolver, cambiar, pedir un reintegro o usar la garantía | 40 | 10 |
| `cuenta` | Acceder a su perfil, protegerlo o modificar datos y permisos | 40 | 10 |

La etiqueta sigue la acción que se solicita. Pedir un reintegro a la tarjeta corresponde a `devoluciones`, aunque se mencione un medio de pago. Corregir el domicilio de un envío en curso corresponde a `envios`. Editar la libreta de direcciones del perfil corresponde a `cuenta`.

## Cómo interpretar la demo

Los archivos `nodo-1.jsonl`, `nodo-2.jsonl` y `nodo-3.jsonl` son las particiones de los 160 ejemplos de `data/train.jsonl` de Nexo. Se usó el reparto estratificado de la versión 1 con semilla 42. Reservá `eval.jsonl` para comparar resultados con las mismas 40 consultas antes y después del ajuste. Se revisaron ambos archivos para evitar consultas repetidas, incluso al ignorar mayúsculas, acentos y puntuación.

Cada acierto modifica la exactitud global en 2,5 puntos porcentuales. Las cuatro categorías pesan lo mismo y todas las preguntas pertenecen a alguna de ellas. El resultado no mide cuántas consultas reales pueden automatizarse. Para estimarlo, hace falta evaluar una muestra independiente y anonimizada que incluya consultas ambiguas, ajenas a las cuatro categorías y con varias intenciones.
