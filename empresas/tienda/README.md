# Tienda Sur

Este es el ejemplo de soporte de Nexo, tomado de `examples/product/sample/support.py` en la revisión `bc4c73a` de `nexo-maluma`. La empresa es ficticia. El panel lee el código sin ejecutarlo. El análisis y el entrenamiento funcionan sin credenciales del proveedor.

El piloto busca `support.py` en la raíz elegida. Reconoce el contrato Python de este ejemplo, incluida la función asíncrona `classify(text, client)`, el mensaje de clasificación y la validación de las cuatro etiquetas. Permite algunos cambios de modelo, comentarios y formato. Si cambia la estructura, la revisión queda pendiente y el piloto rechaza la importación.

## Probar la integración en una copia

Descargá el parche de una corrida completa y revisalo antes de aplicarlo. En una copia limpia de la carpeta del ejemplo, usá la ruta a tu descarga en lugar de `/ruta/al/parche.diff`.

```sh
git apply --check /ruta/al/parche.diff
git apply /ruta/al/parche.diff
```

La aplicación que llame a `classify` debe inyectar el cliente habitual. Solo si esa aplicación arranca con `NEXO_LOCAL=1` intentará clasificar primero en el panel local. El parche fija el puerto y la versión entrenada. Para la primera prueba usá un cliente ficticio y mensajes sintéticos.

**El proveedor original sigue activo como respaldo.** Recibe la consulta si el ajuste local está desactivado, el mensaje supera 300 caracteres, el panel no responde en 1,5 segundos, la respuesta es inválida o la confianza es inferior a 0,90. Ese umbral es una decisión de la demo y requiere validación con datos representativos.

Para desactivar la ruta local, quitá `NEXO_LOCAL` del entorno y reiniciá tu aplicación. Para retirar el cambio de código, ejecutá `git apply -R /ruta/al/parche.diff` sobre la misma copia.
