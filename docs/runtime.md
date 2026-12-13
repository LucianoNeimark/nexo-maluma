# Python incluido en la app para Mac

Este paso corresponde a quien genera el paquete. Quien recibe la app usa el intérprete y los paquetes que ya contiene. No necesita Python, Homebrew ni una cuenta en Hugging Face.

## Compilación

Desde la raíz del repositorio, en una Mac con Apple Silicon y macOS 14 o posterior, ejecutá

```sh
./scripts/build_runtime.sh
```

La primera ejecución usa Internet. El script verifica los SHA-256 de los archivos descargados, instala en una carpeta temporal, comprueba las dependencias y ejecuta una operación con MLX antes de mover el resultado a `.build/runtime`. Los archivos de compilación quedan excluidos de Git. Podés reutilizar la caché local en otras compilaciones.

- El intérprete es [CPython 3.12.16 de Astral](https://github.com/astral-sh/python-build-standalone/releases/tag/20261211), variante `aarch64-apple-darwin-install_only_stripped`. Se incluyen las licencias de la [misma versión de Python Build Standalone](https://github.com/astral-sh/python-build-standalone/tree/20261211) en `runtime/licenses`.
- [requirements.txt](../requirements.txt) fija las versiones. El destino de pip es `macosx_14_0_arm64` para que una Mac de compilación con un sistema más reciente no elija binarios que dependan de su versión de macOS. Las licencias que contienen los paquetes se conservan junto a sus metadatos.
- Al integrar el intérprete en el paquete, invocá `runtime/bin/python3.12 -I -B -u`. Estas opciones aíslan los módulos instalados por el usuario, evitan modificar el paquete con archivos de bytecode y muestran la salida en tiempo real.

## Actualizar las dependencias

Al cambiar una versión, descargá y revisá los nuevos archivos binarios en una carpeta vacía. El valor de `wheels_sha` identifica tanto los nombres de los archivos como sus contenidos. Después de revisar la nueva selección, calculá su valor así

```sh
dest=$(mktemp -d)
.build/runtime/bin/python3.12 -I -B -m pip --isolated download \
  --no-deps --only-binary=:all: --platform macosx_14_0_arm64 \
  -r requirements.txt --dest "$dest"
(cd "$dest" && shasum -a 256 *.whl | LC_ALL=C sort | shasum -a 256)
```

Actualizá `wheels_sha` en el script y volvé a compilar el paquete. Si actualizás el intérprete, verificá también el hash del archivo de Astral y el de sus licencias. Al cambiar de versión menor de Python hay que actualizar la ruta al intérprete, la ruta de instalación de los paquetes y los binarios seleccionados.
