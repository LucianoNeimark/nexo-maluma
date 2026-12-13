"""Asistente para unirse a una sola corrida comunitaria por invitación."""
import argparse
import getpass
import ipaddress
import os
import re
import sys
import warnings

import httpx

if __package__:
    from . import motor, nodo, red
else:
    import motor
    import nodo
    import red


def endpoint(value):
    address, colon, port = value.strip().partition(":")
    host = ipaddress.IPv4Address(address)
    if colon and (not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535):
        raise ValueError("Puerto inválido.")
    return nodo.private_url(f"http://{host}:{int(port) if colon else 8791}")


def invitation():
    while True:
        try:
            url = endpoint(input("IPv4 privada del coordinador (puerto opcional, 8791 por defecto) > "))
            break
        except (ValueError, argparse.ArgumentTypeError):
            print("Revisá la dirección. Usá el formato 100.90.0.1:8791.")
    while True:
        slot = input("Puesto asignado (1, 2 o 3) > ").strip()
        if slot in ("1", "2", "3"):
            return url, int(slot) - 1
        print("Ingresá el número de puesto de la invitación.")


def main():
    for key in ("NEXO_TOKEN", "NEXO_NODE_TOKEN"):
        os.environ.pop(key, None)
    if not sys.stdin.isatty():
        raise SystemExit("Abrí Aportar a Nexo.command en una terminal interactiva.")
    print("Nexo · Aportar mi Mac\n")
    print("Conectate a la VPN cifrada de tu grupo y verificá quién te invitó.")
    print("Nexo usa HTTP dentro de la VPN y no puede comprobar si el túnel está activo.")
    print("Podés salir en cualquier momento con Ctrl+C.\n")
    motor.prepare()
    url, slot = invitation()
    print(f"\nComunidad · {url} · Puesto {slot + 1} · Una corrida")
    print(f"Tu Mac usará los pesos locales de Qwen y {red.SHARDS[slot]} consultas ficticias.")
    print("Recibirá el ajuste del modelo y devolverá los parámetros actualizados, el puesto,")
    print("la identificación de la corrida, la ronda y la cantidad de ejemplos. El texto queda acá.")
    print("Si la corrida se completa, tu puesto recibe un crédito de prueba por ronda, sin valor monetario.")
    if input("\n¿Confirmás el coordinador, el puesto y este aporte? [s/N] ").strip().lower() not in ("s", "sí", "si"):
        print("Cancelado. No te conectaste al coordinador.")
        return

    # getpass can fall back to visible input if it cannot turn off terminal echo.
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            token = getpass.getpass("Clave del puesto (oculta) > ")
        except getpass.GetPassWarning:
            raise SystemExit("No se pudo ocultar la clave. Usá la app Terminal de tu Mac.") from None
    if not re.fullmatch(r"[!-~]{32,}", token):
        raise SystemExit("Clave inválida. Revisá la clave del puesto con quien te invitó.")

    print("Cargando el modelo local…", flush=True)
    from nexo.model import Model
    model = Model()
    received = 0

    def progress(response):
        nonlocal received
        if response.request.url.path == "/worker/result" and response.status_code in (200, 204):
            received += 1
            print(f"El coordinador recibió tu aporte de la ronda {received}.", flush=True)

    with httpx.Client(base_url=url, trust_env=False, follow_redirects=False, timeout=10,
                      headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
                      event_hooks={"response": [progress]}) as client:
        print("Esperando una tarea del coordinador. Para desconectarte, usá Ctrl+C.", flush=True)
        nodo.run(client, model, slot, "community", once=True)
    print("La sesión terminó. Consultá el resultado con quien coordinó el entrenamiento.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nAporte detenido.")
    except Exception:
        sys.exit("No se pudo completar el aporte. Revisá la VPN, el puesto y la clave de comunidad.")
