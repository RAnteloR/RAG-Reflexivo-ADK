"""Limitador de ritmo compartido: el proxy permite ~20 peticiones/minuto a la API."""
import threading
import time
from collections import deque

MAX_POR_MINUTO = 17   # margen bajo el límite de 20
_lock = threading.Lock()
_marcas: deque = deque()


def esperar() -> None:
    """Bloquea hasta que se pueda hacer otra petición sin pasarse del límite."""
    while True:
        with _lock:
            ahora = time.monotonic()
            while _marcas and ahora - _marcas[0] > 60:
                _marcas.popleft()
            if len(_marcas) < MAX_POR_MINUTO:
                _marcas.append(ahora)
                return
            espera = 60 - (ahora - _marcas[0]) + 0.1
        time.sleep(espera)
