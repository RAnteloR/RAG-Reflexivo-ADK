"""Proceso independiente que vigila la carpeta de documentos y vectoriza lo nuevo.

Uso:  python -m rag.watcher            (vigila hasta Ctrl+C)
      python -m rag.watcher --once     (sincroniza una vez y termina)

Compara el contenido de la carpeta con lo que hay en Chroma (por hash SHA-256):
  - archivo nuevo      -> se vectoriza y se guarda
  - archivo modificado -> se reemplazan sus chunks
  - archivo borrado    -> se eliminan sus chunks
Al arrancar también recupera lo que se añadió mientras el watcher estaba parado.
"""
import argparse
import logging
import time
from pathlib import Path

from . import config, store

log = logging.getLogger("watcher")


def archivos_validos(carpeta: Path) -> dict[str, Path]:
    return {p.name: p for p in sorted(carpeta.rglob("*"))
            if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTS
            and not p.name.startswith(("~$", "."))}


def esta_estable(p: Path, espera: float = 0.5) -> bool:
    """Evita leer un archivo que todavía se está copiando."""
    try:
        t0 = p.stat().st_size
        time.sleep(espera)
        return t0 == p.stat().st_size and t0 > 0
    except FileNotFoundError:
        return False


def sincronizar(col) -> int:
    en_disco = archivos_validos(config.DOCS_DIR)
    en_bd = store.indexados(col)
    cambios = 0
    for nombre, path in en_disco.items():
        try:
            nuevo = nombre not in en_bd
            if not nuevo and store.hash_archivo(path) == en_bd[nombre]:
                continue
            if not esta_estable(path):
                continue
            t0 = time.time()
            n = store.indexar_archivo(col, path)
            log.info("%s %s -> %d chunks (%.1fs)", "NUEVO" if nuevo else "MODIFICADO", nombre, n, time.time() - t0)
            cambios += 1
        except Exception as e:  # un archivo roto no debe tumbar el watcher
            log.warning("No se pudo indexar %s: %s", nombre, e)
    for nombre in set(en_bd) - set(en_disco):
        n = store.eliminar_archivo(col, nombre)
        log.info("BORRADO %s -> %d chunks eliminados", nombre, n)
        cambios += 1
    return cambios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="sincroniza una vez y termina")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [watcher] %(message)s", datefmt="%H:%M:%S")
    for ruidoso in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
    config.DOCS_DIR.mkdir(exist_ok=True)
    col = store.get_collection()
    log.info("Vigilando %s (chunks en la base: %d)", config.DOCS_DIR, col.count())
    store.get_embedder()  # carga el modelo ya, no con el primer documento
    sincronizar(col)
    if args.once:
        log.info("Sincronizado. Chunks en la base: %d", col.count())
        return
    try:
        while True:
            time.sleep(config.WATCH_INTERVAL)
            sincronizar(col)
    except KeyboardInterrupt:
        log.info("Watcher detenido.")


if __name__ == "__main__":
    main()
