"""Base vectorial: embeddings BGE-M3 + ChromaDB, con indexado incremental por archivo."""
import hashlib
from pathlib import Path

import chromadb

from . import config
from .chunking import chunkenizar_archivo

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        _embedder.max_seq_length = config.EMBEDDING_MAX_SEQ_LENGTH
    return _embedder


def get_collection():
    cliente = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return cliente.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def coleccion_actual():
    """Colección reabierta desde disco. El chat la usa en cada pregunta: Chroma mantiene el índice
    en memoria por proceso y no ve lo que el watcher (otro proceso) añade después de abrirla."""
    from chromadb.api.shared_system_client import SharedSystemClient
    SharedSystemClient.clear_system_cache()
    return get_collection()


def hash_archivo(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexados(col) -> dict[str, str]:
    """{doc_key: file_hash} de lo que ya hay en la base."""
    metas = col.get(include=["metadatas"])["metadatas"]
    return {m["doc_key"]: m["file_hash"] for m in metas}


def eliminar_archivo(col, nombre: str) -> int:
    ids = col.get(where={"doc_key": nombre})["ids"]
    if ids:
        col.delete(ids=ids)
    return len(ids)


def indexar_archivo(col, path: Path) -> int:
    """Trocea, vectoriza y guarda un archivo (sustituye sus chunks anteriores si ya existía)."""
    h = hash_archivo(path)
    chunks = chunkenizar_archivo(path)
    eliminar_archivo(col, path.name)
    if not chunks:
        return 0
    textos = [c.page_content for c in chunks]
    vectores = get_embedder().encode(textos, normalize_embeddings=True, batch_size=16)

    def meta(c):
        m = {"source": c.metadata["source"], "doc_key": c.metadata["doc_key"],
             "file_hash": h, "start_index": c.metadata.get("start_index", 0)}
        if "page" in c.metadata:
            m["page"] = c.metadata["page"]
        return m

    col.add(ids=[c.metadata["chunk_id"] for c in chunks], embeddings=vectores.tolist(),
            documents=textos, metadatas=[meta(c) for c in chunks])
    return len(chunks)


def buscar(col, consulta: str, k: int) -> list[dict]:
    v = get_embedder().encode([consulta], normalize_embeddings=True).tolist()
    n = min(k, col.count())
    if n == 0:
        return []
    res = col.query(query_embeddings=v, n_results=n, include=["documents", "metadatas", "distances"])
    out = []
    for i, t, m, d in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        fuente = m["doc_key"] + (f", pág. {m['page']}" if "page" in m else "")
        out.append({"id": i, "texto": t, "fuente": fuente, "similitud": round(1 - d, 2)})
    return out
