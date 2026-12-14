"""Chunking recursivo de un único archivo (el watcher indexa archivo a archivo)."""
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .loaders import load_file


def chunkenizar_archivo(path: Path, chunk_size: int = config.CHUNK_SIZE,
                        chunk_overlap: int = config.CHUNK_OVERLAP) -> List[Document]:
    raw = load_file(path)
    if not raw:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""], add_start_index=True,
    )
    chunks = splitter.split_documents(raw)
    for i, c in enumerate(chunks):
        pagina = f":p{c.metadata['page']}" if "page" in c.metadata else ""
        c.metadata["chunk_id"] = f"{path.stem}{pagina}:c{i}"
    return chunks
