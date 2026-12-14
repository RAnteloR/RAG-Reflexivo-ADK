"""Configuración central: rutas, chunking, recuperación y modelos."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"          # carpeta vigilada por el watcher
CHROMA_DIR = ROOT / "chroma_rag"
COLLECTION = "docs_reflexivo"     # la usan el RAG simple y el reflexivo (misma base, comparación justa)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".docx"}
WATCH_INTERVAL = 2.0              # segundos entre revisiones de la carpeta

# Embeddings
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_MAX_SEQ_LENGTH = 512

# Gemini (API nativa; la URL puede ser un proxy)
API_KEY = os.getenv("GOOGLE_API_KEY")
BASE_URL = (os.getenv("GOOGLE_GEMINI_BASE_URL") or os.getenv("GEMINI_BASE_URL") or "").rstrip("/") or None
MODELO_LIGERO = "gemini-3.5-flash-lite"   # reescritor y generador (y el RAG simple)
MODELO_JUEZ = "gemini-3.5-flash"          # evaluador y verificador

# RAG simple (idéntico al de la tarea anterior)
SIMPLE_K = 3
SIMPLE_MIN_SIMILARITY = 0.40

# RAG reflexivo
K = 4               # chunks por búsqueda
MAX_BUSQUEDAS = 3   # 1 búsqueda inicial + 2 reescrituras
MAX_INTENTOS = 3    # intentos de redactar una respuesta fundamentada por búsqueda

NO_INFO = "No tengo esa información en los documentos."
