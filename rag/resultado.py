from dataclasses import dataclass, field


@dataclass
class Resultado:
    """Lo que devuelve cualquier RAG, para poder compararlos y mostrarlos en el chat."""
    sistema: str
    respuesta: str
    fuentes: list[str] = field(default_factory=list)
    traza: list[str] = field(default_factory=list)
    llamadas_llm: int = 0
    tokens: int = 0
    segundos: float = 0.0
