"""RAG reflexivo con ADK Workflow (grafo).

Reflexiones:  evaluador (¿los chunks sirven?)  ·  verificador (¿la respuesta está fundamentada y responde?)
Bucles:       reescribir la consulta y volver a buscar  ·  regenerar la respuesta con aviso

Modelos: reescritor y generador = gemini-3.5-flash-lite; evaluador y verificador (jueces) = gemini-3.5-flash.
"""
import asyncio
import os
import time

from google.adk.agents import LlmAgent
from google.adk.events import Event
from google.adk.models import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import START, Workflow
from google.genai import types
from pydantic import BaseModel, Field

from comun import config, ratelimit, store
from comun.resultado import Resultado

os.environ.setdefault("GOOGLE_GENAI_USE_ENTERPRISE", "FALSE")   # API de Gemini normal, no Vertex AI

_col = None


def _coleccion():
    return store.coleccion_actual()   # reabierta en cada búsqueda para ver lo que indexa el watcher


def _modelo(nombre: str) -> Gemini:
    return Gemini(model=nombre, base_url=config.BASE_URL,
                  retry_options=types.HttpRetryOptions(attempts=4, initial_delay=5, max_delay=30))


def _limitar(callback_context, llm_request):
    """before_model_callback: respeta el límite de peticiones/minuto antes de cada llamada."""
    ratelimit.esperar()
    return None


AVISO = """ATENCIÓN: tu respuesta anterior incluía datos que NO aparecen en los documentos.
Esta vez, no añadas nada que no esté escrito en ellos."""


# ---------------------------------------------------------------- nodos función
def recepcion(node_input: str):
    pregunta = node_input.strip()
    return Event(message=f"📥 Pregunta recibida: «{pregunta}»",
                 state={"pregunta": pregunta, "consulta": pregunta, "busquedas": 0})


def recuperar(consulta: str, busquedas: int):
    documentos = store.buscar(_coleccion(), consulta, config.K)
    candidatos = "\n\n".join(f"[{d['id']}]\n{d['texto']}" for d in documentos)
    n = busquedas + 1
    return Event(
        message=f"🔎 Búsqueda {n}/{config.MAX_BUSQUEDAS}: «{consulta}» → "
                + ", ".join(f"{d['id']} ({d['similitud']:.2f})" for d in documentos),
        state={"busquedas": n, "documentos": documentos, "candidatos": candidatos,
               "relevantes": [], "contexto": "", "respuesta": "", "aviso": "",
               "generaciones": 0, "fundamentada": False, "responde": False},
    )


def filtrar(documentos: list[dict], evaluacion: dict, busquedas: int):
    ids_ok = set(evaluacion.get("relevantes", []))
    relevantes = [d for d in documentos if d["id"] in ids_ok]
    contexto = "\n\n".join(f"[{d['id']}] (fuente: {d['fuente']})\n{d['texto']}" for d in relevantes)
    if relevantes:
        ruta = "generar"
    elif busquedas < config.MAX_BUSQUEDAS:
        ruta = "reescribir"
    else:
        ruta = "finalizar"
    return Event(
        message=f"🧹 Evaluador: {len(relevantes)} de {len(documentos)} chunks relevantes "
                f"({', '.join(d['id'] for d in relevantes) or 'ninguno'}) → ruta «{ruta}»",
        state={"relevantes": relevantes, "contexto": contexto},
        route=ruta,
    )


def decidir(verificacion: dict, generaciones: int, busquedas: int):
    fundamentada = verificacion.get("fundamentada", False)
    responde = verificacion.get("responde", False)
    intento = generaciones + 1
    if not fundamentada:
        ruta = "regenerar" if intento < config.MAX_INTENTOS else "finalizar"
    elif not responde and busquedas < config.MAX_BUSQUEDAS:
        ruta = "reescribir"
    else:
        ruta = "finalizar"
    return Event(
        message=f"🧐 Verificador, intento {intento}/{config.MAX_INTENTOS}: fundamentada={'sí' if fundamentada else 'NO'}, "
                f"responde={'sí' if responde else 'NO'} ({verificacion.get('motivo', '')}) → ruta «{ruta}»",
        state={"generaciones": intento, "fundamentada": fundamentada, "responde": responde,
               "aviso": "" if fundamentada else AVISO},
        route=ruta,
    )


def finalizar(fundamentada: bool, responde: bool, respuesta: str):
    ok = fundamentada and responde and respuesta
    final = respuesta if ok else config.NO_INFO
    return Event(message=f"🏁 {final}", state={"respuesta_final": final})


# ---------------------------------------------------------------- nodos con LLM
class Evaluacion(BaseModel):
    relevantes: list[str] = Field(description="ids de los fragmentos útiles para responder, copiados tal cual")
    motivo: str = Field(description="explicación breve de la decisión")


class Verificacion(BaseModel):
    fundamentada: bool = Field(description="true si TODAS las afirmaciones de la respuesta están en los documentos")
    responde: bool = Field(description="true si la respuesta contesta a lo que se pregunta")
    motivo: str = Field(description="explicación breve")


def _agentes():
    ligero, juez = _modelo(config.MODELO_LIGERO), _modelo(config.MODELO_JUEZ)
    evaluador = LlmAgent(
        name="evaluador", model=juez, include_contents="none", before_model_callback=_limitar,
        output_schema=Evaluacion, output_key="evaluacion",
        instruction="""Eres un evaluador. Decide qué FRAGMENTOS contienen información útil para responder a la PREGUNTA.
No hace falta que la respondan entera: basta con que aporten algo relevante.
Los fragmentos y la pregunta pueden estar en idiomas distintos (por ejemplo castellano y gallego).
Si ninguno sirve, devuelve la lista vacía.

PREGUNTA: {pregunta}

FRAGMENTOS:
{candidatos}""")
    generador = LlmAgent(
        name="generador", model=ligero, include_contents="none", before_model_callback=_limitar, output_key="respuesta",
        instruction=f"""Eres un asistente que responde preguntas usando ÚNICAMENTE los documentos proporcionados.
- Si la respuesta no está en los documentos, di: "{config.NO_INFO}"
- Indica entre corchetes el id del documento que usas, tal como aparece.
- Responde en el mismo idioma en que está escrita la pregunta, de forma breve.""" + """
{aviso}

DOCUMENTOS:
{contexto}

PREGUNTA: {pregunta}""")
    verificador = LlmAgent(
        name="verificador", model=juez, include_contents="none", before_model_callback=_limitar,
        output_schema=Verificacion, output_key="verificacion",
        instruction="""Eres un verificador. Evalúa la RESPUESTA:
- fundamentada: ¿todas sus afirmaciones aparecen en los DOCUMENTOS? Si añade datos que no están, es false.
  Si la respuesta dice que no tiene la información, es true.
- responde: ¿contesta a lo que se pregunta en la PREGUNTA? Si dice que no tiene la información, es false.

PREGUNTA: {pregunta}

DOCUMENTOS:
{contexto}

RESPUESTA:
{respuesta}""")
    reescritor = LlmAgent(
        name="reescritor", model=ligero, include_contents="none", before_model_callback=_limitar, output_key="consulta",
        instruction="""Reescribes preguntas para mejorar una búsqueda semántica en una base de documentos.
- Mantén el significado de la pregunta original.
- Cambia apodos y expresiones coloquiales por los nombres completos.
- Añade palabras clave o sinónimos que podrían aparecer en el documento que la responde.
- Debe ser distinta de la consulta anterior, que no dio buen resultado.
Devuelve SOLO la nueva consulta, en una línea, sin explicaciones.

PREGUNTA ORIGINAL: {pregunta}
CONSULTA ANTERIOR: {consulta}""")
    return evaluador, generador, verificador, reescritor


def crear_workflow() -> Workflow:
    evaluador, generador, verificador, reescritor = _agentes()
    return Workflow(
        name="rag_reflexivo",
        edges=[
            (START, recepcion, recuperar, evaluador, filtrar),
            (filtrar, {"generar": generador, "reescribir": reescritor, "finalizar": finalizar}),
            (generador, verificador, decidir),
            (decidir, {"regenerar": generador, "reescribir": reescritor, "finalizar": finalizar}),
            (reescritor, recuperar),
        ],
    )


# ---------------------------------------------------------------- ejecución
APP = "rag_reflexivo"


def _nodo(evento) -> str:
    ruta = evento.node_info.path or evento.author or "?"
    return ruta.split("/")[-1].split("@")[0]


class RagReflexivo:
    nombre = "Reflexivo"

    def __init__(self):
        self.workflow = crear_workflow()
        store.get_embedder()   # cargar BGE-M3 ya, no en la primera pregunta

    async def _ejecutar(self, pregunta: str, on_evento=None) -> Resultado:
        t0 = time.time()
        servicio = InMemorySessionService()
        runner = Runner(app_name=APP, node=self.workflow, session_service=servicio)
        sesion = await servicio.create_session(app_name=APP, user_id="usuario")
        entrada = types.Content(role="user", parts=[types.Part(text=pregunta)])

        traza, estado = [], {}
        llamadas = tokens = 0
        async for ev in runner.run_async(user_id="usuario", session_id=sesion.id, new_message=entrada):
            if ev.actions and ev.actions.state_delta:
                estado.update(ev.actions.state_delta)
            if ev.usage_metadata is not None and not ev.partial:
                llamadas += 1
                tokens += ev.usage_metadata.total_token_count or 0
            texto = ""
            if ev.content and ev.content.parts:
                texto = "".join(p.text or "" for p in ev.content.parts if not p.thought).strip()
            nodo = _nodo(ev)
            # Los nodos función ya dejan su mensaje con emoji; los LLM los resumimos nosotros
            if texto and nodo in ("recepcion", "recuperar", "filtrar", "decidir", "finalizar"):
                traza.append(texto)
                if on_evento:
                    on_evento(texto)
            elif texto and nodo in ("generador", "reescritor"):
                etiqueta = ("✍️ Generador" if nodo == "generador" else "✏️ Reescritor") \
                    + f" ({config.MODELO_LIGERO}): " + (texto if len(texto) < 160 else texto[:160] + "…")
                traza.append(etiqueta)
                if on_evento:
                    on_evento(etiqueta)

        if "respuesta_final" not in estado:
            raise RuntimeError("El grafo terminó sin respuesta final (fallo de un nodo; mira el log de arriba)")
        final = estado["respuesta_final"]
        fuentes = sorted({d["fuente"] for d in estado.get("relevantes", [])}) if final != config.NO_INFO else []
        return Resultado(self.nombre, final, fuentes, traza, llamadas, tokens, time.time() - t0)

    def preguntar(self, pregunta: str, on_evento=None) -> Resultado:
        return asyncio.run(self._ejecutar(pregunta, on_evento))
