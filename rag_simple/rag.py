"""RAG simple (el de la tarea anterior): recuperar -> (generar | sin_info). Una sola llamada al LLM."""
import time

import requests

from comun import config, ratelimit, store
from comun.resultado import Resultado

INSTRUCCIONES = f"""Eres un asistente que responde preguntas usando ÚNICAMENTE los documentos proporcionados.
- Si la respuesta no está en los documentos, di: "{config.NO_INFO}"
- Indica entre corchetes el id del documento que usas, por ejemplo [apuntes:p3:c12].
- Responde en el mismo idioma de la pregunta, de forma breve."""


def llamar_gemini(modelo: str, sistema: str, usuario: str) -> tuple[str, int]:
    base = config.BASE_URL or "https://generativelanguage.googleapis.com"
    url = f"{base}/v1beta/models/{modelo}:generateContent"
    cuerpo = {"contents": [{"role": "user", "parts": [{"text": usuario}]}],
              "systemInstruction": {"parts": [{"text": sistema}]},
              "generationConfig": {"temperature": 0}}
    for intento in range(4):
        ratelimit.esperar()
        r = requests.post(url, json=cuerpo, timeout=60, headers={"x-goog-api-key": config.API_KEY})
        if r.status_code in (429, 500, 503) and intento < 3:
            time.sleep(5 * 2 ** intento)
            continue
        if not r.ok:
            raise RuntimeError(f"{modelo}: HTTP {r.status_code} {r.text[:300]}")
        j = r.json()
        texto = "".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"])
        return texto, j.get("usageMetadata", {}).get("totalTokenCount", 0)


class RagSimple:
    nombre = "Simple"

    def __init__(self):
        self.col = store.get_collection()

    def preguntar(self, pregunta: str) -> Resultado:
        t0 = time.time()
        traza = []
        self.col = store.coleccion_actual()   # ver lo que indexa el watcher mientras el chat está abierto
        docs = store.buscar(self.col, pregunta, config.SIMPLE_K)
        traza.append(f"🔎 Búsqueda: " + ", ".join(f"{d['id']} ({d['similitud']:.2f})" for d in docs))
        docs = [d for d in docs if d["similitud"] >= config.SIMPLE_MIN_SIMILARITY]
        if not docs:
            traza.append(f"⛔ Ningún chunk supera el umbral {config.SIMPLE_MIN_SIMILARITY}")
            return Resultado(self.nombre, config.NO_INFO, [], traza, 0, 0, time.time() - t0)
        contexto = "\n\n".join(f"[{d['id']}] (fuente: {d['fuente']})\n{d['texto']}" for d in docs)
        texto, tokens = llamar_gemini(config.MODELO_LIGERO, INSTRUCCIONES,
                                      f"DOCUMENTOS:\n{contexto}\n\nPREGUNTA: {pregunta}")
        traza.append(f"✍️ Generador ({config.MODELO_LIGERO}) con {len(docs)} chunks")
        return Resultado(self.nombre, texto.strip(), sorted({d["fuente"] for d in docs}), traza,
                         1, tokens, time.time() - t0)
