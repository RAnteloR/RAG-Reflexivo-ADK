"""Compara el RAG simple con el RAG reflexivo sobre un conjunto de preguntas con respuesta conocida.

Uso:  python compare.py [--solo N]

Antes de empezar sincroniza la carpeta docs/ (como haría el watcher), así que los documentos
nuevos que haya en ella entran en la comparación.
Acierto = la respuesta contiene TODAS las palabras clave esperadas (o, en las preguntas sin
respuesta en los documentos, la respuesta es "No tengo esa información...").
"""
import argparse
import json
import logging
import re
import unicodedata
from pathlib import Path

from comun import config, store, watcher
from rag_adk.rag import RagReflexivo
from rag_simple.rag import RagSimple

# tipo: directa | coloquial | multi-doc | gallego | sin_respuesta
PREGUNTAS = [
    ("directa", "¿Cuánto tiempo se fríen las patatas para la tortilla?", [["20 minutos"]]),
    ("directa", "¿Qué ingredientes lleva la paella valenciana?", [["arroz"], ["pollo"], ["conejo"], ["azafr"]]),
    ("directa", "¿Cuánto tiempo se conserva la tortilla en la nevera?", [["2 dias"]]),
    ("directa", "¿Qué porcentaje de clientes en Madrid prefirió la tortilla con cebolla?", [["60"]]),
    ("directa", "¿Cómo se sirve el cocido madrileño?", [["tres vuelcos", "tres"]]),
    ("coloquial", "¿Qué es el socarrat?", [["arroz"], ["tostad"]]),
    ("coloquial", "¿Cuál es la sopa fría andaluza y de qué se hace?", [["gazpacho"], ["tomate"]]),
    ("coloquial", "¿Qué tortilla gallega es famosa por estar casi líquida?", [["betanzos"]]),
    ("coloquial", "¿Quién se supone que se inventó la tortilla durante el sitio de Bilbao?", [["zumalac"]]),
    ("multi-doc", "¿Qué diferencia hay entre el gazpacho y el salmorejo?", [["pepino", "pimiento"], ["espeso"]]),
    ("multi-doc", "¿Qué patata es mejor para la tortilla y cuánto reposo necesita al final?", [["vieja", "kennebec", "agria", "monalisa"], ["3", "5"]]),
    ("multi-doc", "¿Qué tamaño de sartén y cuántos huevos se recomiendan para la tortilla?", [["24"], ["huevos"]]),
    ("gallego", "Como se serve o polbo á feira?", [["madeira", "madera"], ["aceite"]]),
    ("gallego", "De onde é típica a tortilla máis xugosa e líquida?", [["betanzos"]]),
    ("sin_respuesta", "¿Cuál es la capital de Australia?", None),
    ("sin_respuesta", "¿Quién ganó el Mundial de fútbol de 2010?", None),
    ("sin_respuesta", "¿Cuántas calorías tiene una ración de paella?", None),
    ("sin_respuesta", "¿Qué temperatura alcanza el aceite para freír croquetas?", None),
]


def norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return re.sub(r"[̀-ͯ]", "", t)


def acierta(respuesta: str, esperado) -> bool:
    if esperado is None:  # no está en los documentos: lo correcto es admitirlo
        return norm(config.NO_INFO)[:20] in norm(respuesta)
    r = norm(respuesta)
    return all(any(norm(alt) in r for alt in grupo) for grupo in esperado)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", type=int, help="usar solo las N primeras preguntas")
    args = ap.parse_args()
    for n in ("httpx", "httpcore", "huggingface_hub", "google_genai", "google.adk"):
        logging.getLogger(n).setLevel(logging.ERROR)

    col = store.get_collection()
    watcher.sincronizar(col)
    print(f"Base vectorial: {col.count()} chunks, {len(store.indexados(col))} documentos\n")

    sistemas = [RagSimple(), RagReflexivo()]
    preguntas = PREGUNTAS[:args.solo] if args.solo else PREGUNTAS
    filas = []
    for tipo, q, esperado in preguntas:
        for s in sistemas:
            try:
                r = s.preguntar(q)
                ok = acierta(r.respuesta, esperado)
                filas.append({"tipo": tipo, "pregunta": q, "sistema": r.sistema, "acierto": ok,
                              "respuesta": r.respuesta, "segundos": round(r.segundos, 2),
                              "llamadas": r.llamadas_llm, "tokens": r.tokens, "traza": r.traza})
            except Exception as e:
                filas.append({"tipo": tipo, "pregunta": q, "sistema": s.nombre, "acierto": False,
                              "respuesta": f"ERROR: {e}", "segundos": 0, "llamadas": 0, "tokens": 0, "traza": []})
            f = filas[-1]
            print(f"{'✔' if f['acierto'] else '✘'} {f['sistema']:<9} {f['segundos']:>5.1f}s {f['llamadas']}ll  {q}")

    def resumen(sistema, tipo=None):
        fs = [f for f in filas if f["sistema"] == sistema and (tipo is None or f["tipo"] == tipo)]
        n = len(fs) or 1
        return (sum(f["acierto"] for f in fs), len(fs), sum(f["segundos"] for f in fs) / n,
                sum(f["llamadas"] for f in fs) / n, sum(f["tokens"] for f in fs) / n)

    tipos = sorted({f["tipo"] for f in filas}, key=lambda t: [x[0] for x in PREGUNTAS].index(t))
    lineas = ["| Categoría | Sistema | Aciertos | Tiempo medio | Llamadas LLM | Tokens medios |", "|---|---|---|---|---|---|"]
    for t in tipos + [None]:
        for s in ("Simple", "Reflexivo"):
            a, n, seg, ll, tk = resumen(s, t)
            lineas.append(f"| {t or '**TOTAL**'} | {s} | {a}/{n} | {seg:.1f}s | {ll:.1f} | {tk:.0f} |")
    tabla = "\n".join(lineas)
    print("\n" + tabla)

    salida = config.ROOT / "resultados"
    salida.mkdir(exist_ok=True)
    (salida / "comparacion.json").write_text(json.dumps(filas, ensure_ascii=False, indent=1), encoding="utf-8")
    (salida / "comparacion.md").write_text(tabla + "\n", encoding="utf-8")
    print(f"\nGuardado en {salida}/comparacion.json y comparacion.md")


if __name__ == "__main__":
    main()
