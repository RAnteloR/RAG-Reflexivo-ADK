# RAG reflexivo con Google ADK

Sistema RAG reflexivo sobre **comidas tradicionales españolas / tortilla de patatas** (mismos documentos que la tarea anterior, ampliados), construido con **ADK `Workflow`** (grafo). Incluye un **watcher** independiente que indexa los documentos nuevos y un **chat tkinter**.

## Arquitectura

```
 docs/  ──(proceso aparte: comun.watcher)──►  chunking → BGE-M3 → ChromaDB  ◄── RAG simple / RAG reflexivo
```

Grafo del RAG reflexivo (`rag_adk/rag.py`):

```
START → recepcion → recuperar → evaluador → filtrar ─generar──► generador → verificador → decidir
                        ▲                     │                      ▲                      │
                        │                     ├─reescribir─┐         └──────regenerar───────┤
                        └──────── reescritor ◄┴────────────┴──────────reescribir────────────┤
                                                    filtrar/decidir ─finalizar─► finalizar
```

| Nodo | Modelo |
|---|---|
| reescritor, generador | `gemini-3.5-flash-lite` |
| evaluador, verificador (jueces) | `gemini-3.5-flash` |

Reflexiones: el **evaluador** descarta chunks irrelevantes (y fuerza reescribir la consulta si no sirve ninguno); el **verificador** comprueba que la respuesta esté fundamentada en los documentos y responda a la pregunta (si no, regenera con aviso o reescribe la consulta). Límites: 3 búsquedas, 3 intentos de redacción.

## Uso

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cp .example.env .env     # GOOGLE_API_KEY y, si hay proxy, GOOGLE_GEMINI_BASE_URL

# Terminal 1: watcher (proceso separado). Indexa lo que falte al arrancar y vigila docs/
python -m comun.watcher

# Terminal 2: chat (tkinter). Con --cli, bucle de input()
python -m rag_simple     # solo el RAG simple (el antiguo)
python -m rag_adk        # solo el RAG reflexivo con ADK
python main.py           # los dos (modos Simple / Reflexivo / Ambos)

# Comparación simple vs reflexivo
python compare.py
```

El watcher compara por hash SHA-256 lo que hay en `docs/` con Chroma: **nuevo** → vectoriza; **modificado** → reemplaza sus chunks; **borrado** → los elimina. Para probarlo, con el watcher en marcha: `cp demo_nuevos/postres_tradicionales.txt docs/` (y pregunta «¿Qué lleva la tarta de Santiago?»).

## Comparación RAG simple vs reflexivo

18 preguntas (`compare.py`), acierto automático por palabras clave; las 4 preguntas "sin respuesta" aciertan si el sistema admite no saber.

| Categoría | Sistema | Aciertos | Tiempo medio | Llamadas LLM | Tokens medios |
|---|---|---|---|---|---|
| directa | Simple | 5/5 | 0.6s | 1.0 | 761 |
| directa | Reflexivo | 5/5 | 12.8s | 3.0 | 2196 |
| coloquial | Simple | 4/4 | 0.6s | 1.0 | 679 |
| coloquial | Reflexivo | 4/4 | 14.1s | 3.0 | 2654 |
| multi-doc | Simple | 2/3 | 0.7s | 1.0 | 720 |
| multi-doc | Reflexivo | 3/3 | 18.2s | 4.3 | 4302 |
| gallego | Simple | 1/2 | 1.2s | 1.0 | 734 |
| gallego | Reflexivo | 2/2 | 7.9s | 3.0 | 2712 |
| sin_respuesta | Simple | 4/4 | 0.4s | 0.5 | 340 |
| sin_respuesta | Reflexivo | 4/4 | 17.4s | 5.0 | 3396 |
| **TOTAL** | Simple | 16/18 | 0.6s | 0.9 | 640 |
| **TOTAL** | Reflexivo | 18/18 | 14.5s | 3.7 | 2973 |

**Conclusiones**
- El reflexivo acierta más (18/18 vs 16/18): el simple falla cuando el chunk correcto queda fuera del top-3 o no pasa el umbral (preguntas multi-documento y en gallego); el evaluador ve 4 chunks y el reescritor da otra oportunidad.
- El coste es ~4× más llamadas, ~4,6× más tokens y ~20× más latencia. Los tiempos reflexivos incluyen esperas del limitador de ritmo (el proxy admite 20 peticiones/min), por lo que sobrestiman la latencia real; las llamadas y tokens no se ven afectados.
- En preguntas fuera de tema el simple es gratis (el umbral de similitud corta sin LLM); el reflexivo gasta 5 llamadas (3 evaluaciones + 2 reescrituras) para llegar a la misma conclusión.
- Limitaciones: conjunto pequeño (18 preguntas, 6 documentos cortos), una sola ejecución y métrica por palabras clave; las diferencias de 1–2 aciertos no son estadísticamente concluyentes.

## Estructura

```
rag_simple/      RAG simple (el antiguo): rag.py
rag_adk/         RAG reflexivo (ADK Workflow): rag.py
comun/           lo que comparten: config, loaders, chunking, store (BGE-M3 + Chroma),
                 watcher, ratelimit, resultado, chat_ui
main.py          chat con los dos          compare.py     evaluación comparativa
docs/            carpeta vigilada          demo_nuevos/   documentos para probar el watcher
rag_reflexivo_workflow.ipynb   notebook de partida
```
