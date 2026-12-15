# Instrucciones para generar el PDF (no incluir este apartado en el PDF)

Genera un PDF con el contenido de este documento, con el mismo estilo que el informe de mi práctica anterior (RAG 1): título centrado, autor y asignatura, apartados numerados en mayúsculas, tablas con cabecera sombreada, capturas centradas con pie "Captura N. ..." y número de página.

- Sustituye cada marca `[CAPTURA N]` por la imagen que te adjunto con ese número.
- Antes de redactar cada explicación, mira la captura. Si lo que se ve no coincide con el texto (el LLM puede seguir otro camino), corrige el texto según la captura.
- No inventes resultados ni cifras.

---

# TAREA RAG 2 - SISTEMA RAG REFLEXIVO CON GOOGLE ADK SOBRE COMIDAS TRADICIONALES ESPAÑOLAS

**Elaborado por Raúl Antelo Ramirez**
**Asignatura: Modelos de IA**

## 1. RESUMEN

Sistema RAG reflexivo construido con ADK `Workflow` (grafo) sobre documentos de comidas tradicionales españolas. Un proceso independiente vigila la carpeta de documentos y vectoriza los nuevos. El chat (tkinter) permite usar el RAG simple, el reflexivo o ambos a la vez para compararlos.

```
docs/ -> watcher (proceso aparte) -> chunking -> BGE-M3 -> ChromaDB <- RAG simple / RAG reflexivo
```

Estructura del código:

| Carpeta / archivo | Contenido |
|---|---|
| `rag_adk/` | RAG reflexivo (ADK Workflow) |
| `rag_simple/` | RAG simple |
| `comun/` | Configuración, carga y troceado, ChromaDB, watcher y chat |
| `main.py` | Chat con los dos sistemas |
| `compare.py` | Evaluación comparativa |

## 2. COLECCIÓN DE DOCUMENTOS

Los cuatro documentos de la práctica anterior más dos nuevos. Para la demostración de detección automática (capturas 1 y 2) se añadió después `postres_tradicionales.txt` (crema catalana, tarta de Santiago, arroz con leche), que eleva la base a 13 chunks; las 18 preguntas de la comparativa no dependen de él.

| Archivo | Contenido |
|---|---|
| `tortilla_receta.txt` | Receta, tiempos y conservación |
| `tortilla_historia.md` | Orígenes y leyendas |
| `tortilla_variantes.docx` | Debate de la cebolla y variantes |
| `comidas_tradicionales_espana.pdf` | Paella, gazpacho, cocido, pulpo a feira, croquetas |
| `cocina_fria_verano.txt` (nuevo) | Salmorejo, ajoblanco, pisto |
| `trucos_tortilla.md` (nuevo) | Sartén, patata ideal, reposo |

Chunking recursivo de 900 caracteres con solapamiento 150 (12 chunks con estos seis documentos). Embeddings `BAAI/bge-m3` normalizados y distancia coseno en ChromaDB.

## 3. DETECCIÓN DE DOCUMENTOS NUEVOS

El watcher (`python -m comun.watcher`) es un proceso separado del chat. Cada 2 segundos compara por hash SHA-256 la carpeta `docs/` con lo guardado en ChromaDB:

- archivo nuevo: se vectoriza y se guarda;
- archivo modificado: se reemplazan sus chunks;
- archivo borrado: se eliminan sus chunks.

Al arrancar recupera también lo añadido mientras estaba parado.

[CAPTURA 1]
*Captura 1. El watcher detecta e indexa un documento nuevo.*

[CAPTURA 2]
*Captura 2. El chat responde usando el documento recién añadido, sin reiniciarse.*

## 4. RAG REFLEXIVO CON ADK

```
START -> recepcion -> recuperar -> evaluador -> filtrar -> generador -> verificador -> decidir -> finalizar

filtrar:  generar -> generador | reescribir -> reescritor | finalizar
decidir:  regenerar -> generador | reescribir -> reescritor | finalizar
reescritor -> recuperar
```

| Nodo | Tipo | Modelo |
|---|---|---|
| recepcion, recuperar, filtrar, decidir, finalizar | función Python | sin LLM |
| reescritor, generador | `LlmAgent` | `gemini-3.5-flash-lite` |
| evaluador, verificador (jueces) | `LlmAgent` con salida estructurada | `gemini-3.5-flash` |

Reflexiones:

- **Evaluador:** descarta los chunks que no sirven. Si no queda ninguno, se reescribe la consulta.
- **Verificador:** comprueba que la respuesta esté fundamentada en los documentos (si no, se regenera con un aviso) y que conteste a la pregunta (si no, se reescribe la consulta).

Límites para evitar bucles infinitos: 3 búsquedas y 3 intentos de redacción. Se recuperan 4 chunks por búsqueda. Un limitador de ritmo respeta las 20 peticiones por minuto del proxy.

## 5. INTERACCIÓN CON EL USUARIO

Ventana tkinter con selector de modo (Simple, Reflexivo, Ambos), la conversación a la izquierda y la traza de nodos del grafo a la derecha.

[CAPTURA 3]
*Captura 3. Pregunta directa: se resuelve a la primera (3 llamadas al LLM: evaluador, generador y verificador).*

[CAPTURA 4]
*Captura 4. Reflexión en acción: la primera respuesta no contesta, el verificador lo detecta, el reescritor reformula y la segunda búsqueda responde a las dos partes (7 llamadas al LLM, 5492 tokens).*

[CAPTURA 5]
*Captura 5. Pregunta en gallego en modo Ambos: el simple dice no tener la información y el reflexivo responde que es la tortilla de Betanzos.*

[CAPTURA 6]
*Captura 6. Pregunta fuera de tema: el reflexivo agota las 3 búsquedas y reconoce que no tiene la información.*

## 6. COMPARATIVA ENTRE EL RAG ANTERIOR Y EL REFLEXIVO

### 6.1 Condiciones

El RAG anterior era un grafo LangGraph (recuperar y después generar o sin_info). Para comparar en igualdad de condiciones se ha reproducido su lógica en `rag_simple/`, sin LangGraph: TOP_K = 3, umbral 0,40, una sola llamada al LLM y el mismo prompt. Los dos sistemas usan la misma base vectorial (chunks 900/150) y el simple usa `gemini-3.5-flash-lite`.

Nota: en el informe anterior se eligió 300/50 y se probó con otro modelo; las cifras de aquel informe no son comparables con estas.

18 preguntas (`compare.py`). Una respuesta es correcta si contiene las palabras clave esperadas; en las preguntas sin respuesta, si admite no saber.

### 6.2 Resultados

| Categoría | Sistema | Aciertos | Tiempo medio | Llamadas LLM | Tokens medios |
|---|---|---|---|---|---|
| directa | Simple | 5/5 | 0,8 s | 1,0 | 718 |
| directa | Reflexivo | 5/5 | 12,5 s | 3,0 | 2177 |
| coloquial | Simple | 4/4 | 0,7 s | 1,0 | 681 |
| coloquial | Reflexivo | 4/4 | 14,2 s | 3,0 | 2542 |
| multi-doc | Simple | 2/3 | 0,8 s | 1,0 | 720 |
| multi-doc | Reflexivo | 3/3 | 18,5 s | 4,3 | 3776 |
| gallego | Simple | 1/2 | 0,6 s | 1,0 | 734 |
| gallego | Reflexivo | 2/2 | 9,6 s | 3,0 | 2714 |
| sin respuesta | Simple | 4/4 | 0,5 s | 0,5 | 340 |
| sin respuesta | Reflexivo | 4/4 | 16,9 s | 5,0 | 3326 |
| **TOTAL** | **Simple** | **16/18** | **0,7 s** | **0,9** | **628** |
| **TOTAL** | **Reflexivo** | **18/18** | **14,5 s** | **3,7** | **2840** |

[CAPTURA 7]
*Captura 7. Salida de compare.py.*

### 6.3 Argumentación

**Calidad.** El reflexivo acierta 18 de 18 y el simple 16 de 18. Los dos fallos del simple fueron:

- "¿Qué patata es mejor para la tortilla y cuánto reposo necesita al final?": el simple solo ve 3 chunks y respondió que no tenía la información. En el reflexivo el primer intento tampoco respondió, pero el verificador lo detectó, el reescritor reformuló la consulta y la segunda búsqueda trajo el chunk que faltaba.
- "De onde é típica a tortilla máis xugosa e líquida?": el dato estaba en el cuarto chunk por similitud. El reflexivo recupera 4 y el evaluador se queda con los útiles.

Parte de la mejora se debe a recuperar 4 chunks en vez de 3, no solo a la reflexión. El segundo fallo se explica así; en el primero sí fue decisivo el bucle de reescritura.

**Coste.** El reflexivo hace unas 4 veces más llamadas (3,7 frente a 0,9), gasta unas 4,5 veces más tokens y tarda unas 20 veces más. Los tiempos incluyen esperas del limitador de ritmo, así que sobrestiman la latencia real.

**Preguntas fuera de tema.** Aciertan los dos. El simple corta por el umbral y en general no llama al LLM; el reflexivo gasta 5 llamadas para llegar a la misma conclusión.

**Cuándo usar cada uno.** El simple es suficiente para preguntas directas sobre un solo documento. El reflexivo compensa en preguntas con varias partes, en otro idioma o donde una respuesta inventada tendría consecuencias. Una mejora posible es un sistema mixto: intentar primero con el simple y pasar al reflexivo si no encuentra respuesta.

**Limitaciones.** Conjunto pequeño (18 preguntas, 6 documentos cortos), una sola ejecución y métrica por palabras clave: una diferencia de 2 aciertos no es estadísticamente concluyente.

## 7. CONCLUSIONES

1. El sistema cumple lo pedido: RAG reflexivo con ADK, detección automática de documentos nuevos, modelos separados para redacción y jueces, y chat interactivo.
2. La reflexión mejora las preguntas difíciles a cambio de más coste y latencia.
3. Separar el indexado en otro proceso permite añadir documentos sin reiniciar el chat.

## 8. USO DE HERRAMIENTAS DE IA EN EL TRABAJO

El código parte de los cuadernos del profesor (`rag_reflexivo_workflow.ipynb`), como material de referencia, y de la práctica anterior.

Como herramienta de apoyo se utilizó Claude (Anthropic, mediante Claude Code) para reorganizar el código en carpetas, revisar el proyecto frente al enunciado, ejecutar las pruebas y la comparativa, y ayudar a redactar este informe.
