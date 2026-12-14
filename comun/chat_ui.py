"""Chat interactivo: ventana tkinter (por defecto) o bucle de input() en terminal (--cli)."""
import argparse
import logging
import queue
import threading
import tkinter as tk
from tkinter import ttk

from . import config
from .resultado import Resultado

MODOS = {"Simple": ["simple"], "Reflexivo": ["reflexivo"], "Ambos (comparar)": ["simple", "reflexivo"]}


TODOS = ("simple", "reflexivo")


def modos(claves) -> dict:
    """Modos de MODOS que se pueden usar con los sistemas cargados."""
    return {m: cs for m, cs in MODOS.items() if set(cs) <= set(claves)}


def cargar_sistemas(claves=TODOS) -> dict:
    # Importación perezosa: el RAG simple no necesita cargar ADK
    sistemas = {}
    if "simple" in claves:
        from rag_simple.rag import RagSimple
        sistemas["simple"] = RagSimple()
    if "reflexivo" in claves:
        from rag_adk.rag import RagReflexivo
        sistemas["reflexivo"] = RagReflexivo()
    return sistemas


def lanzar(claves=TODOS):
    """Punto de entrada común: lee --cli y abre el chat con los sistemas indicados."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true", help="usar la terminal en vez de tkinter")
    args = ap.parse_args()
    for n in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "google_genai", "google.adk"):
        logging.getLogger(n).setLevel(logging.ERROR)
    run_cli(claves) if args.cli else run_gui(claves)


def formatear(r: Resultado) -> str:
    fuentes = f"\n   Fuentes: {', '.join(r.fuentes)}" if r.fuentes else ""
    return (f"[{r.sistema}] {r.respuesta}{fuentes}\n"
            f"   ⏱ {r.segundos:.1f}s · {r.llamadas_llm} llamadas LLM · {r.tokens} tokens")


# ------------------------------------------------------------------ terminal
def run_cli(claves=TODOS):
    print("Cargando modelos…")
    sistemas = cargar_sistemas(claves)
    disponibles = modos(claves)
    modo = "Reflexivo" if "reflexivo" in claves else "Simple"
    comandos = {"/" + m.split()[0].lower(): m for m in disponibles} if len(disponibles) > 1 else {}
    print("Escribe tu pregunta. Comandos:", "  ".join([*comandos, "/salir"]))
    while True:
        try:
            q = input(f"\n[{modo}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/salir", "/exit"):
            break
        if q in comandos:
            modo = comandos[q]
            print(f"Modo: {modo}")
            continue
        for clave in MODOS[modo]:
            try:
                r = sistemas[clave].preguntar(q, on_evento=lambda t: print("   ·", t)) \
                    if clave == "reflexivo" else sistemas[clave].preguntar(q)
                print(formatear(r))
            except Exception as e:
                print(f"[{clave}] Error: {e}")


# ------------------------------------------------------------------ tkinter
class ChatApp:
    def __init__(self, root: tk.Tk, claves=TODOS):
        self.root = root
        self.claves = claves
        root.title("RAG reflexivo (ADK) · tortilla y comidas tradicionales")
        root.geometry("1100x680")
        self.cola: queue.Queue = queue.Queue()
        self.sistemas = None
        self.ocupado = True

        sup = ttk.Frame(root, padding=6)
        sup.pack(fill="x")
        ttk.Label(sup, text="Modo:").pack(side="left")
        self.modo = tk.StringVar(value="Reflexivo" if "reflexivo" in claves else "Simple")
        for m in modos(claves):
            ttk.Radiobutton(sup, text=m, value=m, variable=self.modo).pack(side="left", padx=6)
        self.estado = ttk.Label(sup, text="Cargando modelos…")
        self.estado.pack(side="right")

        panel = ttk.PanedWindow(root, orient="horizontal")
        panel.pack(fill="both", expand=True, padx=6)
        izq, der = ttk.Frame(panel), ttk.Frame(panel)
        panel.add(izq, weight=3)
        panel.add(der, weight=2)

        ttk.Label(izq, text="Conversación").pack(anchor="w")
        self.chat = tk.Text(izq, wrap="word", state="disabled", font=("TkDefaultFont", 11))
        self.chat.pack(fill="both", expand=True)
        self.chat.tag_config("yo", foreground="#0b5394", font=("TkDefaultFont", 11, "bold"))
        self.chat.tag_config("bot", foreground="#222222")
        self.chat.tag_config("meta", foreground="#777777")
        self.chat.tag_config("err", foreground="#b00020")

        ttk.Label(der, text="Traza del RAG reflexivo (nodos del grafo)").pack(anchor="w")
        self.traza = tk.Text(der, wrap="word", state="disabled", font=("TkFixedFont", 10), bg="#f6f6f6")
        self.traza.pack(fill="both", expand=True)

        inf = ttk.Frame(root, padding=6)
        inf.pack(fill="x")
        self.entrada = ttk.Entry(inf, font=("TkDefaultFont", 12))
        self.entrada.pack(side="left", fill="x", expand=True)
        self.entrada.bind("<Return>", lambda e: self.enviar())
        self.boton = ttk.Button(inf, text="Preguntar", command=self.enviar, state="disabled")
        self.boton.pack(side="left", padx=(6, 0))

        threading.Thread(target=self._cargar, daemon=True).start()
        self.root.after(100, self._procesar_cola)

    def _escribir(self, widget, texto, tag=None):
        widget.config(state="normal")
        widget.insert("end", texto + "\n", tag)
        widget.see("end")
        widget.config(state="disabled")

    def _cargar(self):
        try:
            self.sistemas = cargar_sistemas(self.claves)
            self.cola.put(("listo", None))
        except Exception as e:
            self.cola.put(("error", f"No se pudieron cargar los modelos: {e}"))

    def enviar(self):
        q = self.entrada.get().strip()
        if not q or self.ocupado:
            return
        self.entrada.delete(0, "end")
        self.ocupado = True
        self.boton.config(state="disabled")
        self.estado.config(text="Pensando…")
        self._escribir(self.chat, f"Tú: {q}", "yo")
        self.traza.config(state="normal"); self.traza.delete("1.0", "end"); self.traza.config(state="disabled")
        threading.Thread(target=self._responder, args=(q, MODOS[self.modo.get()]), daemon=True).start()

    def _responder(self, q, claves):
        for clave in claves:
            try:
                if clave == "reflexivo":
                    r = self.sistemas[clave].preguntar(q, on_evento=lambda t: self.cola.put(("traza", t)))
                else:
                    r = self.sistemas[clave].preguntar(q)
                self.cola.put(("resultado", r))
            except Exception as e:
                self.cola.put(("error", f"[{clave}] {e}"))
        self.cola.put(("fin", None))

    def _procesar_cola(self):
        try:
            while True:
                tipo, dato = self.cola.get_nowait()
                if tipo == "listo":
                    self.ocupado = False
                    self.boton.config(state="normal")
                    self.estado.config(text="Listo")
                    self.entrada.focus()
                elif tipo == "traza":
                    self._escribir(self.traza, dato)
                elif tipo == "resultado":
                    self._escribir(self.chat, formatear(dato), "bot")
                    self._escribir(self.chat, "", None)
                elif tipo == "error":
                    self._escribir(self.chat, f"⚠ {dato}", "err")
                    if self.sistemas is None:
                        self.estado.config(text="Error")
                elif tipo == "fin":
                    self.ocupado = False
                    self.boton.config(state="normal")
                    self.estado.config(text="Listo")
        except queue.Empty:
            pass
        self.root.after(100, self._procesar_cola)


def run_gui(claves=TODOS):
    root = tk.Tk()
    ChatApp(root, claves)
    root.mainloop()
