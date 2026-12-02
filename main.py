"""Chat del RAG.   python main.py          -> ventana tkinter
                   python main.py --cli    -> bucle de input() en terminal
(El indexado lo hace el proceso aparte:  python -m rag.watcher)"""
import argparse
import logging

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true", help="usar la terminal en vez de tkinter")
    args = ap.parse_args()
    for n in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "google_genai", "google.adk"):
        logging.getLogger(n).setLevel(logging.ERROR)
    from rag import chat_ui
    chat_ui.run_cli() if args.cli else chat_ui.run_gui()
