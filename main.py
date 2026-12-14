"""Chat con los dos RAG (permite compararlos).   python main.py [--cli]
Por separado:  python -m rag_simple [--cli]   ·   python -m rag_adk [--cli]
(El indexado lo hace el proceso aparte:  python -m comun.watcher)"""
from comun import chat_ui

if __name__ == "__main__":
    chat_ui.lanzar()
