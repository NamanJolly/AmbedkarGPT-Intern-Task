# main.py
"""
AmbedkarGPT-Intern-Task
A simple CLI RAG: loads speech.txt -> chunk -> embeddings -> Chroma -> Ollama (Mistral-7B)
Run: python main.py --index   (to build index)
     python main.py --chat    (to ask questions interactively)
"""

import argparse
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

import os

# config
PERSIST_DIR = "chroma_db"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SPEECH_FILE = "speech.txt"
QA_PROMPT = """You are a helpful assistant answering questions about a speech transcript.
Use only the supplied context to respond. If the context is insufficient, say you do not know.

Context:
{context}

Question: {question}
Answer:"""


def build_index():
    print("Loading speech.txt ...")
    loader = TextLoader(SPEECH_FILE, encoding="utf-8")
    docs = loader.load()

    print("Splitting into chunks...")
    splitter = CharacterTextSplitter(chunk_size=700, chunk_overlap=150)
    docs = splitter.split_documents(docs)

    print(f"Creating embeddings ({EMBED_MODEL_NAME}) ...")
    embed = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)

    print("Creating/Populating Chroma vectorstore ...")
    vectordb = Chroma.from_documents(documents=docs, embedding=embed, persist_directory=PERSIST_DIR)
    vectordb.persist()
    print("Index built and persisted to:", PERSIST_DIR)

def chat_loop():
    print("Loading vectorstore and LLM ...")
    embed = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=embed)

    # Ollama configuration: uses local Ollama engine 'mistral' by default
    # LangChain's Ollama wrapper will call Ollama locally (no keys)
    llm = Ollama(model="mistral", verbose=False, temperature=0.0)  # temperature 0 for deterministic answers

    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    print("Ready. Ask questions about the speech. Type 'exit' to quit.")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        retrieved_docs = retriever.invoke(q) or []
        prompt = QA_PROMPT.format(context=_format_docs(retrieved_docs), question=q)
        answer = llm.invoke(prompt).strip()
        print("\nAnswer:\n", answer)
        if retrieved_docs:
            print("\nRetrieved chunks (short preview):")
            for i, d in enumerate(retrieved_docs, 1):
                txt = d.page_content.strip()
                print(f"[{i}] {txt[:200].replace('\\n',' ')}...")

def _format_docs(docs):
    if not docs:
        return "No relevant context available."
    return "\n\n".join(d.page_content.strip() for d in docs if d.page_content.strip())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true", help="Build the embeddings index")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat")
    args = parser.parse_args()

    if not (args.index or args.chat):
        parser.print_help()
        raise SystemExit(1)

    if args.index:
        build_index()

    if args.chat:
        chat_loop()
