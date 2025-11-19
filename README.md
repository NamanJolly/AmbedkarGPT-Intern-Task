AmbedkarGPT-Intern-Task is a CLI retrieval-augmented generation helper that indexes a speech transcript into Chroma using MiniLM embeddings and answers questions via a local Ollama-served Mistral model, enabling quick, offline exploration of the content.

## Prerequisites
- Python 3.8+
- Ollama installed locally and `ollama pull mistral` executed

Install dependencies:  
`pip install -r requirements.txt`

## How to Run
1. Build the index: `python main.py --index`
2. Start chatting: `python main.py --chat`

## Troubleshooting
- Ollama not reachable: ensure the Ollama daemon is running and `ollama pull mistral` has completed successfully.
- Chroma import errors: verify that `chromadb` and a compatible `langchain` version are installed.

No API keys are required for this project.

Keep [`speech.txt`](speech.txt) in the same directory as `main.py` so it can be loaded when building the index.
