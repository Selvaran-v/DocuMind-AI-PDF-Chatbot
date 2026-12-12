# Chat with your PDFs

A Streamlit application for uploading PDFs, searching their contents with
vector embeddings, and asking questions in a chatbot interface. By default,
the app uses Ollama to embed documents and answer questions locally. An OpenAI
provider is also available in the sidebar.

## Requirements

- Python 3.10 or newer
- Ollama for local AI, with `nomic-embed-text` and `llama3.1:8b` models
- Or an OpenAI API key if you select the OpenAI provider

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.1:8b
streamlit run app.py
```

Select **Local (Ollama)** in the app sidebar to use local models without an API
key. Ollama must be running on this computer. To use OpenAI instead, select
**OpenAI** in the sidebar and enter your API key there; alternatively set the
`OPENAI_API_KEY` environment variable before launching the app.

## Use

1. Upload one or more text-based PDF documents.
2. Select **Process documents** and wait for indexing to complete.
3. Ask a question in the chat input. Responses are based on retrieved PDF
   excerpts and include source filenames.

Scanned/image-only PDFs require OCR before they can be used. Local inference
may be slower than a hosted service and uses your computer's resources. The
vector collection is kept in memory and is cleared when the app process stops
or when you replace the indexed documents.

## Run tests

```powershell
python -m unittest discover -s tests
```
