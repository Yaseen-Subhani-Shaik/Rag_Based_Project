# Website Assistant using RAG

A Streamlit application that lets you provide web-page URLs and ask questions about their content. The app loads the pages, splits their text into chunks, stores embeddings in ChromaDB, and uses Groq to generate an answer grounded in the retrieved content.

## Features

- Process up to three web-page URLs at a time
- Create embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Store and retrieve page content with ChromaDB
- Ask questions through a simple Streamlit interface
- Generate answers with Groq's `openai/gpt-oss-120b` model

## Prerequisites

- Python 3.10 or newer
- A [Groq API key](https://console.groq.com/keys)
- Internet access, so the app can load websites and download the embedding model on first use

## Setup

1. Clone the repository and open the project directory.

   ```bash
   git clone https://github.com/Yaseen-Subhani-Shaik/Rag_Based_Project.git
   cd Rag_Based_Project
   ```

2. Create and activate a virtual environment.

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux
   source .venv/bin/activate
   ```

3. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root and add your Groq API key.

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

   Keep this file private. It is intentionally ignored by Git.

## Run the app

```bash
streamlit run main.py
```

Streamlit will display a local URL, usually `http://localhost:8501`, in the terminal. Open it in your browser.

## How to use it

1. Paste one to three website URLs into the sidebar.
2. Select **Process URLs** and wait for the loading, chunking, and storage messages to finish.
3. Enter a question about the processed pages.
4. Read the generated answer.

The vector database is created locally. To start with a fresh knowledge base, stop the app and delete the generated vector-store folder, then process new URLs.

## Project structure

```text
main.py             Streamlit user interface
rag.py              URL processing, retrieval, and answer generation
requirements.txt    Python dependencies
resources/          Local runtime data, including the vector store
```

## Notes

- Answers are limited to the content retrieved from the processed pages.
- Some websites may block automated requests or require JavaScript rendering, so their content may not load successfully.
- The first run can take longer while the embedding model is downloaded.
