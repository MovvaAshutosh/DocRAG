# DocRAG - Document Search & Q&A System

A retrieval-augmented generation (RAG) system that searches across multiple documents (PDF/text) and provides synthesized answers using LLM.

## Features

- **Document Ingestion**: Upload multiple PDF and text documents
- **Intelligent Search**: Uses embeddings and vector search for relevant content retrieval
- **LLM Synthesis**: Groq-powered answer generation from retrieved documents
- **Web Interface**: Simple frontend for document upload and querying
- **API Backend**: RESTful API for integration

## Tech Stack

- **Backend**: Python Flask
- **RAG Framework**: LangChain
- **Vector Store**: FAISS
- **Embeddings**: HuggingFace Sentence Transformers
- **LLM**: Groq (Llama 3)
- **Frontend**: HTML/JavaScript

## Setup

1. **Clone/Navigate to the project**:
   ```bash
   cd DocRAG
   ```

2. **Install Dependencies**:
   ```bash
   cd backend
   python -m venv venv
   venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```

3. **Configure API Key**:
   - Get a Groq API key from https://groq.com
   - Copy `backend/.env.example` to `backend/.env`
   - Edit `backend/.env` and replace `your_groq_api_key_here` with your actual API key

4. **Run the Backend**:
   ```bash
   python server.py
   ```
   Server starts at http://127.0.0.1:5001

5. **Open Frontend**:
   - Open `frontend/index.html` in your browser
   - Or serve it with a local server

## Usage

1. **Upload Documents**: Use the upload form to add PDF/txt files
2. **Ask Questions**: Enter queries in the question field
3. **Get Answers**: Receive synthesized answers based on document content

## API Endpoints

- `POST /ingest` - Upload documents (multipart/form-data)
- `POST /query` - Ask questions (JSON: {"question": "your question"})
- `GET /status` - Check system status

## Project Structure

```
DocRAG/
├── backend/
│   ├── server.py          # Flask API server
│   ├── requirements.txt   # Python dependencies
│   ├── .env              # API keys
│   └── faiss_index/      # Vector store (generated)
├── frontend/
│   └── index.html        # Web interface
└── docs/                 # Document storage
```

## Evaluation Criteria

- **Retrieval Accuracy**: Relevant document chunks retrieved
- **Synthesis Quality**: Coherent, accurate answers
- **Code Structure**: Clean, modular code
- **LLM Integration**: Effective prompt engineering and API usage

## Demo

[Add demo video link here]

## License

MIT License