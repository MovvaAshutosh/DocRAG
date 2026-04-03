import os
import json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = Flask(__name__)
CORS(app)

DOCS_DIR      = "../docs"  # directory for uploaded documents
FAISS_DIR     = "faiss_index"
EMBED_MODEL   = "all-MiniLM-L6-v2"
ALLOWED_EXTENSIONS = {'pdf', 'txt'}

qa_chain = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"}
    )

def load_documents():
    documents = []
    for filename in os.listdir(DOCS_DIR):
        filepath = os.path.join(DOCS_DIR, filename)
        if filename.endswith('.pdf'):
            loader = PyPDFLoader(filepath)
            documents.extend(loader.load())
        elif filename.endswith('.txt'):
            loader = TextLoader(filepath)
            documents.extend(loader.load())
    return documents

def build_qa_chain():
    if not os.path.exists(DOCS_DIR) or not os.listdir(DOCS_DIR):
        print("No documents found in docs directory.")
        return None

    embeddings = get_embeddings()
    documents = load_documents()

    if not documents:
        print("No documents loaded.")
        return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local(FAISS_DIR)

    retriever = vectorstore.as_retriever()

    prompt = PromptTemplate.from_template(
        "Using the following documents, answer the user's question succinctly.\n\nDocuments: {context}\n\nQuestion: {question}"
    )

    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

@app.route('/')
def index():
    try:
        frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../frontend'))
        return send_from_directory(frontend_dir, 'index.html')
    except Exception as e:
        return jsonify({
            "message": "DocRAG API Server Ready",
            "status": "running",
            "endpoints": {
                "/": "This page",
                "/ingest": "Upload documents (POST)",
                "/query": "Ask a question (POST)",
                "/status": "System status (GET)"
            },
            "frontend_error": str(e)
        }), 200

@app.route('/ingest', methods=['POST'])
def ingest():
    global qa_chain
    if 'files' not in request.files:
        return jsonify({"error": "No files part"}), 400

    files = request.files.getlist('files')
    if not files or files[0].filename == '':
        return jsonify({"error": "No selected files"}), 400

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(DOCS_DIR, filename)
            file.save(filepath)

    qa_chain = build_qa_chain()
    return jsonify({"message": "Documents ingested successfully"}), 200

@app.route('/query', methods=['POST'])
def query():
    global qa_chain
    if qa_chain is None:
        qa_chain = build_qa_chain()
        if qa_chain is None:
            return jsonify({"error": "No documents available"}), 400

    data = request.get_json()
    question = data.get('question')
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        answer = qa_chain.invoke(question)
        return jsonify({"answer": answer}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/status', methods=['GET'])
def status():
    docs_count = len(os.listdir(DOCS_DIR)) if os.path.exists(DOCS_DIR) else 0
    return jsonify({"documents": docs_count, "ready": qa_chain is not None}), 200

if __name__ == '__main__':
    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(FAISS_DIR, exist_ok=True)

    qa_chain = build_qa_chain()

    app.run(debug=True, port=5001)