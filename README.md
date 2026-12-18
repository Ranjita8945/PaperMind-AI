# PaperMind AI – Research Assistant

An AI-powered research assistant that allows users to upload research papers and ask questions about their contents using Retrieval-Augmented Generation (RAG).

## 🚀 Live Demo

**Try PaperMind AI:** [Open Live Application](YOUR_DEPLOYED_FRONTEND_URL)

Explore the application by uploading a research paper and asking questions about its content.


## Features

- Upload and manage PDF research papers.
- Extract text and split documents into chunks.
- Generate semantic embeddings using Sentence Transformers.
- Retrieve relevant information using FAISS and BM25.
- Combine retrieval results using Reciprocal Rank Fusion (RRF).
- Rerank relevant chunks using a CrossEncoder.
- Generate context-aware answers using Groq LLM.
- Display source references, including document names and page numbers.
- Interactive React dashboard.
- Document management and research chat.

## Technology Stack

**Frontend**
- React
- Vite
- JavaScript
- CSS
- Lucide React

**Backend**
- Python
- FastAPI
- Uvicorn
- Pydantic

**RAG and Machine Learning**
- PyMuPDF
- Sentence Transformers
- FAISS
- BM25
- CrossEncoder
- Reciprocal Rank Fusion

**LLM**
- Groq API

**Database**
- SQLite

## Architecture

1. User uploads a research paper in PDF format.
2. PyMuPDF extracts the document text.
3. Extracted text is divided into smaller chunks.
4. Sentence Transformers generates embeddings.
5. FAISS and BM25 retrieve relevant chunks.
6. Reciprocal Rank Fusion combines retrieval results.
7. CrossEncoder reranks the retrieved chunks.
8. Groq generates an answer using the retrieved context.
9. The application displays the answer with source references.

## Project Structure

```text
Research-Paper-Assistant/
│
├── app/
│   ├── backend/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── database.py
│   │   ├── ingest.py
│   │   ├── query.py
│   │   ├── answer_generator.py
│   │   └── schemas.py
│   │
│   └── frontend/
│       └── web/
│           ├── src/
│           ├── package.json
│           └── index.html
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Ranjita8945/PaperMind-AI.git
cd PaperMind-AI
```

### 2. Create a Python virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and add your own Groq API key.

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never commit your `.env` file.

### 5. Start the backend

From the project root:

```bash
uvicorn app.backend.main:app --reload
```

Backend API: `http://127.0.0.1:8000`

API documentation: `http://127.0.0.1:8000/docs`

### 6. Start the frontend

Open another terminal:

```bash
cd app/frontend/web
npm install
npm run dev
```

Open the frontend URL displayed by Vite, usually:

`http://localhost:5173`

## Usage

1. Start the backend and frontend.
2. Open PaperMind AI in your browser.
3. Upload a research paper in PDF format.
4. Navigate to Research Chat.
5. Ask questions about your uploaded papers.
6. Read the generated answers and verify the cited sources.

## Future Improvements

- Improve retrieval evaluation.
- Add support for multiple document formats.
- Add advanced document comparison.
- Improve conversation management.
- Deploy the application online.

## Author

**Ranjita Dandgulkar**

GitHub: [Ranjita8945](https://github.com/Ranjita8945)
