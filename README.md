<<<<<<< HEAD

This project is an AI-powered chatbot that answers user questions based strictly on website content using embeddings and LLMs.

 Architecture
1. Website Crawling
2. Text Cleaning
3. Chunking
4. Embedding Generation
5. Vector Storage (ChromaDB)
6. Retrieval + LLM QA
7. Streamlit Interface

Frameworks
- LangChain
- Streamlit
- ChromaDB
- SentenceTransformers

 LLM Used
OpenAI GPT-4o-mini
i have finished my free credits that is way this project my not work with my openai api key but you can past your api key in .streamlit/secrets.toml

Chosen for:
- High accuracy
- Low hallucination
- Fast response

Vector Database
ChromaDB

Reason:
- Lightweight
- Persistent
- Easy local deployment

Embedding Model
all-MiniLM-L6-v2

Fast and efficient semantic embedding.

 Setup

 1. Install
```bash
pip install -r requirements.txt
# befor starting this make a folder in it by the name chroma_db 

## API Key Setup

Create file:

.streamlit/secrets.toml

And add:

OPENAI_API_KEY="your_openai_key_here"
