import os
import requests
import streamlit as st
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain.memory.buffer import ConversationBufferMemory


# =========================
# CONFIG
# =========================

PERSIST_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY", "")


# =========================
# WEBSITE CRAWLER
# =========================

def clean_html(html):

    soup = BeautifulSoup(html, "html.parser")

    # Remove scripts/styles
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # Try to get main content (Wikipedia, blogs, docs)
    main = soup.find("main")

    if not main:
        main = soup.find("div", id="mw-content-text")

    if not main:
        main = soup.body

    text = main.get_text(separator=" ", strip=True)

    # Normalize spaces
    text = " ".join(text.split())

    return text


def get_internal_links(base_url, soup):

    links = set()

    base_domain = urlparse(base_url).netloc

    for tag in soup.find_all("a", href=True):

        href = urljoin(base_url, tag["href"])

        parsed = urlparse(href)

        if parsed.netloc == base_domain:
            links.add(href.split("#")[0])

    return links


def crawl_website(url, max_pages=5):

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }

    visited = set()
    to_visit = [url]

    documents = []

    print("Starting crawl:", url)

    while to_visit and len(visited) < max_pages:

        current = to_visit.pop(0)

        if current in visited:
            continue

        try:
            r = requests.get(current, headers=headers, timeout=15)

            if r.status_code != 200:
                continue

            soup = BeautifulSoup(r.text, "html.parser")

            title = soup.title.string if soup.title else ""

            text = clean_html(r.text)

            print("Collected page:", current, "Length:", len(text))

            if len(text) > 200:

                documents.append({
                    "text": text,
                    "url": current,
                    "title": title
                })

            # Get internal links
            base_domain = urlparse(url).netloc

            for link in soup.find_all("a", href=True):

                href = urljoin(url, link["href"])

                parsed = urlparse(href)

                if parsed.netloc == base_domain:
                    clean_link = href.split("#")[0]

                    if clean_link not in visited:
                        to_visit.append(clean_link)

            visited.add(current)

        except Exception as e:

            print("Error:", e)
            continue

    print("Total pages collected:", len(documents))

    return documents



# =========================
# VECTOR STORE
# =========================

def build_vectorstore(docs):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = []

    for doc in docs:

        splits = splitter.split_text(doc["text"])

        for s in splits:

            chunks.append({
                "page_content": s,
                "metadata": {
                    "source": doc["url"],
                    "title": doc["title"]
                }
            })

    texts = [c["page_content"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vectordb = Chroma.from_texts(
        texts,
        embeddings,
        metadatas=metadatas,
        persist_directory=PERSIST_DIR
    )

    vectordb.persist()

    return vectordb


def load_vectorstore():

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )


# =========================
# QA SYSTEM
# =========================

def create_qa_chain(vectordb):

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectordb.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True
    )

    return qa_chain


# =========================
# STREAMLIT UI
# =========================

st.set_page_config(page_title="Website Chatbot", layout="wide")

st.title("🌐 Website-Based AI Chatbot")


if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None


if "indexed" not in st.session_state:
    st.session_state.indexed = False


# =========================
# URL INPUT
# =========================

st.subheader("1️⃣ Enter Website URL")

url = st.text_input("Website URL")


if st.button("Index Website"):

    if not url.startswith("http"):

        st.error("Invalid URL")

    else:

        with st.spinner("Crawling website..."):

            docs = crawl_website(url)

            if len(docs) == 0:

                st.error("No usable content found.")

            else:

                vectordb = build_vectorstore(docs)

                qa_chain = create_qa_chain(vectordb)

                st.session_state.qa_chain = qa_chain
                st.session_state.indexed = True

                st.success("Website indexed successfully!")


# =========================
# CHAT INTERFACE
# =========================

if st.session_state.indexed:

    st.subheader("2️⃣ Ask Questions")

    user_query = st.text_input("Ask your question")

    if st.button("Ask"):

        if user_query.strip() == "":
            st.warning("Please enter a question.")

        else:

            with st.spinner("Thinking..."):

                result = st.session_state.qa_chain.invoke({
                    "question": user_query
                })

                answer = result["answer"]
                sources = result["source_documents"]

                # No source = Not available
                if len(sources) == 0:

                    answer = "The answer is not available on the provided website."

                st.markdown("### 🤖 Answer")
                st.write(answer)

                with st.expander("Sources"):

                    for s in sources:
                        st.write(s.metadata["source"])
