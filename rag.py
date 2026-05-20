import os
import tempfile
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid

load_dotenv()

embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.3
)

qdrant_client = None
stored_chunks = []
chat_history = []

def process_pdf(file_bytes: bytes, filename: str) -> int:
    global qdrant_client, stored_chunks, chat_history

    chat_history = []
    stored_chunks = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    stored_chunks = chunks

    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)

    qdrant_client = QdrantClient(":memory:")
    qdrant_client.create_collection(
        collection_name="documents",
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE)
    )

    points = [
        PointStruct(id=i, vector=vectors[i], payload={"index": i})
        for i in range(len(vectors))
    ]
    qdrant_client.upsert(collection_name="documents", points=points)

    os.unlink(tmp_path)
    return len(chunks)

def ask_question(question: str) -> dict:
    global chat_history

    if qdrant_client is None:
        return {"answer": "Сначала загрузите PDF документ.", "sources": []}

    query_vector = embeddings.embed_query(question)
    results = qdrant_client.query_points(
        collection_name="documents",
        query=query_vector,
        limit=3
    )

    top_chunks = [stored_chunks[r.id] for r in results.points]
    context = "\n\n".join([chunk.page_content for chunk in top_chunks])

    history_text = ""
    for msg in chat_history[-6:]:
        role = "Пользователь" if msg["role"] == "user" else "Ассистент"
        history_text += f"{role}: {msg['content']}\n"

    messages = [
        SystemMessage(content=f"""Ты помощник который отвечает на вопросы по документу.
Используй только информацию из контекста ниже.
Если ответа нет в контексте — скажи об этом честно.

Контекст из документа:
{context}"""),
        HumanMessage(content=f"{history_text}Пользователь: {question}")
    ]

    response = llm.invoke(messages)
    answer = response.content

    chat_history.append({"role": "user", "content": question})
    chat_history.append({"role": "assistant", "content": answer})

    sources = []
    for chunk in top_chunks:
        page = chunk.metadata.get("page", 0) + 1
        snippet = chunk.page_content[:150].strip()
        sources.append({"page": page, "snippet": snippet})

    return {"answer": answer, "sources": sources}