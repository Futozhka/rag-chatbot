# RAG Chatbot

Чатбот для вопросов по PDF документам на основе RAG (Retrieval-Augmented Generation).

## Что умеет
- Загрузка PDF документов
- Ответы на вопросы по содержимому документа
- Указание источников (номер страницы) для каждого ответа
- Память диалога в рамках сессии

## Стек
- Python 3.12
- FastAPI
- LangChain
- OpenAI API (gpt-4o-mini + embeddings)
- Qdrant (in-memory vector store)
- pypdf

## Запуск

1. Клонируй репозиторий
2. Создай `.env`:
OPENAI_API_KEY=твой_ключ
3. Установи зависимости:
```bash
   pip install -r requirements.txt
```
4. Запусти:
```bash
   uvicorn main:app --reload
```
5. Открой `http://127.0.0.1:8000`

## Архитектура

PDF → PyPDF loader → chunking → OpenAI embeddings → Qdrant vector store
                                                              ↓
Browser ← FastAPI ← LLM answer + sources ← similarity search ← query