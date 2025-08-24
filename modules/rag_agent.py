import google.generativeai as genai
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings  
import os
from dotenv import load_dotenv

# تحميل القيم من فايل .env
load_dotenv()

# تفعيل Gemini API من env
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def build_vectorstore(chunks):
    """بناء قاعدة بيانات النصوص (FAISS)"""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = FAISS.from_texts(chunks, embedding=embeddings)
    return vectordb

def gemini_answer(question, retriever):
    """توليد إجابة باستخدام Gemini + Retrieval"""
    docs = retriever.get_relevant_documents(question)
    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
    لديك محتوى من محاضرة:
    {context}

    السؤال: {question}

    أعطني إجابة دقيقة مستندة فقط على النص السابق.
    """

    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text
