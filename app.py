import streamlit as st
from modules.downloader import download_audio
from modules.transcriber import transcribe_audio
from modules.text_utils import chunk_text
from modules.rag_agent import build_vectorstore, gemini_answer, genai

# ================== Page Config ==================
st.set_page_config(
    page_title="🎓 Lecture Summarizer & Q&A Bot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================== Sidebar ==================
st.sidebar.header("إعدادات الملخص")
summary_detail = st.sidebar.radio(
    "اختر مستوى التفاصيل للملخص:",
    ["موجز", "متوسط", "مفصل"]
)

# ================== Title ==================
st.markdown("<h1 style='text-align:center; color:#4B0082;'>🎓 Lecture Summarizer & Q&A Bot</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>أدخل رابط الفيديو للحصول على نص المحاضرة، ملخص، وإمكانية طرح الأسئلة.</p>", unsafe_allow_html=True)

# ================== Video URL Input ==================
url = st.text_input("أدخل رابط الفيديو (YouTube):")

if st.button("معالجة الفيديو") and url:
    # -------- Download Audio --------
    with st.spinner(" جاري تحميل الصوت..."):
        audio_path = download_audio(url)
        st.success(f" تم تحميل الصوت: {audio_path.split('/')[-1]}")

    # -------- Transcribe Audio --------
    with st.spinner(" جاري تحويل الصوت إلى نص..."):
        text = transcribe_audio(audio_path)
        st.session_state.text = text

    # -------- Build RAG Agent --------
    with st.spinner(" تجهيز RAG Agent..."):
        chunks = chunk_text(text)
        vectordb = build_vectorstore(chunks)
        retriever = vectordb.as_retriever()
        st.session_state.retriever = retriever
        st.success(" تم تجهيز قاعدة البيانات للبحث")

    # -------- Generate Summary --------
    with st.spinner(" توليد ملخص باستخدام Gemini"):
        model = genai.GenerativeModel("gemini-1.5-flash")
        max_summary_chars = len(text)
        prompt = (
            f"لخص النص التالي بدقة مع الحفاظ على طول التفاصيل بما يتناسب مع طول المحاضرة:\n\n"
            f"{text[:max_summary_chars]}"
        )
        summary = model.generate_content(prompt)

    # -------- Layout: Columns for Text and Summary --------
    col1, col2 = st.columns(2)

    # Left Column: Full Transcript
    with col1:
        st.markdown("<div style='background-color:#F0F8FF; padding:15px; border-radius:10px;'>", unsafe_allow_html=True)
        st.subheader(" النص المستخرج بالكامل")
        st.write(text)
        st.markdown("</div>", unsafe_allow_html=True)

    # Right Column: Summary
    with col2:
        st.markdown("<div style='background-color:#FFFACD; padding:15px; border-radius:10px;'>", unsafe_allow_html=True)
        st.subheader(" ملخص المحاضرة")
        st.write(summary.text)
        st.markdown("</div>", unsafe_allow_html=True)

    st.success(" تم تجهيز النظام. يمكنك الآن طرح أسئلتك.")

# ================== Q&A Section ==================
if "retriever" in st.session_state:
    st.markdown("---")
    st.subheader(" اسأل عن المحاضرة")
    query = st.text_input("اكتب سؤالك هنا:")
    if st.button("إجابة"):
        if query.strip():
            with st.spinner(" جاري توليد الإجابة..."):
                result = gemini_answer(query, st.session_state.retriever)
                st.markdown("<div style='background-color:#E6E6FA; padding:15px; border-radius:10px;'>", unsafe_allow_html=True)
                st.subheader(" الإجابة:")
                st.write(result)
                st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.warning(" الرجاء كتابة السؤال أولاً.")
