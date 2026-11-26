
import os
import re
import streamlit as st
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from dotenv import load_dotenv

load_dotenv()

# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

# -------------------- CONFIG --------------------

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL = "gemini-3.8-flash"

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]

client = genai.Client(api_key=API_KEY) if API_KEY else None

# -------------------- STYLE --------------------

st.markdown("""
<style>
.stApp {
    background-color: #f7f8fc;
    color: #1f2937;
}

h1, h2, h3 {
    color: #5b2c83 !important;
}

.stButton button {
    background-color: #6c3483;
    color: white;
    border-radius: 10px;
    border: none;
}

.stButton button:hover {
    background-color: #51216c;
    color: white;
}

.stTextInput input,
.stTextArea textarea {
    background-color: white !important;
    color: #202020 !important;
}

div[data-testid="stChatInput"] textarea {
    color: #202020 !important;
}

div[data-testid="stChatInput"] {
    background-color: white !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------- FUNCTIONS --------------------

def extract_pdf_text(pdf_files):
    pages = []

    for file in pdf_files:
        reader = PdfReader(file)

        for page in reader.pages:
            text = page.extract_text() or ""

            if text.strip():
                pages.append(text)

    return "\n".join(pages)


def split_chunks(text, chunk_size=700, overlap=120):
    words = text.split()
    chunks = []

    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    return chunks


def retrieve_chunks(question, chunks, vectorizer, matrix, top_k=4):
    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(question_vector, matrix)[0]

    indices = np.argsort(scores)[::-1][:top_k]

    return [
        chunks[i]
        for i in indices
        if scores[i] > 0
    ]


# -------------------- GEMINI FALLBACK ENGINE --------------------

def generate_response(prompt, system_instruction=""):

    if not client:
        return "Please configure GEMINI_API_KEY in your .env file."

    models_to_try = list(dict.fromkeys(FALLBACK_MODELS))

    last_error = None

    for model_name in models_to_try:

        try:

            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "system_instruction": system_instruction,
                    "temperature": 0.4,
                    "max_output_tokens": 2048,
                },
            )

            if response and response.text:
                return response.text

            last_error = f"{model_name} returned an empty response."

        except Exception as e:

            last_error = str(e)

            error_upper = last_error.upper()

            temporary_errors = [
                "503",
                "UNAVAILABLE",
                "404",
                "NOT_FOUND",
                "429",
                "RESOURCE_EXHAUSTED",
                "500",
                "INTERNAL",
                "502",
                "504",
                "TIMEOUT",
            ]

            if any(code in error_upper for code in temporary_errors):
                continue

            return f"AI request failed: {last_error}"

    return (
        "Gemini AI is temporarily unavailable. "
        "All fallback models failed. Please try again shortly.\n\n"
        "Last error: " + str(last_error)
    )


# -------------------- DOCUMENT Q&A --------------------

def document_answer(question, chunks, vectorizer, matrix):

    relevant = retrieve_chunks(
        question,
        chunks,
        vectorizer,
        matrix
    )

    if not relevant:
        context = "No relevant document passages were retrieved."
    else:
        context = "\n\n".join(relevant)

    prompt = f"""
DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

Answer using the document context as your primary source.

If the document does not contain the answer, clearly say so.

Explain in clear, simple language.
"""

    return generate_response(
        prompt,
        "You are DocuMind AI, a document-grounded assistant. "
        "Do not invent facts or claim information is in the document if it is not."
    )


# -------------------- SUMMARIZER --------------------

def summarize_document(text):

    return generate_response(
        "Create a well-organized summary of this document. "
        "Include main ideas, important concepts, key terms and conclusions. "
        "Use clear headings and bullet points.\n\n"
        + text[:45000],

        "You are an expert study assistant who creates clear and accurate summaries."
    )


# -------------------- NOTES GENERATOR --------------------

def generate_notes(text):

    return generate_response(
        "Convert this document into detailed student study notes. "
        "Use headings, bullet points, definitions, examples and important takeaways. "
        "Make the notes easy to understand and useful for exam preparation.\n\n"
        + text[:35000],

        "You are an academic note-making assistant."
    )


# -------------------- QUIZ GENERATOR --------------------

def generate_quiz(text):

    return generate_response(
        "Create 10 multiple-choice quiz questions from the following document. "
        "Each question must have four options, the correct answer, "
        "and a short explanation for the correct answer. "
        "Clearly number all questions.\n\n"
        + text[:35000],

        "You are an educational quiz generator. "
        "Generate questions based on the provided content."
    )


# -------------------- AI TASK ROUTER --------------------

def route_task(question):

    q = question.lower()

    if any(word in q for word in [
        "quiz",
        "mcq",
        "test me",
        "questions for practice"
    ]):
        return "quiz"

    if any(word in q for word in [
        "summarize",
        "summary",
        "shorten",
        "overview"
    ]):
        return "summary"

    if any(word in q for word in [
        "notes",
        "study notes",
        "revision"
    ]):
        return "notes"

    return "chat"


# -------------------- HEADER --------------------

st.title("📚 DocuMind AI")

st.markdown("### Intelligent Document & Study Assistant")

st.markdown(
    "Upload documents, ask questions, generate notes and quizzes, "
    "and explore your PDFs with Generative AI."
)

st.caption(
    "Powered by Gemini API | RAG | TF-IDF Retrieval | AI Task Router"
)

if not API_KEY:
    st.warning(
        "Add GEMINI_API_KEY to your .env file before using AI features."
    )


# -------------------- SIDEBAR --------------------

with st.sidebar:

    st.title("🧠 DocuMind AI")

    st.markdown("---")

    st.markdown("### Features")

    st.markdown("""
    - 📄 PDF Upload
    - 🔍 Document Q&A
    - 📝 AI Summarizer
    - 📒 Study Notes
    - 🎯 Quiz Generator
    - 🤖 AI Task Router
    - 🔄 Automatic Model Fallback
    """)

    st.markdown("---")

    st.markdown("### Technology")

    st.markdown("""
    - Gemini API
    - Retrieval-Augmented Generation
    - TF-IDF
    - Scikit-learn
    - Python
    - Streamlit
    """)

    st.markdown("---")

    st.caption("GenAI Capstone Project")


# -------------------- PDF UPLOAD --------------------

uploaded_files = st.file_uploader(
    "Upload one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    if st.button("📥 Process Documents", use_container_width=True):

        with st.spinner("Reading and indexing your documents..."):

            try:

                extracted_text = extract_pdf_text(uploaded_files)

                chunks = split_chunks(extracted_text)

                if not chunks:

                    st.error("No readable text was found in the PDF.")

                else:

                    vectorizer = TfidfVectorizer(
                        stop_words="english"
                    )

                    matrix = vectorizer.fit_transform(chunks)

                    st.session_state["doc_text"] = extracted_text

                    st.session_state["chunks"] = chunks

                    st.session_state["vectorizer"] = vectorizer

                    st.session_state["matrix"] = matrix

                    st.session_state["doc_ready"] = True

                    st.session_state["doc_names"] = [
                        file.name for file in uploaded_files
                    ]

                    st.session_state["messages"] = []

                    st.success("Documents processed successfully!")

            except Exception as e:

                st.error(f"Processing failed: {e}")


# -------------------- DOCUMENT STATUS --------------------

if st.session_state.get("doc_ready", False):

    st.success("✅ Document knowledge base is ready!")

    st.write(
        "Uploaded:",
        ", ".join(st.session_state.get("doc_names", []))
    )

    st.write(
        f"Indexed text chunks: {len(st.session_state['chunks'])}"
    )


# -------------------- MAIN FEATURES --------------------

if st.session_state.get("doc_ready", False):

    tab1, tab2, tab3, tab4 = st.tabs([
        "💬 AI Chat",
        "📝 Summarizer",
        "📒 Study Notes",
        "🎯 Quiz Generator"
    ])


    # -------------------- CHAT --------------------

    with tab1:

        st.subheader("Ask your document")

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        question = st.chat_input(
            "Ask a question about your PDF..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            task = route_task(question)

            with st.chat_message("assistant"):

                with st.spinner("DocuMind Agent is analyzing your request..."):

                    if task == "quiz":

                        answer = generate_quiz(
                            st.session_state["doc_text"]
                        )

                    elif task == "summary":

                        answer = summarize_document(
                            st.session_state["doc_text"]
                        )

                    elif task == "notes":

                        answer = generate_notes(
                            st.session_state["doc_text"]
                        )

                    else:

                        answer = document_answer(
                            question,
                            st.session_state["chunks"],
                            st.session_state["vectorizer"],
                            st.session_state["matrix"]
                        )

                    st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        if st.button("🗑️ Clear Chat"):

            st.session_state.messages = []

            st.rerun()


    # -------------------- SUMMARY --------------------

    with tab2:

        st.subheader("AI Document Summarizer")

        if st.button("Generate Summary", key="summary_button"):

            with st.spinner("Creating your summary..."):

                result = summarize_document(
                    st.session_state["doc_text"]
                )

                st.markdown(result)


    # -------------------- STUDY NOTES --------------------

    with tab3:

        st.subheader("Smart Study Notes")

        if st.button("Generate Study Notes", key="notes_button"):

            with st.spinner("Preparing study notes..."):

                result = generate_notes(
                    st.session_state["doc_text"]
                )

                st.markdown(result)


    # -------------------- QUIZ --------------------

    with tab4:

        st.subheader("AI Quiz Generator")

        if st.button("Generate 10 MCQs", key="quiz_button"):

            with st.spinner("Generating quiz..."):

                result = generate_quiz(
                    st.session_state["doc_text"]
                )

                st.markdown(result)


else:

    st.info(
        "👆 Upload a PDF and click Process Documents to get started."
    )


# -------------------- FOOTER --------------------

st.markdown("---")

st.markdown(
    "<div style='text-align:center;'>"
    "Built with Python, Streamlit, Gemini, RAG & AI Tools"
    "</div>",
    unsafe_allow_html=True
)
