import os
import re
import json
import hashlib
import io
import streamlit as st

from pypdf import PdfReader
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="IntelliAssist AI",
    page_icon="📚",
    layout="wide"
)

MODEL_NAME = "gemini-3.1-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

if not API_KEY:
    st.error("GEMINI_API_KEY missing! Add it to your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "chunks": [],
    "vectors": [],
    "file_signature": None,
    "chat_history": [],
    "pdf_names": [],
    "generated_notes": "",
    "quiz_questions": [],
    "quiz_answers": {},
    "quiz_submitted": False,
    "flashcards": [],
    "flashcard_index": 0,
    "flashcard_revealed": False,
    "document_processed": False,
    "sentiment_result": None,
    "analysis_text": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def create_text_chunks(text, chunk_size=180, overlap=40):
    words = text.split()
    chunks = []

    if not words:
        return chunks

    start = 0
    step = chunk_size - overlap

    while start < len(words):
        chunk = " ".join(words[start:start + chunk_size])

        if chunk.strip():
            chunks.append(chunk.strip())

        start += step

    return chunks


def get_file_signature(files):
    signature_data = []

    for file in files:
        file_bytes = file.getvalue()

        signature_data.append(
            file.name + hashlib.md5(file_bytes).hexdigest()
        )

    return hashlib.md5(
        "".join(signature_data).encode()
    ).hexdigest()


def reset_document_data():
    for key, value in defaults.items():
        st.session_state[key] = value


# ==========================================
# DOCUMENT EXTRACTION
# ==========================================

def extract_documents(files):
    all_chunks = []
    document_names = []

    for uploaded_file in files:
        filename = uploaded_file.name
        extension = filename.lower().split(".")[-1]

        try:
            if extension == "pdf":
                pdf = PdfReader(
                    io.BytesIO(uploaded_file.getvalue())
                )

                for page_number, page in enumerate(pdf.pages):
                    page_text = clean_text(
                        page.extract_text() or ""
                    )

                    for chunk in create_text_chunks(page_text):
                        all_chunks.append({
                            "text": chunk,
                            "source": filename,
                            "page": page_number + 1
                        })

            elif extension == "docx":
                doc = Document(
                    io.BytesIO(uploaded_file.getvalue())
                )

                text_content = "\n".join(
                    paragraph.text
                    for paragraph in doc.paragraphs
                    if paragraph.text.strip()
                )

                for chunk in create_text_chunks(
                    clean_text(text_content)
                ):
                    all_chunks.append({
                        "text": chunk,
                        "source": filename,
                        "page": None
                    })

            elif extension == "txt":
                text_content = uploaded_file.getvalue().decode(
                    "utf-8",
                    errors="ignore"
                )

                for chunk in create_text_chunks(
                    clean_text(text_content)
                ):
                    all_chunks.append({
                        "text": chunk,
                        "source": filename,
                        "page": None
                    })

            if any(
                item["source"] == filename
                for item in all_chunks
            ):
                document_names.append(filename)

        except Exception as error:
            st.warning(
                f"Could not process {filename}: {error}"
            )

    return all_chunks, document_names


# ==========================================
# GEMINI EMBEDDINGS
# ==========================================

def generate_embedding(text):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )

    return response.embeddings[0].values


def generate_query_embedding(text):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return response.embeddings[0].values


def generate_all_embeddings(chunks):
    vectors = []

    progress = st.progress(0)
    status = st.empty()

    total = len(chunks)

    for index, chunk in enumerate(chunks):
        vector = generate_embedding(chunk["text"])
        vectors.append(vector)

        progress.progress((index + 1) / total)
        status.text(
            f"Creating embeddings: {index + 1}/{total}"
        )

    progress.empty()
    status.empty()

    return vectors


# ==========================================
# COSINE SIMILARITY
# ==========================================

def cosine_similarity(vector_a, vector_b):
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = sum(a * a for a in vector_a) ** 0.5
    magnitude_b = sum(b * b for b in vector_b) ** 0.5

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ==========================================
# DOCUMENT PROCESSING
# ==========================================

def process_documents(files):
    with st.spinner("Reading your documents..."):
        chunks, names = extract_documents(files)

    if not chunks:
        st.error(
            "No readable text found in uploaded documents."
        )
        return False

    try:
        with st.spinner(
            "Creating AI embeddings. Please wait..."
        ):
            vectors = generate_all_embeddings(chunks)

        st.session_state.chunks = chunks
        st.session_state.vectors = vectors
        st.session_state.pdf_names = names
        st.session_state.document_processed = True
        st.session_state.file_signature = get_file_signature(files)

        st.session_state.chat_history = []
        st.session_state.generated_notes = ""
        st.session_state.quiz_questions = []
        st.session_state.quiz_answers = {}
        st.session_state.quiz_submitted = False
        st.session_state.flashcards = []
        st.session_state.flashcard_index = 0
        st.session_state.flashcard_revealed = False
        st.session_state.sentiment_result = None
        st.session_state.analysis_text = ""

        return True

    except Exception as error:
        st.error(f"Document processing failed: {error}")
        return False


# ==========================================
# RETRIEVE RELEVANT CHUNKS
# ==========================================

def retrieve_relevant_chunks(question, top_k=5):
    if not st.session_state.chunks:
        return []

    query_vector = generate_query_embedding(question)

    scored_chunks = []

    for chunk, vector in zip(
        st.session_state.chunks,
        st.session_state.vectors
    ):
        score = cosine_similarity(query_vector, vector)

        scored_chunks.append({
            "chunk": chunk,
            "score": score
        })

    scored_chunks.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return [
        item["chunk"]
        for item in scored_chunks[:top_k]
    ]


# ==========================================
# AI RESPONSE GENERATION
# ==========================================

def generate_ai_response(prompt):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text.strip()


# ==========================================
# DOCUMENT QUESTION ANSWERING
# ==========================================

def answer_question(question):
    relevant_chunks = retrieve_relevant_chunks(
        question,
        top_k=5
    )

    if not relevant_chunks:
        return (
            "I could not find relevant information "
            "in your documents.",
            []
        )

    context_parts = []

    for index, chunk in enumerate(relevant_chunks, start=1):
        source = chunk["source"]
        page = chunk.get("page")

        location = (
            f"Page {page}"
            if page is not None
            else "Page information unavailable"
        )

        context_parts.append(
            f"[Source {index}: {source}, {location}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are IntelliAssist AI, an intelligent study assistant.

Answer the user's question using the provided document context.

Rules:
1. Give accurate and easy-to-understand answers.
2. Prefer information from the provided documents.
3. Do not invent facts or citations.
4. If the answer is not present in the context, clearly say so.
5. Use headings and bullet points when useful.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    answer = generate_ai_response(prompt)

    return answer, relevant_chunks


# ==========================================
# STUDY NOTES GENERATOR
# ==========================================

def generate_notes():
    document_text = "\n\n".join(
        chunk["text"]
        for chunk in st.session_state.chunks
    )

    prompt = f"""
You are an expert academic note-making assistant.

Create well-organized study notes from the following material.

Include:
1. Topic title
2. Important concepts
3. Definitions
4. Key points
5. Important examples
6. Short revision summary

Use simple language and clear headings.
Do not add information unsupported by the material.

STUDY MATERIAL:
{document_text[:30000]}

STUDY NOTES:
"""

    return generate_ai_response(prompt)


# ==========================================
# DOCX NOTES EXPORT
# ==========================================

def create_notes_docx(notes):
    doc = Document()

    doc.add_heading("IntelliAssist AI - Study Notes", level=1)

    for line in notes.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith("### "):
            doc.add_heading(line[4:], level=3)

        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)

        elif line.startswith("# "):
            doc.add_heading(line[2:], level=1)

        elif line.startswith("- ") or line.startswith("* "):
            doc.add_paragraph(
                line[2:],
                style="List Bullet"
            )

        else:
            doc.add_paragraph(line)

    output = io.BytesIO()
    doc.save(output)
    output.seek(0)

    return output.getvalue()


# ==========================================
# QUIZ GENERATOR
# ==========================================

def generate_quiz(number_of_questions=5):
    document_text = "\n\n".join(
        chunk["text"]
        for chunk in st.session_state.chunks
    )

    prompt = f"""
Create exactly {number_of_questions} multiple-choice questions
based only on the study material below.

Return ONLY valid JSON in this format:

{{
  "questions": [
    {{
      "question": "Question text",
      "options": [
        "Option A",
        "Option B",
        "Option C",
        "Option D"
      ],
      "answer": 0,
      "explanation": "Short explanation"
    }}
  ]
}}

Rules:
- Exactly four options per question.
- Answer must be an integer from 0 to 3.
- Questions must test understanding.
- Do not include markdown code fences.

STUDY MATERIAL:
{document_text[:25000]}
"""

    response = generate_ai_response(prompt)

    try:
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response.strip(),
            flags=re.IGNORECASE
        )

        data = json.loads(cleaned)
        questions = data.get("questions", [])

        valid_questions = []

        for item in questions:
            if not isinstance(item, dict):
                continue

            options = item.get("options", [])
            answer = item.get("answer")
            question = item.get("question")

            if (
                isinstance(question, str)
                and question.strip()
                and isinstance(options, list)
                and len(options) == 4
                and all(isinstance(option, str) for option in options)
                and isinstance(answer, int)
                and not isinstance(answer, bool)
                and 0 <= answer <= 3
            ):
                valid_questions.append({
                    "question": question,
                    "options": options,
                    "answer": answer,
                    "explanation": item.get(
                        "explanation", ""
                    )
                })

        return valid_questions

    except (json.JSONDecodeError, TypeError, AttributeError):
        raise ValueError(
            "AI returned an invalid quiz format. Please try again."
        )


# ==========================================
# FLASHCARD GENERATOR
# ==========================================

def generate_flashcards():
    document_text = "\n\n".join(
        chunk["text"]
        for chunk in st.session_state.chunks
    )

    prompt = f"""
Create 10 useful study flashcards from the material below.

Return ONLY valid JSON in this format:

{{
  "flashcards": [
    {{
      "question": "Question or term",
      "answer": "Clear and concise answer"
    }}
  ]
}}

Rules:
- Create exactly 10 flashcards.
- Keep questions short.
- Keep answers clear and useful for revision.
- Do not use markdown code fences.

STUDY MATERIAL:
{document_text[:25000]}
"""

    response = generate_ai_response(prompt)

    try:
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response.strip(),
            flags=re.IGNORECASE
        )

        data = json.loads(cleaned)
        cards = data.get("flashcards", [])

        valid_cards = []

        for card in cards:
            if not isinstance(card, dict):
                continue

            question = card.get("question")
            answer = card.get("answer")

            if (
                isinstance(question, str)
                and isinstance(answer, str)
                and question.strip()
                and answer.strip()
            ):
                valid_cards.append({
                    "question": question.strip(),
                    "answer": answer.strip()
                })

        if not valid_cards:
            raise ValueError("No valid flashcards generated.")

        return valid_cards

    except (json.JSONDecodeError, TypeError, AttributeError):
        raise ValueError(
            "AI returned an invalid flashcard format. Please try again."
        )


# ==========================================
# SENTIMENT & INTENT ANALYSIS
# ==========================================

def analyze_sentiment_intent(text):
    prompt = f"""
You are an NLP analysis assistant.

Analyze the text below and identify its sentiment and intent.

Return ONLY valid JSON in this format:

{{
    "sentiment": "Positive, Negative, or Neutral",
    "intent": "Main purpose or intention of the text",
    "confidence": 0,
    "explanation": "Brief explanation of the analysis"
}}

Rules:
- Sentiment must be Positive, Negative, or Neutral.
- Confidence must be a number between 0 and 100.
- Identify the main intent in simple words.
- Do not invent information.
- Return only valid JSON without markdown.

TEXT:
{text}

ANALYSIS:
"""

    response = generate_ai_response(prompt)

    try:
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response.strip(),
            flags=re.IGNORECASE
        )

        result = json.loads(cleaned)

        sentiment = result.get("sentiment")
        intent = result.get("intent")
        confidence = result.get("confidence")
        explanation = result.get("explanation")

        if sentiment not in ["Positive", "Negative", "Neutral"]:
            raise ValueError("Invalid sentiment returned.")

        if not isinstance(intent, str) or not intent.strip():
            raise ValueError("Invalid intent returned.")

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 100
        ):
            raise ValueError("Invalid confidence returned.")

        if not isinstance(explanation, str):
            raise ValueError("Invalid explanation returned.")

        return {
            "sentiment": sentiment,
            "intent": intent,
            "confidence": confidence,
            "explanation": explanation
        }

    except (json.JSONDecodeError, TypeError, ValueError):
        raise ValueError(
            "AI returned an invalid analysis. Please try again."
        )


# ==========================================
# MAIN APPLICATION UI
# ==========================================

st.title("📚 IntelliAssist AI")

st.caption(
    "Your AI-powered document study assistant"
)

st.markdown(
    "Upload your study material and let AI help you "
    "understand, revise and learn."
)


# ==========================================
# SIDEBAR - DOCUMENT UPLOAD
# ==========================================

with st.sidebar:
    st.header("📂 Your Documents")

    uploaded_files = st.file_uploader(
        "Upload your study documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX and TXT"
    )

    if uploaded_files:
        current_signature = get_file_signature(
            uploaded_files
        )

        if current_signature != st.session_state.file_signature:

            if st.button(
                "🚀 Process Documents",
                use_container_width=True
            ):
                success = process_documents(uploaded_files)

                if success:
                    st.success(
                        "Documents processed successfully!"
                    )
                    st.rerun()

        else:
            st.success("Documents are ready!")

    if st.session_state.document_processed:
        st.divider()
        st.subheader("📄 Processed Files")

        for name in st.session_state.pdf_names:
            st.write(f"📘 {name}")

        st.caption(
            f"Total text chunks: {len(st.session_state.chunks)}"
        )

        if st.button(
            "🗑️ Clear Documents",
            use_container_width=True
        ):
            reset_document_data()
            st.rerun()


# ==========================================
# CHECK DOCUMENT AVAILABILITY
# ==========================================

if not st.session_state.document_processed:

    st.info(
        "👈 Upload your PDF, DOCX or TXT documents "
        "from the sidebar and click Process Documents."
    )
    st.markdown("### ✨ What IntelliAssist AI can do")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            **💬 AI Document Chat**

            Ask questions about your study material.

            **📝 Smart Notes**

            Generate organized study notes.
            """
        )

    with col2:
        st.markdown(
            """
            **🧠 Interactive Quiz**

            Test your understanding.

            **🃏 Flashcards**

            Revise important concepts.

            **🔍 Sentiment & Intent**

            Analyze the meaning and tone of text.
            """
        )


# ==========================================
# APPLICATION TABS
# ==========================================

else:

    chat_tab, notes_tab, quiz_tab, flashcard_tab, analysis_tab = st.tabs(
        [
            "💬 AI Chat",
            "📝 Study Notes",
            "🧠 Quiz",
            "🃏 Flashcards",
            "🔍 Sentiment & Intent"
        ]
    )

    # ==========================================
    # TAB 1 - AI DOCUMENT CHAT
    # ==========================================

    with chat_tab:

        st.subheader("💬 Chat with Your Documents")

        st.caption(
            "Ask questions and get answers based on "
            "your uploaded study material."
        )

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask anything about your documents..."
        )

        if question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            try:
                with st.chat_message("assistant"):

                    with st.spinner("Thinking..."):
                        answer, sources = answer_question(question)

                    st.markdown(answer)

                    if sources:

                        with st.expander("📚 View Sources"):

                            for source in sources:

                                page = source.get("page")

                                location = (
                                    f"Page {page}"
                                    if page is not None
                                    else "Page unavailable"
                                )

                                st.markdown(
                                    f"**{source['source']}** "
                                    f"({location})"
                                )

                                st.caption(source["text"][:500])

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:
                st.error(
                    f"Could not generate answer: {error}"
                )


    # ==========================================
    # TAB 2 - STUDY NOTES
    # ==========================================

    with notes_tab:

        st.subheader("📝 Smart Study Notes")

        st.write(
            "Generate structured notes from your uploaded "
            "study material."
        )

        if st.button(
            "✨ Generate Study Notes",
            key="generate_notes"
        ):

            try:
                with st.spinner("Creating your study notes..."):
                    notes = generate_notes()

                st.session_state.generated_notes = notes

            except Exception as error:
                st.error(
                    f"Notes generation failed: {error}"
                )

        if st.session_state.generated_notes:

            st.divider()

            st.markdown(
                st.session_state.generated_notes
            )

            st.download_button(
                "⬇️ Download Notes (TXT)",
                data=st.session_state.generated_notes,
                file_name="IntelliAssist_Study_Notes.txt",
                mime="text/plain"
            )

            st.download_button(
                "⬇️ Download Notes (DOCX)",
                data=create_notes_docx(
                    st.session_state.generated_notes
                ),
                file_name="IntelliAssist_Study_Notes.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )


    # ==========================================
    # TAB 3 - INTERACTIVE QUIZ
    # ==========================================

    with quiz_tab:

        st.subheader("🧠 Test Your Knowledge")

        st.write(
            "Generate a quiz based on your documents."
        )

        if st.button(
            "🎯 Generate New Quiz",
            key="generate_quiz"
        ):

            try:
                with st.spinner("Preparing your quiz..."):
                    questions = generate_quiz(5)

                if not questions:
                    st.warning(
                        "No questions were generated. Try again."
                    )

                else:
                    for index in range(5):
                        key = f"quiz_question_{index}"

                        if key in st.session_state:
                            del st.session_state[key]

                    st.session_state.quiz_questions = questions
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False

                    st.rerun()

            except Exception as error:
                st.error(
                    f"Quiz generation failed: {error}"
                )

        if st.session_state.quiz_questions:

            st.divider()

            for index, item in enumerate(
                st.session_state.quiz_questions
            ):

                st.markdown(
                    f"**Q{index + 1}. {item['question']}**"
                )

                options = item["options"]

                selected = st.radio(
                    "Choose your answer:",
                    options=list(range(len(options))),
                    format_func=lambda x, opts=options: opts[x],
                    key=f"quiz_question_{index}",
                    index=None,
                    disabled=st.session_state.quiz_submitted
                )

                if selected is not None:
                    st.session_state.quiz_answers[index] = selected

                if st.session_state.quiz_submitted:

                    correct = item["answer"]

                    if selected == correct:
                        st.success("Correct answer!")

                    else:
                        st.error(
                            f"Correct answer: {options[correct]}"
                        )

                    if item.get("explanation"):
                        st.caption(
                            f"Explanation: {item['explanation']}"
                        )

                st.divider()

            if not st.session_state.quiz_submitted:

                if st.button(
                    "✅ Submit Quiz",
                    key="submit_quiz"
                ):

                    st.session_state.quiz_submitted = True
                    st.rerun()

            else:

                total = len(
                    st.session_state.quiz_questions
                )

                score = sum(
                    1
                    for index, item in enumerate(
                        st.session_state.quiz_questions
                    )
                    if st.session_state.quiz_answers.get(index)
                    == item["answer"]
                )

                st.success(
                    f"Your Score: {score}/{total}"
                )

                st.caption(
                    f"Attempted: {len(st.session_state.quiz_answers)}/{total}"
                )

                if st.button(
                    "🔄 Try Another Quiz",
                    key="retry_quiz"
                ):

                    for index in range(total):
                        key = f"quiz_question_{index}"

                        if key in st.session_state:
                            del st.session_state[key]

                    st.session_state.quiz_questions = []
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False

                    st.rerun()


    # ==========================================
    # TAB 4 - FLASHCARDS
    # ==========================================

    with flashcard_tab:

        st.subheader("🃏 Smart Flashcards")

        st.write(
            "Learn important concepts using AI-generated "
            "question-and-answer cards."
        )

        if st.button(
            "✨ Generate Flashcards",
            key="generate_flashcards"
        ):

            try:
                with st.spinner("Creating flashcards..."):
                    cards = generate_flashcards()

                st.session_state.flashcards = cards
                st.session_state.flashcard_index = 0
                st.session_state.flashcard_revealed = False

                st.rerun()

            except Exception as error:
                st.error(
                    f"Flashcard generation failed: {error}"
                )

        if st.session_state.flashcards:

            cards = st.session_state.flashcards

            index = st.session_state.flashcard_index
            index = min(max(index, 0), len(cards) - 1)

            card = cards[index]

            st.divider()

            st.caption(
                f"Card {index + 1} of {len(cards)}"
            )

            st.progress(
                (index + 1) / len(cards)
            )

            with st.container(border=True):

                st.markdown("### ❓ Question")

                st.markdown(
                    f"## {card['question']}"
                )

                if st.session_state.flashcard_revealed:

                    st.divider()

                    st.markdown("### 💡 Answer")

                    st.write(card["answer"])

                else:

                    if st.button(
                        "👀 Reveal Answer",
                        key="reveal_flashcard"
                    ):

                        st.session_state.flashcard_revealed = True
                        st.rerun()

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "⬅️ Previous",
                    disabled=index == 0,
                    key="previous_flashcard"
                ):

                    st.session_state.flashcard_index -= 1
                    st.session_state.flashcard_revealed = False

                    st.rerun()

            with col2:

                if st.button(
                    "Next ➡️",
                    disabled=index == len(cards) - 1,
                    key="next_flashcard"
                ):

                    st.session_state.flashcard_index += 1
                    st.session_state.flashcard_revealed = False

                    st.rerun()


    # ==========================================
    # TAB 5 - SENTIMENT & INTENT ANALYSIS
    # ==========================================

    with analysis_tab:

        st.subheader("🔍 Sentiment & Intent Analysis")

        st.write(
            "Analyze the sentiment, purpose and meaning "
            "of any text using Gemini AI."
        )

        analysis_text = st.text_area(
            "Enter text to analyze:",
            value=st.session_state.analysis_text,
            height=180,
            placeholder="Type or paste your text here...",
            key="analysis_input"
        )

        if st.button(
            "🔍 Analyze Text",
            key="analyze_text"
        ):

            if not analysis_text.strip():

                st.warning("Please enter some text first.")

            else:

                try:
                    with st.spinner("Analyzing your text..."):

                        result = analyze_sentiment_intent(
                            analysis_text
                        )

                    st.session_state.sentiment_result = result
                    st.session_state.analysis_text = analysis_text

                except Exception as error:

                    st.error(
                        f"Analysis failed: {error}"
                    )

        if st.session_state.sentiment_result:

            result = st.session_state.sentiment_result

            st.divider()

            st.markdown("### 📊 Analysis Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Sentiment",
                    result["sentiment"]
                )

            with col2:

                st.metric(
                    "Confidence",
                    f"{result['confidence']}%"
                )

            st.markdown("### 🎯 Detected Intent")

            st.info(result["intent"])

            st.markdown("### 💡 Explanation")

            st.write(result["explanation"])


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        <p>📚 IntelliAssist AI</p>
        <p>Your AI-powered study companion.</p>
    </div>
    """,
    unsafe_allow_html=True
)