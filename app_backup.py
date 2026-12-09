import os
import re
import json
import hashlib
import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

# CONFIGURATION
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="IntelliAssist AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 IntelliAssist AI")
st.caption("Your AI-powered PDF study assistant")

if not API_KEY:
    st.error("GEMINI_API_KEY not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)

CHAT_MODEL = "gemini-3.1-flash-lite"
EMBED_MODEL = "gemini-embedding-001"


# SESSION STATE
defaults = {
    "rag_chunks": [],
    "rag_vectors": [],
    "file_signature": None,
    "chat_history": [],
    "pdf_names": [],
    "generated_notes": "",
    "quiz_questions": [],
    "quiz_submitted": False,
    "quiz_answers": {},
    "quiz_download": "",
    "flashcards": [],
"flashcard_index": 0,
"flashcard_revealed": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# PDF EXTRACTION
def extract_pdfs(files):
    chunks = []

    for uploaded_file in files:
        reader = PdfReader(uploaded_file)

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            words = text.split()

            chunk_size = 180
            overlap = 40
            start = 0

            while start < len(words):
                chunk_text = " ".join(
                    words[start:start + chunk_size]
                )

                if chunk_text.strip():
                    chunks.append({
                        "text": chunk_text,
                        "source": uploaded_file.name,
                        "page": page_number
                    })

                start += chunk_size - overlap

    return chunks


# EMBEDDINGS
def create_embeddings(texts, task_type):
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return [
        item.values for item in response.embeddings
    ]


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))

    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot / (norm_a * norm_b)


# PROCESS DOCUMENTS
def process_documents(files):
    with st.spinner("Reading and indexing PDFs..."):
        chunks = extract_pdfs(files)

        if not chunks:
            st.error("No readable text found in PDFs.")
            return

        texts = [chunk["text"] for chunk in chunks]

        vectors = create_embeddings(
            texts,
            "RETRIEVAL_DOCUMENT"
        )

        st.session_state.rag_chunks = chunks
        st.session_state.rag_vectors = vectors
        st.session_state.pdf_names = [
            file.name for file in files
        ]

        st.success(
            f"Processed {len(files)} PDF(s) "
            f"and {len(chunks)} text chunks!"
        )


# RETRIEVE CONTENT
def retrieve_context(question, top_k=5):
    if not st.session_state.rag_chunks:
        return []

    query_vector = create_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    scored_chunks = []

    for chunk, vector in zip(
        st.session_state.rag_chunks,
        st.session_state.rag_vectors
    ):
        score = cosine_similarity(
            query_vector,
            vector
        )

        scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        chunk for score, chunk in scored_chunks[:top_k]
    ]


# GEMINI RESPONSE
def ask_gemini(prompt):
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt
    )

    return response.text or "No response generated."

# GENERATE FLASHCARDS
def generate_flashcards(number_of_cards=10):
    prompt = f"""
Create exactly {number_of_cards} educational flashcards
using ONLY the PDF content below.

Return ONLY valid JSON in this format:

[
    {{
        "question": "What is ...?",
        "answer": "It is ..."
    }}
]

Rules:
- Keep questions clear and useful.
- Answers should be short and easy to understand.
- Avoid duplicate questions.
- Do not invent facts.
- Return valid JSON only.

PDF CONTENT:
{get_all_context()}
"""

    response = ask_gemini(prompt)

    cleaned = re.sub(
        r"```(?:json)?",
        "",
        response,
        flags=re.IGNORECASE
    ).replace("```", "").strip()

    cards = json.loads(cleaned)

    if not isinstance(cards, list):
        raise ValueError("Invalid flashcard format.")

    if len(cards) != number_of_cards:
        raise ValueError("Incorrect number of flashcards. Try again.")

    for card in cards:
        if not isinstance(card, dict):
            raise ValueError("Invalid flashcard.")

        if not card.get("question") or not card.get("answer"):
            raise ValueError("Flashcard question or answer is missing.")

    return cards
# GET ALL PDF CONTENT
def get_all_context():
    return "\n\n".join([
        f"Source: {item['source']}, "
        f"Page: {item['page']}\n{item['text']}"
        for item in st.session_state.rag_chunks
    ])


# GENERATE QUIZ
def generate_quiz(number_of_questions, difficulty):
    prompt = f"""
Create exactly {number_of_questions} multiple-choice questions
at {difficulty} difficulty using ONLY the PDF content below.

Return ONLY valid JSON. Do not use Markdown code fences.

Use this exact structure:

[
  {{
    "question": "Question text",
    "options": {{
      "A": "Option A",
      "B": "Option B",
      "C": "Option C",
      "D": "Option D"
    }},
    "correct_answer": "A",
    "explanation": "Short explanation"
  }}
]

Rules:
- Exactly four options per question.
- Exactly one correct answer.
- correct_answer must be A, B, C, or D.
- Include a useful explanation.
- Do not reveal answers outside the JSON.
- Do not make questions unrelated to the PDF.
- Avoid duplicate questions.

PDF CONTENT:
{get_all_context()}
"""

    response = ask_gemini(prompt)

    # Remove accidental Markdown code fences
    cleaned = re.sub(
        r"```(?:json)?",
        "",
        response,
        flags=re.IGNORECASE
    ).replace("```", "").strip()

    questions = json.loads(cleaned)

    if not isinstance(questions, list):
        raise ValueError("Quiz format is invalid.")

    if len(questions) != number_of_questions:
        raise ValueError(
            "Gemini returned an incorrect number of questions. "
            "Please generate again."
        )

    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Invalid question format.")

        options = question.get("options", {})

        if not all(
            key in options for key in ["A", "B", "C", "D"]
        ):
            raise ValueError("A question is missing options.")

        if question.get("correct_answer") not in [
            "A", "B", "C", "D"
        ]:
            raise ValueError("Invalid correct answer.")

        if not question.get("question"):
            raise ValueError("Question text is missing.")

    return questions


# SIDEBAR PDF UPLOAD
st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    signature_data = b"".join(
        file.name.encode() + file.getvalue()
        for file in uploaded_files
    )

    current_signature = hashlib.sha256(
        signature_data
    ).hexdigest()

    if current_signature != st.session_state.file_signature:
        st.session_state.file_signature = current_signature

        st.session_state.rag_chunks = []
        st.session_state.rag_vectors = []
        st.session_state.chat_history = []
        st.session_state.generated_notes = ""
        st.session_state.quiz_questions = []
        st.session_state.quiz_submitted = False
        st.session_state.quiz_answers = {}
        st.session_state.quiz_download = ""

    st.sidebar.write(
        f"Selected PDFs: {len(uploaded_files)}"
    )

    if st.sidebar.button("⚙️ Process Documents"):
        try:
            process_documents(uploaded_files)
        except Exception as error:
            st.sidebar.error(
                f"Processing error: {error}"
            )

if st.session_state.rag_chunks:
    st.sidebar.success("Documents indexed!")

    with st.sidebar.expander("Uploaded PDFs"):
        for name in st.session_state.pdf_names:
            st.write("📄", name)


# MAIN TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "💬 PDF Chat",
    "📝 AI Notes",
    "❓ AI Quiz",
    "🃏 Flashcards"
])


# TAB 1: PDF CHAT
with tab1:
    st.subheader("Chat with your PDFs")

    if not st.session_state.rag_chunks:
        st.info(
            "Upload PDFs and click Process Documents first."
        )

    else:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask anything about your PDFs..."
        )

        if question:
            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            try:
                with st.spinner("Searching your PDFs..."):
                    retrieved = retrieve_context(question)

                    context = "\n\n".join([
                        f"Source: {item['source']}, "
                        f"Page: {item['page']}\n{item['text']}"
                        for item in retrieved
                    ])

                    prompt = f"""
You are IntelliAssist AI, a helpful study assistant.
Answer using only the PDF context below.
Use simple language.
Do not invent facts.
If the answer is missing, say so.
Mention source PDF and page numbers.

PDF CONTEXT:
{context}

QUESTION:
{question}
"""

                    answer = ask_gemini(prompt)

                    sources = "\n\n**Sources:**\n" + "\n".join([
                        f"- {item['source']} (Page {item['page']})"
                        for item in retrieved
                    ])

                    final_answer = answer + sources

                with st.chat_message("assistant"):
                    st.markdown(final_answer)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": final_answer
                })

            except Exception as error:
                st.error(f"Chat error: {error}")

        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# TAB 2: AI NOTES
with tab2:
    st.subheader("📝 AI Notes Generator")

    if not st.session_state.rag_chunks:
        st.info("First upload and process your PDFs.")

    else:
        note_style = st.selectbox(
            "Choose notes style",
            [
                "Short Notes",
                "Detailed Notes",
                "Exam Revision Notes",
                "Important Questions and Answers"
            ]
        )

        if st.button("✨ Generate Notes"):
            try:
                with st.spinner("Generating notes..."):
                    prompt = f"""
You are an expert study notes generator.
Create {note_style} using the PDF content below.

Requirements:
- Use simple language.
- Organize with clear headings.
- Highlight important definitions.
- Include key points.
- Do not invent facts.
- Mention source PDF and page references where possible.

PDF CONTENT:
{get_all_context()}
"""

                    st.session_state.generated_notes = (
                        ask_gemini(prompt)
                    )

            except Exception as error:
                st.error(f"Notes error: {error}")

        if st.session_state.generated_notes:
            st.markdown(
                st.session_state.generated_notes
            )

            st.download_button(
                "⬇️ Download Notes",
                data=st.session_state.generated_notes,
                file_name="IntelliAssist_Notes.md",
                mime="text/markdown"
            )


# TAB 3: INTERACTIVE AI QUIZ
with tab3:
    st.subheader("❓ Interactive AI Quiz")
    st.caption(
        "Test your knowledge. Answers will be revealed "
        "only after you submit."
    )

    if not st.session_state.rag_chunks:
        st.info("First upload and process your PDFs.")

    else:
        number_of_questions = st.slider(
            "Number of questions",
            min_value=3,
            max_value=15,
            value=5,
            disabled=bool(st.session_state.quiz_questions)
        )

        difficulty = st.selectbox(
            "Choose difficulty",
            ["Easy", "Medium", "Hard"],
            disabled=bool(st.session_state.quiz_questions)
        )

        if st.button(
            "🎯 Generate New Quiz",
            disabled=bool(st.session_state.quiz_questions)
        ):
            try:
                with st.spinner("Creating your quiz..."):
                    questions = generate_quiz(
                        number_of_questions,
                        difficulty
                    )

                    st.session_state.quiz_questions = questions
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_download = ""

                st.rerun()

            except Exception as error:
                st.error(f"Quiz generation error: {error}")

        questions = st.session_state.quiz_questions

        if questions:
            st.info(
                f"Total Questions: {len(questions)} | "
                "Choose one option for every question."
            )

            # QUESTIONS AND OPTIONS
            for index, question in enumerate(questions):
                st.markdown("---")

                st.markdown(
                    f"**Q{index + 1}. {question['question']}**"
                )

                options = question["options"]

                selected = st.radio(
                    f"Select your answer for Q{index + 1}",
                    options=["A", "B", "C", "D"],
                    format_func=lambda letter, opts=options: (
                        f"{letter}. {opts[letter]}"
                    ),
                    key=f"quiz_question_{index}",
                    index=None,
                    disabled=st.session_state.quiz_submitted,
                    label_visibility="collapsed"
                )

                if selected:
                    st.session_state.quiz_answers[index] = selected

            st.markdown("---")

            # SUBMIT QUIZ
            if not st.session_state.quiz_submitted:
                answered = len(st.session_state.quiz_answers)

                st.write(
                    f"Answered: {answered}/{len(questions)}"
                )

                if st.button("✅ Submit Quiz"):
                    if answered != len(questions):
                        st.warning(
                            "Please answer all questions before submitting."
                        )
                    else:
                        st.session_state.quiz_submitted = True

                        correct_count = sum(
                            1
                            for index, question in enumerate(questions)
                            if st.session_state.quiz_answers.get(index)
                            == question["correct_answer"]
                        )

                        result_lines = [
                            "# IntelliAssist AI - Quiz Result",
                            "",
                            f"Score: {correct_count}/{len(questions)}",
                            ""
                        ]

                        for index, question in enumerate(questions):
                            user_answer = st.session_state.quiz_answers[index]
                            correct_answer = question["correct_answer"]

                            result_lines.extend([
                                f"## Question {index + 1}",
                                question["question"],
                                f"Your answer: {user_answer}. "
                                f"{question['options'][user_answer]}",
                                f"Correct answer: {correct_answer}. "
                                f"{question['options'][correct_answer]}",
                                f"Explanation: {question['explanation']}",
                                ""
                            ])

                        st.session_state.quiz_download = "\n".join(
                            result_lines
                        )

                        st.rerun()

            # RESULTS AFTER SUBMISSION
            if st.session_state.quiz_submitted:
                correct_count = sum(
                    1
                    for index, question in enumerate(questions)
                    if st.session_state.quiz_answers.get(index)
                    == question["correct_answer"]
                )

                total = len(questions)
                percentage = (correct_count / total) * 100

                st.success("🎉 Quiz Submitted Successfully!")

                st.metric(
                    "Your Score",
                    f"{correct_count}/{total}"
                )

                st.metric(
                    "Percentage",
                    f"{percentage:.1f}%"
                )

                if percentage >= 80:
                    st.success("Excellent work! 🌟")
                elif percentage >= 50:
                    st.info("Good effort! Keep practising. 👍")
                else:
                    st.warning(
                        "Keep learning. You can improve with practice! 💪"
                    )

                st.subheader("📖 Answer Review")

                for index, question in enumerate(questions):
                    user_answer = st.session_state.quiz_answers[index]
                    correct_answer = question["correct_answer"]

                    st.markdown("---")
                    st.markdown(
                        f"**Q{index + 1}. {question['question']}**"
                    )

                    if user_answer == correct_answer:
                        st.success(
                            f"Correct! Your answer: {user_answer}"
                        )
                    else:
                        st.error(
                            f"Your answer: {user_answer} | "
                            f"Correct answer: {correct_answer}"
                        )

                    st.write(
                        "**Explanation:**",
                        question["explanation"]
                    )

                st.download_button(
                    "⬇️ Download Quiz Result",
                    data=st.session_state.quiz_download,
                    file_name="IntelliAssist_Quiz_Result.md",
                    mime="text/markdown"
                )

                if st.button("🔄 Start Another Quiz"):
                    st.session_state.quiz_questions = []
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_download = ""
                    st.rerun()

# TAB 4: AI FLASHCARDS
with tab4:
    st.subheader("🃏 AI Flashcards Generator")
    st.caption("Learn and revise your PDF content with interactive flashcards.")

    if not st.session_state.rag_chunks:
        st.info("First upload and process your PDFs.")

    else:
        number_of_cards = st.slider(
            "Number of flashcards",
            min_value=5,
            max_value=20,
            value=10,
            disabled=bool(st.session_state.flashcards)
        )

        if st.button(
            "✨ Generate Flashcards",
            disabled=bool(st.session_state.flashcards)
        ):
            try:
                with st.spinner("Creating flashcards..."):
                    cards = generate_flashcards(number_of_cards)

                    st.session_state.flashcards = cards
                    st.session_state.flashcard_index = 0
                    st.session_state.flashcard_revealed = False

                st.rerun()

            except Exception as error:
                st.error(f"Flashcard error: {error}")

        cards = st.session_state.flashcards

        if cards:
            total = len(cards)
            index = st.session_state.flashcard_index
            current_card = cards[index]

            st.progress((index + 1) / total)

            st.write(f"Card {index + 1} of {total}")

            st.divider()

            st.markdown("### ❓ Question")

            st.info(current_card["question"])

            if st.session_state.flashcard_revealed:
                st.markdown("### 💡 Answer")
                st.success(current_card["answer"])
            else:
                if st.button("👀 Reveal Answer"):
                    st.session_state.flashcard_revealed = True
                    st.rerun()

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                if st.button(
                    "⬅️ Previous",
                    disabled=(index == 0)
                ):
                    st.session_state.flashcard_index -= 1
                    st.session_state.flashcard_revealed = False
                    st.rerun()

            with col2:
                if st.button(
                    "Next ➡️",
                    disabled=(index == total - 1)
                ):
                    st.session_state.flashcard_index += 1
                    st.session_state.flashcard_revealed = False
                    st.rerun()

            if st.button("⬇️ Download Flashcards"):
                flashcard_text = "# IntelliAssist AI Flashcards\n\n"

                for i, card in enumerate(cards, start=1):
                    flashcard_text += (
                        f"## Card {i}\n"
                        f"**Question:** {card['question']}\n\n"
                        f"**Answer:** {card['answer']}\n\n"
                    )

                st.download_button(
                    "Download Markdown File",
                    data=flashcard_text,
                    file_name="IntelliAssist_Flashcards.md",
                    mime="text/markdown"
                )

            if st.button("🔄 Generate New Flashcards"):
                st.session_state.flashcards = []
                st.session_state.flashcard_index = 0
                st.session_state.flashcard_revealed = False
                st.rerun()
# FOOTER
st.divider()
st.caption("IntelliAssist AI | Powered by Google Gemini")