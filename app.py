# app.py
# Autism Support AI Assistant
# Decision-support only — NOT diagnosis or medical advice

import os
import io
import re
import hashlib
from typing import List, Dict

import streamlit as st
import matplotlib.pyplot as plt
from pypdf import PdfReader
import docx
from openai import OpenAI

# =============================
# STREAMLIT CONFIG
# =============================
st.set_page_config(
    page_title="Autism Support AI Assistant",
    page_icon="🧩",
    layout="wide"
)

st.markdown(
    """
    <h1 style="text-align:center;">🧩 Autism Support AI Assistant</h1>
    <p style="text-align:center; font-size:16px;">
    Evidence-informed decision-support tool for analyzing autism-related reports
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# =============================
# OPENAI CLIENT (SAFE INIT)
# =============================
def get_openai_client():
    api_key = None
    try:
        api_key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        st.error(
            "🔐 OpenAI API key not found.\n\n"
            "Add it via `.streamlit/secrets.toml` or environment variable `OPENAI_API_KEY`."
        )
        st.stop()

    return OpenAI(api_key=api_key)

client = get_openai_client()

CHAT_MODEL = "gpt-4o"
EMBED_MODEL = "text-embedding-3-large"

# =============================
# PRIVACY & SAFETY
# =============================
def redact_phi(text: str) -> str:
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", "[REDACTED_EMAIL]", text)
    text = re.sub(r"\b\d{10}\b", "[REDACTED_PHONE]", text)
    text = re.sub(
        r"\b\d{1,4}\s+\w+(\s\w+){0,3}\s+(street|st|road|rd|avenue|ave|lane|ln)\b",
        "[REDACTED_ADDRESS]",
        text,
        flags=re.IGNORECASE,
    )
    return text

def safety_scan(text: str) -> Dict[str, bool]:
    t = text.lower()
    return {
        "Self-harm indicators": any(k in t for k in ["suicide", "self-harm"]),
        "Abuse indicators": any(k in t for k in ["abuse", "neglect"]),
        "Severe aggression": any(k in t for k in ["violent", "attack"]),
    }

# =============================
# FILE EXTRACTION
# =============================
def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    data = uploaded_file.read()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if name.endswith(".docx"):
        doc = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")

    return ""

# =============================
# CHUNKING + EMBEDDINGS
# =============================
def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> List[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

@st.cache_data(show_spinner=False)
def embed_chunks(chunks: List[str], fingerprint: str):
    _ = fingerprint
    res = client.embeddings.create(
        model=EMBED_MODEL,
        input=chunks
    )
    return [r.embedding for r in res.data]

def similarity(a, b):
    return sum(x * y for x, y in zip(a, b))

def retrieve(query, chunks, embeddings, k=5):
    q_emb = client.embeddings.create(
        model=EMBED_MODEL,
        input=[query]
    ).data[0].embedding

    scored = [(chunks[i], similarity(q_emb, embeddings[i])) for i in range(len(chunks))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]

# =============================
# GPT FUNCTIONS
# =============================
def generate_analysis(report_text: str) -> str:
    system = (
        "You are a healthcare decision-support assistant for autism.\n"
        "NO diagnosis. NO medication advice. Professional language only.\n"
        "Base all insights strictly on the report."
    )

    user = f"""
Create a professional clinical-style support summary with these sections:

1. Executive Summary
2. Functional Profile
3. Support Needs
4. Suggested Non-Medical Strategies
5. Goal Ideas (SMART-style)
6. Caregiver-Friendly Summary
7. Safety & Limitations Notice

REPORT:
\"\"\"{report_text}\"\"\"
"""

    res = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
    )
    return res.choices[0].message.content

# =============================
# UI – SIDEBAR
# =============================
with st.sidebar:
    st.header("⚙️ Settings")
    redact = st.checkbox("Redact personal identifiers", value=True)
    top_k = st.slider("Evidence depth", 3, 8, 5)

    st.markdown("---")
    st.markdown(
        "🛡️ **Privacy Notice**  \nAvoid uploading real patient data without consent."
    )

# =============================
# MAIN FLOW
# =============================
st.subheader("📄 Upload Report")
uploaded = st.file_uploader(
    "Supported formats: PDF, DOCX, TXT",
    type=["pdf", "docx", "txt"]
)

if uploaded:
    text = extract_text(uploaded)
    if redact:
        text = redact_phi(text)

    # Safety
    st.subheader("🛡️ Safety Screening")
    risks = safety_scan(text)
    if any(risks.values()):
        st.warning("Potential safety-related language detected.")
        st.json(risks)
    else:
        st.success("No immediate risk indicators detected.")

    with st.expander("🔍 View extracted text"):
        st.text_area("Report Text", text, height=220)

    chunks = chunk_text(text)
    key_fp = hashlib.sha256(
        (os.getenv("OPENAI_API_KEY") or "").encode()
    ).hexdigest()
    embeddings = embed_chunks(chunks, key_fp)

    tab1, tab2 = st.tabs(["📊 Analysis", "💬 Ask Questions"])

    # =============================
    # ANALYSIS TAB
    # =============================
    with tab1:
        st.markdown("### 📊 Generate Professional Analysis")

        if st.button("Generate Analysis"):
            with st.spinner("Analyzing report…"):
                output = generate_analysis(text)

            st.markdown(output)

            # -------- GRAPH --------
            st.markdown("### 📈 Report Focus Overview")

            labels = [
                "Communication",
                "Social Interaction",
                "Sensory",
                "Behavior",
                "Learning"
            ]
            # simple heuristic counts
            scores = [
                text.lower().count("commun"),
                text.lower().count("social"),
                text.lower().count("sensory"),
                text.lower().count("behavior"),
                text.lower().count("learn")
            ]

            fig, ax = plt.subplots()
            ax.bar(labels, scores)
            ax.set_ylabel("Mentions in Report")
            ax.set_title("Key Functional Areas Referenced")

            st.pyplot(fig)

    # =============================
    # Q&A TAB
    # =============================
    with tab2:
        st.markdown("### 💬 Ask Questions About the Report")

        question = st.text_input("Enter your question")
        if st.button("Ask"):
            retrieved = retrieve(question, chunks, embeddings, top_k)
            evidence = [c for c, _ in retrieved]

            context = "\n\n".join(evidence)
            answer = client.chat.completions.create(
                model=CHAT_MODEL,
                temperature=0.25,
                messages=[
                    {"role": "system", "content": "Answer only from the report context. No diagnosis."},
                    {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"}
                ]
            ).choices[0].message.content

            st.markdown("#### ✅ Answer")
            st.markdown(answer)

else:
    st.info("⬆️ Upload a report to begin analysis.")

st.divider()
st.caption(
    "⚠️ Medical Disclaimer: This tool provides educational decision-support only. "
    "It does not diagnose or provide medical treatment advice."
)
