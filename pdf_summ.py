import streamlit as st
import requests
from pypdf import PdfReader
import tempfile

# -----------------------------
# HUGGINGFACE API CONFIG
# -----------------------------
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Access your secret
HF_TOKEN = os.getenv("MY_API_TOKEN")
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
API_URL = "https://router.huggingface.co/v1/chat/completions"

headers = {"Authorization": f"Bearer {HF_TOKEN}"}

# -----------------------------
# FUNCTIONS
# -----------------------------


def call_llama_api(prompt, tokens=300):
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": tokens
    }

    resp = requests.post(API_URL, headers=headers, json=payload)

    if resp.status_code != 200:
        return f"API ERROR {resp.status_code}: {resp.text}"

    data = resp.json()

    # ✔ Correct way to extract text from HF router (OpenAI format)
    try:
        return data["choices"][0]["message"]["content"]
    except:
        return str(data)


def extract_text(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text

def chunk_text(text, chunk_size=1800):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

def summarize_chunk(chunk):
    prompt = f"Summarize the following text clearly and briefly:\n\n{chunk}\n\nSummary:"
    output = call_llama_api(prompt)
    if "Summary:" in output:
        return output.split("Summary:")[-1].strip()
    return output

def final_summary(summaries):
    combined = "\n".join(summaries)
    prompt = f"Combine the following partial summaries into ONE final clear summary:\n\n{combined}\n\nFinal Summary:"
    output = call_llama_api(prompt, tokens=400)
    if "Final Summary:" in output:
        return output.split("Final Summary:")[-1].strip()
    return output


# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("📄 PDF Summarizer — Llama 3 Instruct (HuggingFace API)")
st.write("Upload a PDF file and get a clean summary.")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    with st.spinner("Extracting text..."):
        text = extract_text(uploaded_file)

    chunks = chunk_text(text)

    chunk_summaries = []

    with st.spinner("Summarizing chunks..."):
        for c in chunks:
            chunk_summaries.append(summarize_chunk(c))

    with st.spinner("Creating final summary..."):
        summary = final_summary(chunk_summaries)

    st.subheader("📌 Final Summary:")
    st.write(summary)
