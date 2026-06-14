import json
import math
import random
import re
import os
from pathlib import Path
import fitz
from langchain_core.documents import Document as LCDocument
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import config

# Mute telemetry spam
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# ── Step 1: Load PDFs ─────────────────────────────────
print("Loading PDFs...")
docs = []
for p in Path("data/raw").glob("*.pdf"):
    pdf = fitz.open(str(p))
    for page_num, page in enumerate(pdf): # type: ignore
        text = page.get_text().strip()
        if not text:
            continue
        docs.append(LCDocument(
            page_content=text,
            metadata={"source": p.name, "page": page_num + 1}
        ))

if not docs:
    raise ValueError("No text found. Upload PDFs to data/raw/")
print(f"Loaded {len(docs)} pages.")

# ── Step 2: Setup LLM ─────────────────────────────────
print(f"Setting up LLM ({config.GEN_MODEL})...")
llm = ChatOllama(model=config.GEN_MODEL, temperature=0.4)

prompt = ChatPromptTemplate.from_template("""
Given the following context from a document, generate one specific question and its answer based strictly on this text.
Respond in this exact JSON format with no extra text:
{{"question": "...", "answer": "..."}}

Context:
{context}
""")

chain = prompt | llm | StrOutputParser()

# ── Step 3: Select pages ──────────────────────────────
random.seed(42)
random.shuffle(docs)
selected = docs[:config.TESTSET_SIZE] if config.TESTSET_SIZE <= len(docs) else random.choices(docs, k=config.TESTSET_SIZE)

print(f"Generating {config.TESTSET_SIZE} QA pairs...")

# ── Step 4: Generate QA pairs ─────────────────────────
records = []
skipped = 0

for i, doc in enumerate(selected):
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(selected)} done | saved={len(records)} skipped={skipped}")

    for attempt in range(2):
        try:
            # Truncate content to avoid model context overflow
            context_snippet = doc.page_content[:3000]
            raw = chain.invoke({"context": context_snippet})
            raw = raw.strip()

            # JSON extraction logic
            qa = None
            try:
                qa = json.loads(raw)
            except:
                match = re.search(r'\{[^{}]*"question"[^{}]*"answer"[^{}]*\}', raw, re.DOTALL)
                if match: qa = json.loads(match.group())
                else: raise ValueError("Invalid JSON format")

            records.append({
                "question": qa["question"],
                "answer": qa["answer"],
                "ground_truth": qa["answer"],
                "contexts": [doc.page_content],
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
            })
            break
        except Exception as e:
            if attempt == 1:
                print(f"  ⚠️ Q{i+1} failed: {e}")
                skipped += 1

# ── Step 5: Save ──────────────────────────────────────
Path(config.TESTSET_PATH).parent.mkdir(exist_ok=True)
json.dump(records, open(config.TESTSET_PATH, "w"), indent=2)

print(f"\n✅ Testset saved: {len(records)} pairs to {config.TESTSET_PATH}")