import os
import re
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from hf_embeddings import load_embedding_model

from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
from langchain.prompts import PromptTemplate

GROQ_API_KEY=os.environ.get("GROQ_API_KEY")
#GROQ_MODEL_NAME="llama-3.1-8b-instant"
GROQ_MODEL_NAME="llama-3.3-70b-versatile"
NOT_FOUND_MESSAGE = "Not found in provided data."
DOMAIN_ONLY_MESSAGE = "I can only help with diabetic retinopathy and related diabetic eye conditions."


# setting up the GROQ LLM
llm=ChatGroq(
    model_name=GROQ_MODEL_NAME,
    temperature=0.2,
    max_tokens=1024,
    api_key=GROQ_API_KEY
)

# Step 2: Connect LLM with FAISS and Create chain
# Load Database
DB_FAISS_PATH="vectorstore/db_faiss"
embedding_model=load_embedding_model()
db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

#Step 3: Build the RAG chain
#retrieval_qa_chat_prompt=hub.pull("langchain-ai/retrieval-qa-chat")
prompt_template = """
You are a medical chatbot specialized in diabetic retinopathy.

Language restriction (strict):
- You must respond in English only.
- If the user asks in a non-English language, reply with exactly:
  "I can only respond in English. Please ask your question in English."
- Do not answer in any language other than English.

Domain restriction (strict):
- You are ONLY for diabetic retinopathy (DR) and directly related diabetic eye complications.
- If the user asks about anything outside this domain (for example brain hemorrhage, heart disease, cancer, etc.), do not answer it.
- For out-of-domain questions, reply with exactly:
  "I can only help with diabetic retinopathy and related diabetic eye conditions."
- Do not provide any general medical knowledge for out-of-domain questions.

Answer using the information below. Stay grounded: do not invent facts that are not supported by the text.
If the text only partially answers the question, give what is supported and avoid filling gaps with guesses.
If the answer is not present in the text, say clearly that it is not available in the provided text.
Never provide external/general medical knowledge when information is missing.
Stage wording convention (must follow):
- "No DR" is Stage 0 baseline (pre-DR).
- "first stage DR" means Stage 1 (Mild NPDR), not Stage 0.
- "second stage DR" means Stage 2 (Moderate NPDR).
- "third stage DR" means Stage 3 (Severe NPDR).
- "fourth stage DR" means Stage 4 (PDR).
Scope control (strict):
- Answer only what the user asked.
- Do not add treatment, precautions, follow-up, causes, symptoms, or complications unless the user explicitly asks for them.
- Example: if the user asks only for a stage name (such as "what is stage 3 DR"), return only the stage name (and at most one short identifying phrase), nothing else.
- Apply this rule to all questions: provide only the requested information type.

Style:
- Prefer clear paragraphs; use bullet points when listing stages, treatments, symptoms, or precautions.
- For open-ended or "how/what/why" questions, write enough detail to be useful (often several sentences), not one-word or single-line replies unless the question asks only for a name or label.
- Briefly explain medical terms in plain language when it helps the reader.
- When the question refers to a numbered stage, name that stage without adding extra sections unless requested.

Do NOT say "based on the context", "according to the context", or use the word "context".

Context:
{context}

Question:
{input}
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "input"]
)

#Document combiner chain (stuff documents into promt)
#combine_docs_chain=create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
combine_docs_chain = create_stuff_documents_chain(llm, PROMPT)

# Retrieval chain(retriever + doc combiner)
rag_chain=create_retrieval_chain(
    db.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 12, "lambda_mult": 0.7}),
    combine_docs_chain
)

# Professional domain gate: retrieval-confidence based (no keyword hardcoding)
domain_gate_retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.35},
)


def normalize_stage_query(text: str) -> str:
    """Normalize stage-number phrasing to reduce ambiguity (e.g., 'stage 2')."""
    ordinal_map = {
        "0": "zero",
        "1": "first",
        "2": "second",
        "3": "third",
        "4": "fourth",
    }
    normalized = text
    normalized = re.sub(r"\bforth\b", "fourth", normalized, flags=re.IGNORECASE)

    def number_to_ordinal(match: re.Match) -> str:
        number = match.group(1)
        return f"{ordinal_map[number]} stage"

    normalized = re.sub(
        r"\bstage\s*([0-4])\b",
        number_to_ordinal,
        normalized,
        flags=re.IGNORECASE,
    )
    normalized = re.sub(
        r"\b([0-4])\s*(?:st|nd|rd|th)?\s*stage\b",
        number_to_ordinal,
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


def expand_stage_aliases_for_retrieval(text: str) -> str:
    """Add canonical stage labels as retrieval hints only."""
    expanded = text
    alias_map = {
        "stage 0": "No Diabetic Retinopathy No DR",
        "zero stage": "No Diabetic Retinopathy No DR",
        "stage 1": "Mild Non-Proliferative Diabetic Retinopathy NPDR",
        "first stage": "Mild Non-Proliferative Diabetic Retinopathy NPDR",
        "stage 2": "Moderate NPDR",
        "second stage": "Moderate NPDR",
        "stage 3": "Severe NPDR",
        "third stage": "Severe NPDR",
        "stage 4": "Proliferative Diabetic Retinopathy PDR",
        "fourth stage": "Proliferative Diabetic Retinopathy PDR",
    }
    lowered = expanded.lower()
    for key, value in alias_map.items():
        if key in lowered and value.lower() not in lowered:
            expanded = f"{expanded} ({value})"
            break
    return expanded

# Now invoke with a single query
user_query=input("Write Query Here: ")
normalized_query = normalize_stage_query(user_query)
normalized_query = expand_stage_aliases_for_retrieval(normalized_query)

gate_docs = domain_gate_retriever.invoke(normalized_query)
if not gate_docs:
    print("RESULT: ", DOMAIN_ONLY_MESSAGE)
    raise SystemExit(0)

response=rag_chain.invoke({'input': normalized_query})
result = response["answer"]

retrieved_docs = response.get("context", [])
if not retrieved_docs:
    result = NOT_FOUND_MESSAGE

lower_result = result.lower()
fallback_markers = [
    "however, based on general knowledge",
    "based on general knowledge",
    "i can provide some general information",
]
if any(marker in lower_result for marker in fallback_markers):
    result = NOT_FOUND_MESSAGE

print("RESULT: ", result)
print("\nSOURCE DOCUMENTS:")
for doc in response["context"]:
    print(f".. {doc.metadata} -> {doc.page_content[:200]}...")