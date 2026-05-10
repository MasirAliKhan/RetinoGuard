import os
import re
import unicodedata
from typing import Optional

import streamlit as st

from hf_embeddings import load_embedding_model
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

DB_FAISS_PATH = "vectorstore/db_faiss"
ENGLISH_ONLY_MESSAGE = (
    "I can only respond in English. Please ask your question in English."
)
DOMAIN_ONLY_MESSAGE = (
    "That could still be important—especially with diabetes. You should get it checked."
)
NOT_FOUND_MESSAGE = (
    "I'm not fully sure, but it's best to get checked."
)

EMERGENCY_TRIAGE_REPLY = (
    "This could be a medical emergency. Seek immediate care."
)
URGENT_TRIAGE_PREFIX = "You should see an eye specialist soon."
ROUTINE_WELLNESS_NOTE = "Regular eye exams are important."
CONFIDENCE_DISCLAIMER = (
    "I may not be fully accurate, so it's best to confirm with a doctor."
)

# Emergency triggers (apply unless the message is clearly general education).
EMERGENCY_PHRASES = (
    "sudden vision loss",
    "lost my vision suddenly",
    "lost vision suddenly",
    "vision went away suddenly",
    "red curtain",
    "curtain over my vision",
    "curtain over vision",
    "flashes of light",
    "flash of light",
    "light flashes",
    "sudden increase in floaters",
    "suddenly more floaters",
    "sudden floaters",
    "shower of floaters",
)

CASUAL_VISION_MARKERS = (
    "bro ",
    " bro",
    "glitching",
    "glitch",
    "eyes bugging",
    "eyes acting weird",
    "vision weird",
    "seeing weird",
    "tripping",
)


def is_faq_style(text: str) -> bool:
    """General education questions should not trigger personal emergency triage."""
    t = text.strip().lower()
    return bool(
        re.match(
            r"^(what\b|why\b|how\b|when\b|who\b|define\b|explain\b|describe\b|list\b|outline\b|"
            r"tell me\b|give me\b|is\b|are\b|does\b|do\b|can\b|could\b|would\b|should\b|"
            r"name\b|compare\b|difference\b)\s",
            t,
        )
    )


def mentions_diabetes(text: str) -> bool:
    return bool(
        re.search(
            r"\b(diabetes|diabetic|type\s*1|type\s*2|t1d|t2d|blood sugar|glucose|a1c|hba1c)\b",
            text.lower(),
        )
    )


def has_blood_emergency_context(text: str) -> bool:
    lowered = text.lower()
    if "blood sugar" in lowered or "blood glucose" in lowered:
        return False
    return bool(
        re.search(
            r"\b(blood in (?:my )?eye|blood in (?:my )?vision|eye bleeding|bleeding (?:from|in) (?:the )?eye|"
            r"vitreous hemorrhage|hemorrhage.*eye|eye.*hemorrhage)\b",
            lowered,
        )
        or (re.search(r"\bblood\b", lowered) and re.search(r"\b(eye|eyes|vision|retina|vitreous)\b", lowered))
    )


def matches_emergency_triage(text: str) -> bool:
    if is_faq_style(text):
        return False
    lowered = text.lower()
    if has_blood_emergency_context(text):
        return True
    if "sudden" in lowered and re.search(
        r"\b(vision loss|lost vision|losing vision|went blind|blindness)\b",
        lowered,
    ):
        return True
    for phrase in EMERGENCY_PHRASES:
        if phrase in lowered:
            return True
    if "floater" in lowered or "floaters" in lowered:
        if "sudden" in lowered or "shower" in lowered:
            return True
    if "flashes" in lowered and ("floater" in lowered or "floaters" in lowered):
        return True
    return False


def has_urgent_symptom_signal(text: str) -> bool:
    lowered = text.lower()
    if matches_emergency_triage(text):
        return False
    urgent_tokens = [
        "blurry",
        "blurred",
        "blur",
        "floater",
        "floaters",
        "dark spot",
        "blind spot",
        "vision change",
        "changed vision",
        "double vision",
        "vision problem",
        "cant see",
        "can't see",
        "hard to see",
        "losing vision",
        "vision loss",
    ]
    if any(tok in lowered for tok in urgent_tokens):
        if "sudden" in lowered and "vision loss" in lowered:
            return False
        return True
    if re.search(
        r"\b(bro|glitching|glitch|tripping|eyes acting weird|vision weird|seeing weird)\b",
        lowered,
    ) and re.search(r"\b(eye|eyes|vision|see|seeing|sight)\b", lowered):
        return True
    return False


def is_likely_personal_concern(text: str) -> bool:
    lowered = text.lower()
    first_person = bool(
        re.search(r"\b(i|i'|i’m|i'm|im|my|me|we|our)\b", lowered)
    )
    casual = bool(
        re.search(
            r"\b(bro|glitching|glitch|tripping|eyes acting weird|vision weird|seeing weird)\b",
            lowered,
        )
    )
    return first_person or casual


def triage_level(text: str) -> Optional[str]:
    """
    Returns 'emergency', 'urgent', 'routine', or None.
    None means proceed as general educational RAG without a triage banner.
    """
    if matches_emergency_triage(text):
        return "emergency"
    lowered = text.lower()
    if is_faq_style(text):
        if re.search(
            r"\b(no symptoms|feel fine|nothing wrong|just curious|general check)\b",
            lowered,
        ):
            return "routine"
        return None
    personal = is_likely_personal_concern(text)
    if personal and has_urgent_symptom_signal(text):
        return "urgent"
    if personal and mentions_diabetes(text) and re.search(
        r"\b(symptom|hurt|pain|vision|floater|blur|see|eye)\b",
        lowered,
    ):
        return "urgent"
    if personal and re.search(
        r"\b(no symptoms|feel fine|no problems|nothing wrong)\b",
        lowered,
    ):
        return "routine"
    return None


def is_personal_symptom_report(text: str) -> bool:
    """Block stage-priority retrieval that could encourage symptom→stage answers."""
    if is_faq_style(text):
        return False
    lowered = text.lower()
    if not is_likely_personal_concern(text):
        return False
    return bool(
        re.search(
            r"\b(hurt|pain|ache|blur|floater|vision|see|seeing|sight|flashes|float|eye)\b",
            lowered,
        )
    )


def wants_deep_answer(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in (
            "in detail",
            "detailed",
            "deep dive",
            "comprehensive",
            "longer",
            "long answer",
            "everything about",
            "explain deeply",
            "full explanation",
            "elaborate",
            "more depth",
        )
    )


def expand_casual_symptoms_for_retrieval(text: str) -> str:
    lowered = text.lower()
    if any(m.strip() in lowered for m in CASUAL_VISION_MARKERS if m.strip()):
        if "diabet" not in lowered:
            return f"{text} (vision symptoms diabetic eye diabetic retinopathy)"
        return f"{text} (vision symptoms diabetic eye)"
    return text


def append_followup_timing_question(
    reply: str, triage: Optional[str], user_text: str
) -> str:
    if triage != "urgent":
        return reply
    lowered = user_text.lower()
    if re.search(r"\b(sudden|gradual|slowly|over time|for days|for weeks|chronic)\b", lowered):
        return reply
    return (
        f"{reply}\n\nAre these symptoms sudden or gradual? "
        "Either way, an in-person eye exam is how to know what’s going on."
    )


def append_confidence_disclaimer(reply: str, triage: Optional[str]) -> str:
    if triage == "emergency":
        return reply
    if CONFIDENCE_DISCLAIMER.lower() in reply.lower():
        return reply
    return f"{reply}\n\n{CONFIDENCE_DISCLAIMER}"


@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


@st.cache_resource
def get_vectorstore():
    embedding_model = get_embedding_model()
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True,
    )
    return db


@st.cache_resource
def get_llm():
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key or not groq_api_key.strip():
        raise RuntimeError(
            "Groq API key is missing. Add GROQ_API_KEY=your_key to your .env file."
        )

   # groq_model_name = "llama-3.1-8b-instant"
    groq_model_name = "llama-3.3-70b-versatile"
    return ChatGroq(
        model_name=groq_model_name,
        temperature=0.2,
        max_tokens=700,
        api_key=groq_api_key,
    )


@st.cache_resource
def get_rag_chain():
    vectorstore = get_vectorstore()
    combine_docs_chain = get_combine_docs_chain()
    rag_chain = create_retrieval_chain(
        vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 12, "lambda_mult": 0.7},
        ),
        combine_docs_chain,
    )
    return rag_chain


@st.cache_resource
def get_combine_docs_chain():
    llm = get_llm()
    prompt_template = """
    You are a supportive assistant focused on diabetic retinopathy (DR) and related diabetic eye topics.
    Sound human and clear—not like a textbook.

    Language (strict):
    - English only. If the user writes in another language, reply with exactly:
      "I can only respond in English. Please ask your question in English."

    Hard safety (never break these):
    - Never diagnose a stage or say the user "has" DR or "has" a specific stage.
    - Never map the user's symptoms to a DR stage or severity.
    - Never claim eye pain alone means DR, and never turn vague symptoms into a definite condition.
    - Avoid false certainty; use phrases like "could," "may," and "only an eye exam can confirm."
    - If the user describes possible emergency symptoms, do not reassure them away from urgent care
      (the app may already show an emergency message—stay consistent).

    Domain:
    - Prefer answers grounded in the provided text. If the text does not support a claim, say the detail
      is not in the materials and avoid inventing it.
    - For topics clearly outside diabetic eye care, reply with exactly:
      "That could still be important—especially with diabetes. You should get it checked."
    - In-domain includes how diabetes relates to eye disease and general DR education from the text.

    Safe answer shape (when giving medical-style information):
    1) Briefly acknowledge what they asked or the symptom topic.
    2) Say what it could mean in broad, non-diagnostic terms.
    3) Give a sensible action (often: eye exam / specialist), without sounding alarmist unless warranted.
    Example tone (not a script—adapt): "Blurred vision can happen in diabetes and may be related to eye changes.
    It's important to get your eyes checked to find the exact cause."
    If the user uses casual slang about vision (e.g. "glitching," "eyes acting weird"), treat it as a real vision
    concern—stay supportive, not dismissive.

    Length:
    - Default: at most 2–4 short lines unless the user clearly asks for depth
      (words like: "in detail," "explain deeply," "longer explanation," "comprehensive," "everything about").
    - If they ask for depth, you may use a short bullet list when listing stages or key points.

    Stages (when explaining classification, prefer this framing—ground details in the text when possible):
    "Diabetic retinopathy is classified as: Mild NPDR; Moderate NPDR; Severe NPDR;
    Proliferative DR (advanced stage with new blood vessels)."
    Do not tell the user which stage they are in.

    Uncertainty:
    - Where staging or severity might be implied, say only an eye exam can confirm.

    Do NOT say "based on the context," "according to the context," or use the word "context."

    Context:
    {context}

    Question:
    {input}
    """

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "input"],
    )

    return create_stuff_documents_chain(llm, prompt)


def is_non_english_input(text: str) -> bool:
    """Detect non-English input while tolerating invisible/control characters."""
    normalized = unicodedata.normalize("NFKC", text)
    total_letters = 0
    non_latin_letters = 0

    for ch in normalized:
        category = unicodedata.category(ch)
        if category in {"Cc", "Cf"}:
            continue
        if not ch.isalpha():
            continue

        total_letters += 1
        name = unicodedata.name(ch, "")
        if "LATIN" not in name:
            non_latin_letters += 1

    if total_letters == 0:
        return False
    return (non_latin_letters / total_letters) > 0.25


def is_roman_urdu_input(text: str) -> bool:
    """Detect common Roman Urdu/Punjabi patterns typed with Latin letters."""
    lowered = text.lower()
    tokens = re.findall(r"[a-z]+", lowered)
    if not tokens:
        return False

    roman_urdu_markers = {
        "kya", "kiya", "kia", "hy", "hai", "hain", "ka", "ki", "ke",
        "mujhe", "mujhy", "mera", "meri", "mein", "main", "aur", "nahi",
        "kyun", "kese", "kesy", "batain", "batao", "btao", "iska", "iskae",
        # Common Roman Punjabi markers
        "da", "de", "di", "gal", "menu", "mainu", "tusi", "kive", "kida",
        "daso", "dasso", "ve", "te", "kiwe", "kinj", "mende", "mendy", "tou",
    }
    hit_count = sum(1 for tok in tokens if tok in roman_urdu_markers)
    return hit_count >= 2


def requests_non_english_response(text: str) -> bool:
    """Detect explicit requests to answer in non-English languages."""
    lowered = text.lower()
    patterns = [
        r"\bin\s+urdu\b",
        r"\bin\s+hindi\b",
        r"\bin\s+punjabi\b",
        r"\bin\s+arabic\b",
        r"\bin\s+pashto\b",
        r"\burdu\s+mein\b",
        r"\bhindi\s+mein\b",
        r"\bpunjabi\s+mein\b",
    ]
    return any(re.search(pat, lowered) for pat in patterns)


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
    # Common typing mistakes for "stage"
    normalized = re.sub(r"\bsatge\b", "stage", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bstgae\b", "stage", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bstaeg\b", "stage", normalized, flags=re.IGNORECASE)
    # Common typing mistakes for "symptoms"
    normalized = re.sub(r"\bsymtomptoms\b", "symptoms", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bsymtomps\b", "symptoms", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bsymtoms\b", "symptoms", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bsymptomps\b", "symptoms", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bsymtptoms\b", "symptoms", normalized, flags=re.IGNORECASE)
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
    """
    Add canonical stage labels as retrieval hints only.
    This improves recall for numbered stage questions without hardcoding answers.
    """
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


def extract_stage_reference(text: str):
    """Extract a stage reference phrase from a query, if present."""
    lowered = text.lower()
    patterns = [
        r"\b(first|second|third|fourth)\s*stage\b",
        r"\bstage\s*(1|2|3|4)\b",
        r"\b(1st|2nd|3rd|4th)\s*stage\b",
        r"\b(mild npdr|moderate npdr|severe npdr|pdr)\b",
        r"\b(proliferative diabetic retinopathy)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, lowered, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def is_stage_section_query(text: str) -> bool:
    lowered = text.lower()
    has_stage = (
        extract_stage_reference(lowered) is not None
        or any(x in lowered for x in [" stage ", "stage ", "npdr", "pdr"])
    )
    asks_section = any(x in lowered for x in ["treatment", "treat", "precaution", "feature", "symptom", "sign"])
    return has_stage and asks_section


def get_stage_word(text: str):
    lowered = text.lower()
    match = re.search(r"\b(zero|first|second|third|fourth)\s*stage\b", lowered)
    if match:
        return match.group(1)
    return None


def get_stage_number_from_word(stage_word: str):
    mapping = {"zero": "0", "first": "1", "second": "2", "third": "3", "fourth": "4"}
    return mapping.get(stage_word)


def is_stage_query(text: str) -> bool:
    """Any query that refers to a numbered DR stage."""
    return get_stage_word(text) is not None


def answer_with_stage_priority(normalized_prompt: str):
    """
    Fallback path: prioritize canonical stage file when stage-section questions are asked.
    This keeps PDF support but reduces stage-answer misses.
    """
    vectorstore = get_vectorstore()
    combine_docs_chain = get_combine_docs_chain()
    stage_word = get_stage_word(normalized_prompt)
    stage_num = get_stage_number_from_word(stage_word) if stage_word else None

    section_hint = ""
    allowed_stage_sources = {"Stages of Diabetic Retinopathy.txt"}
    lowered = normalized_prompt.lower()
    if "precaution" in lowered:
        section_hint = "Precautions"
    elif "treatment" in lowered or "treat" in lowered:
        section_hint = "Treatment"
    elif any(x in lowered for x in ["symptom", "symptoms", "sign", "clinical presentation"]):
        section_hint = "Symptoms"
        allowed_stage_sources.add("Symptoms of Diabetic Retinopathy.txt")
    elif "feature" in lowered:
        section_hint = "Features"

    focused_query = normalized_prompt
    if stage_word and section_hint:
        focused_query = f"{normalized_prompt} Stage {stage_num} {section_hint}"
    elif stage_word:
        focused_query = f"{normalized_prompt} Stage {stage_num}"

    candidates = vectorstore.similarity_search(focused_query, k=40)
    stage_docs = [
        d for d in candidates
        if any(src in d.metadata.get("source", "") for src in allowed_stage_sources)
    ]
    if not stage_docs:
        return None

    # Extra precision: keep chunks that mention the requested stage/section when possible.
    if stage_word:
        stage_anchor = f"stage {stage_num}"
        targeted = [
            d for d in stage_docs
            if stage_anchor in d.page_content.lower()
        ]
        if targeted:
            stage_docs = targeted

    if section_hint:
        targeted = [
            d for d in stage_docs
            if section_hint.lower() in d.page_content.lower()
        ]
        if targeted:
            stage_docs = targeted

    # Keep a small focused set of top stage docs.
    result = combine_docs_chain.invoke(
        {"context": stage_docs[:8], "input": normalized_prompt}
    )
    return result


def enrich_followup_query(prompt: str) -> str:
    """
    Add prior stage reference to follow-up intent questions
    (e.g., "and what are the precautions?").
    """
    lowered = prompt.lower()
    has_stage = extract_stage_reference(prompt) is not None
    asks_detail = any(
        token in lowered
        for token in ["treatment", "treat", "precaution", "features", "symptom", "sign"]
    )
    is_followup_style = bool(
        re.search(r"\b(this|that|it)\b", lowered) or lowered.strip().startswith("and ")
    )
    previous_stage = st.session_state.get("last_stage_reference")

    if asks_detail and not has_stage and is_followup_style and previous_stage:
        return f"{prompt.strip()} for {previous_stage}"
    return prompt


def warm_up_once():
    """Load cached RAG resources once per session; no sidebar or spinner."""
    if st.session_state.get("_warmed_up", False):
        return
    _ = get_rag_chain()
    try:
        llm = get_llm()
        llm.invoke("Reply with the single word: ready")
    except Exception:
        pass
    st.session_state["_warmed_up"] = True


def main():
    st.set_page_config(page_title="Ask Chatbot!", layout="centered")
    st.title("Diabetic Retinopathy CHATBOT")

    warm_up_once()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    prompt = st.chat_input("Pass your prompt here")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        if (
            is_non_english_input(prompt)
            or is_roman_urdu_input(prompt)
            or requests_non_english_response(prompt)
        ):
            st.chat_message("assistant").markdown(ENGLISH_ONLY_MESSAGE)
            st.session_state.messages.append(
                {"role": "assistant", "content": ENGLISH_ONLY_MESSAGE}
            )
            return

        try:
            level = triage_level(prompt)
            if level == "emergency":
                st.chat_message("assistant").markdown(EMERGENCY_TRIAGE_REPLY)
                st.session_state.messages.append(
                    {"role": "assistant", "content": EMERGENCY_TRIAGE_REPLY}
                )
                return

            rag_chain = get_rag_chain()

            expanded_prompt = enrich_followup_query(prompt)
            normalized_prompt = normalize_stage_query(expanded_prompt)
            normalized_prompt = expand_stage_aliases_for_retrieval(normalized_prompt)
            rag_input = expand_casual_symptoms_for_retrieval(normalized_prompt)
            if wants_deep_answer(prompt):
                rag_input = (
                    f"{rag_input}\n\n(User requested a detailed explanation; "
                    "you may go beyond 2–4 lines if needed.)"
                )

            current_stage = extract_stage_reference(normalized_prompt)
            if current_stage:
                st.session_state["last_stage_reference"] = current_stage

            prefix_parts = []
            if level == "urgent":
                prefix_parts.append(URGENT_TRIAGE_PREFIX)
            elif level == "routine":
                prefix_parts.append(ROUTINE_WELLNESS_NOTE)
            prefix = ""
            if prefix_parts:
                prefix = "\n\n".join(prefix_parts) + "\n\n"

            use_stage_priority = (
                is_stage_query(normalized_prompt)
                and not is_personal_symptom_report(prompt)
            )
            if use_stage_priority:
                focused = answer_with_stage_priority(rag_input)
                if focused:
                    body = focused
                else:
                    response = rag_chain.invoke({"input": rag_input})
                    body = response["answer"]
                    retrieved_docs = response.get("context", [])
                    if not retrieved_docs:
                        body = NOT_FOUND_MESSAGE
            else:
                response = rag_chain.invoke({"input": rag_input})
                body = response["answer"]
                retrieved_docs = response.get("context", [])
                if not retrieved_docs:
                    body = NOT_FOUND_MESSAGE

            if not str(body).strip():
                body = NOT_FOUND_MESSAGE

            result = f"{prefix}{body}" if prefix else body
            result = append_followup_timing_question(result, level, prompt)
            result = append_confidence_disclaimer(result, level)

            st.chat_message("assistant").markdown(result)
            st.session_state.messages.append({"role": "assistant", "content": result})

        except Exception as e:
            err = str(e).lower()
            if "401" in err or "unauthorized" in err or "api_key" in err or "api key" in err:
                st.error(
                    "**Groq API authentication failed.** Check that `GROQ_API_KEY` in your `.env` is correct and valid. "
                    "Get or regenerate a key at https://console.groq.com"
                )
            elif "429" in err or "rate" in err or "limit" in err:
                st.error(
                    "**Groq rate limit reached.** Wait a minute and try again, or check your quota at "
                    "https://console.groq.com"
                )
            else:
                st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
