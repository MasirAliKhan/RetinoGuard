import glob
import hashlib
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util

# Allow importing existing project modules from repository root.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference import RetCLIPInference
from medibot import (
    ENGLISH_ONLY_MESSAGE,
    NOT_FOUND_MESSAGE,
    append_confidence_disclaimer,
    append_followup_timing_question,
    enrich_followup_query,
    expand_casual_symptoms_for_retrieval,
    expand_stage_aliases_for_retrieval,
    get_combine_docs_chain,
    get_llm,
    get_rag_chain,
    is_non_english_input,
    is_roman_urdu_input,
    normalize_stage_query,
    requests_non_english_response,
    triage_level,
)

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

app = FastAPI(title="RetinoGuard API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_inference_cache: Dict[str, RetCLIPInference] = {}
_uploaded_files: Dict[str, Dict[str, str]] = {}
_fundus_guard_model: Optional[SentenceTransformer] = None


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str


class InferenceRequest(BaseModel):
    upload_id: str
    checkpoint_path: Optional[str] = None


class QueryGenerationRequest(BaseModel):
    message: str


def _find_default_checkpoint() -> Optional[str]:
    env_override = os.environ.get("RETINOGUARD_CHECKPOINT_PATH", "").strip()
    if env_override and os.path.isfile(env_override):
        return env_override

    preferred_names = ["retclip_final", "retclip_train_6"]
    for name in preferred_names:
        preferred = os.path.join(str(ROOT_DIR), "outputs", name, "best_model.pt")
        if os.path.isfile(preferred):
            return preferred

    pattern = os.path.join(str(ROOT_DIR), "outputs", "*", "best_model.pt")
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None


def _list_available_checkpoints() -> list[str]:
    pattern = os.path.join(str(ROOT_DIR), "outputs", "*", "best_model.pt")
    return sorted(glob.glob(pattern))


def _validate_query(query: str) -> None:
    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="Invalid query. Please enter a message.")
    if len(query.strip()) < 3 or not re.search(r"[A-Za-z]", query):
        raise HTTPException(status_code=400, detail="Invalid query. Please enter a meaningful message.")


def _validate_image(upload: UploadFile) -> None:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid format. Allowed: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}",
        )


def _get_fundus_guard_model() -> SentenceTransformer:
    global _fundus_guard_model
    if _fundus_guard_model is None:
        # CLIP-style embedding model for image-text similarity guardrail.
        _fundus_guard_model = SentenceTransformer("clip-ViT-B-32")
    return _fundus_guard_model


def _is_fundus_image(image_path: str) -> bool:
    model = _get_fundus_guard_model()
    image = Image.open(image_path).convert("RGB")

    positive_prompts = [
        "retinal fundus photograph",
        "color fundus image of retina",
        "ophthalmology retinal scan",
        "diabetic retinopathy fundus photo",
    ]
    negative_prompts = [
        "chest xray image",
        "ct scan image",
        "mri brain scan",
        "skin lesion photo",
        "random natural scene photo",
        "document page screenshot",
        "selfie face photo",
    ]

    image_emb = model.encode(image, convert_to_tensor=True)
    pos_emb = model.encode(positive_prompts, convert_to_tensor=True)
    neg_emb = model.encode(negative_prompts, convert_to_tensor=True)

    pos_score = float(util.cos_sim(image_emb, pos_emb).max().item())
    neg_score = float(util.cos_sim(image_emb, neg_emb).max().item())

    # Guardrail: image must be closer to fundus prompts than non-fundus prompts.
    return pos_score >= 0.24 and (pos_score - neg_score) >= 0.03


def _create_upload_id(filename: str) -> str:
    payload = f"{filename}:{time.time()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _get_inference_model(checkpoint_path: str, device: str) -> RetCLIPInference:
    key = f"{checkpoint_path}:{device}"
    if key not in _inference_cache:
        _inference_cache[key] = RetCLIPInference(checkpoint_path=checkpoint_path, device=device)
    return _inference_cache[key]


def _run_rag_answer(user_query: str) -> str:
    _validate_query(user_query)

    if (
        is_non_english_input(user_query)
        or is_roman_urdu_input(user_query)
        or requests_non_english_response(user_query)
    ):
        return ENGLISH_ONLY_MESSAGE

    level = triage_level(user_query)
    rag_chain = get_rag_chain()

    expanded_prompt = enrich_followup_query(user_query)
    normalized_prompt = normalize_stage_query(expanded_prompt)
    normalized_prompt = expand_stage_aliases_for_retrieval(normalized_prompt)
    rag_input = expand_casual_symptoms_for_retrieval(normalized_prompt)

    response = _invoke_rag_with_fallback(rag_chain, rag_input)
    body = response.get("answer", "")
    retrieved_docs = response.get("context", [])
    if not retrieved_docs or not str(body).strip():
        body = NOT_FOUND_MESSAGE

    result = append_followup_timing_question(body, level, user_query)
    result = append_confidence_disclaimer(result, level)
    return result


def _is_rate_limit_error(err: Exception) -> bool:
    lowered = str(err).lower()
    return "429" in lowered or "rate limit" in lowered or "quota" in lowered


def _is_auth_error(err: Exception) -> bool:
    lowered = str(err).lower()
    return "401" in lowered or "invalid api key" in lowered or "invalid_api_key" in lowered


def _get_backup_keys() -> list[str]:
    keys = []
    for env_name in ("GROQ_API_KEY_BACKUP", "GROQ_API_KEY_BACKUP_2"):
        value = os.environ.get(env_name, "").strip()
        if value:
            keys.append(value)
    return keys


def _invoke_rag_with_fallback(rag_chain, rag_input: str):
    try:
        return rag_chain.invoke({"input": rag_input})
    except Exception as primary_err:
        if _is_auth_error(primary_err):
            raise HTTPException(
                status_code=401,
                detail="Invalid GROQ_API_KEY. Please update your .env with a valid key.",
            ) from primary_err

        if not _is_rate_limit_error(primary_err):
            raise

        backup_keys = _get_backup_keys()
        if not backup_keys:
            raise HTTPException(
                status_code=503,
                detail="Primary Groq key is rate-limited and no backup keys are configured.",
            ) from primary_err

        for backup_key in backup_keys:
            os.environ["GROQ_API_KEY"] = backup_key
            try:
                # Clear cached chains/LLM so retry uses the current backup key.
                get_llm.clear()
                get_combine_docs_chain.clear()
                get_rag_chain.clear()
            except Exception:
                pass

            try:
                retry_chain = get_rag_chain()
                return retry_chain.invoke({"input": rag_input})
            except Exception as backup_err:
                if _is_auth_error(backup_err) or _is_rate_limit_error(backup_err):
                    continue
                raise

        raise HTTPException(
            status_code=503,
            detail="Primary key and all backup Groq keys are unavailable. Please rotate keys or retry later.",
        ) from primary_err


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
def models() -> Dict[str, Any]:
    checkpoints = _list_available_checkpoints()
    default_checkpoint = _find_default_checkpoint()
    items = [
        {
            "id": f"model-{idx + 1}",
            "name": Path(path).parent.name,
            "checkpoint_path": path,
            "is_default": path == default_checkpoint,
        }
        for idx, path in enumerate(checkpoints)
    ]
    return {"models": items, "default_checkpoint_path": default_checkpoint}


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    answer = _run_rag_answer(payload.message)
    return ChatResponse(answer=answer)


@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...)) -> Dict[str, str]:
    _validate_image(file)
    suffix = Path(file.filename or "").suffix.lower() or ".png"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        contents = await file.read()
        tmp.write(contents)
        temp_file_path = tmp.name

    try:
        is_fundus = _is_fundus_image(temp_file_path)
    except Exception as e:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        raise HTTPException(
            status_code=503,
            detail=f"Fundus guardrail check unavailable: {str(e)}",
        )

    if not is_fundus:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is not recognized as a retinal fundus image. Please upload a valid fundus scan.",
        )

    upload_id = _create_upload_id(file.filename or "fundus")
    _uploaded_files[upload_id] = {"path": temp_file_path, "filename": file.filename or "fundus_image"}
    return {"upload_id": upload_id, "filename": file.filename or "fundus_image"}


@app.post("/api/inference")
def inference(payload: InferenceRequest) -> Dict[str, Any]:
    file_info = _uploaded_files.get(payload.upload_id)
    if not file_info:
        raise HTTPException(status_code=404, detail="Upload ID not found. Upload image again.")

    image_path = file_info["path"]
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="Uploaded file not found on server. Upload again.")

    resolved_checkpoint = payload.checkpoint_path or _find_default_checkpoint()
    if not resolved_checkpoint or not os.path.isfile(resolved_checkpoint):
        raise HTTPException(status_code=500, detail="No model checkpoint found. Train model or pass checkpoint_path.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _get_inference_model(resolved_checkpoint, device)
    result = model.predict_image(image_path)
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])

    return {
        "predicted_stage": result["predicted_label"],
        "confidence": result["confidence"],
        "probabilities": result["all_probabilities"],
        "upload_id": payload.upload_id,
    }


@app.post("/api/query-generation", response_model=ChatResponse)
def query_generation(payload: QueryGenerationRequest) -> ChatResponse:
    answer = _run_rag_answer(payload.message)
    return ChatResponse(answer=answer)

