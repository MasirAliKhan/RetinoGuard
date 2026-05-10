"""HuggingFace embedding loader: prefer local cache so DNS/firewall outages do not break the app."""

from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model() -> HuggingFaceEmbeddings:
    """
    Try local cache first (no Hugging Face Hub calls). If the model was never
    downloaded, fall back to a normal load (requires network).
    """
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
