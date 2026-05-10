# RetinoGuard

RetinoGuard is a diabetic retinopathy assistant with:
- FastAPI backend for image upload, model inference, and clinical Q&A
- React frontend in `frontend/clarity-vision-assistant`
- RAG chatbot powered by FAISS + LangChain + Groq

## Environment
- Python 3.9+ recommended
- Install dependencies:
  ```
  python -m venv .venv
  .venv\Scripts\activate  # Windows
  pip install -r requirements.txt
  ```

## Runtime Files Required
- Inference checkpoint: `outputs/retclip_train_6/best_model.pt` (or another checkpoint path you pass)
- Vector database: `vectorstore/db_faiss/index.faiss` and `vectorstore/db_faiss/index.pkl`
- Environment variables in `.env` (for example `GROQ_API_KEY`)

## Run Backend
Start the API server from project root:
```
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:
```
http://127.0.0.1:8000/api/health
```

## Run Frontend
From `frontend/clarity-vision-assistant`:
```
npm install
npm run dev -- --host 0.0.0.0 --port 5174
```

## CLI Inference (optional)
Run direct model inference without the web app:
```
python inference.py ^
  --checkpoint outputs\retclip_train_6\best_model.pt ^
  --image path\to\image.jpg ^
  --device cuda
```

Other options:
- Directory: `--directory path\to\images`
- Class directory: `--class_dir path\to\dataset\test\3`
- Save predictions: `--output predictions.json`

## Notes
- Runtime inference is checkpoint-only and does not require `ret-clip.pt`.
- For deployment, keep large model/checkpoint artifacts outside git when needed.

