from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel
from pymongo import MongoClient
from datetime import datetime
from huggingface_hub import hf_hub_download
from ctransformers import AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import faiss, pickle, numpy as np, os, time

# ── Init ─────────────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)
app     = FastAPI(title="Indian Legal Assistant API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── MongoDB ───────────────────────────────────────────────────────────────────
mongo = MongoClient(os.environ["MONGO_URI"])
db    = mongo["legal_assistant"]
logs  = db["query_logs"]

# ── Load model + RAG on startup ───────────────────────────────────────────────
REPO_ID = "Ashura7/indian-legal-assistant"

SYSTEM_PROMPT_RAG = (
    "You are a helpful Indian legal assistant. "
    "Answer the question using the relevant law sections below. "
    "Cite section numbers where applicable.\n\nRelevant Law:\n{context}"
)

print("Loading GGUF model...")
gguf_path = hf_hub_download(repo_id=REPO_ID, filename="indian-legal-q4km.gguf")
llm = AutoModelForCausalLM.from_pretrained(
    REPO_ID,
    model_file="indian-legal-q4km.gguf",
    model_type="qwen2",
)
print("Model loaded!")

print("Loading RAG...")
embedder    = SentenceTransformer("all-MiniLM-L6-v2")
index_path  = hf_hub_download(repo_id=REPO_ID, filename="rag/legal_index.faiss")
corpus_path = hf_hub_download(repo_id=REPO_ID, filename="rag/corpus.pkl")
index       = faiss.read_index(index_path)
with open(corpus_path, "rb") as f:
    LEGAL_CORPUS = pickle.load(f)
print(f"RAG ready: {index.ntotal} vectors")

# ── Schema ────────────────────────────────────────────────────────────────────
class Question(BaseModel):
    question: str

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow()}

@app.post("/ask")
@limiter.limit("10/minute")
async def ask(request: Request, body: Question):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    start = time.time()

    query_vec = embedder.encode([body.question], convert_to_numpy=True)
    _, I      = index.search(query_vec, 3)
    context   = "\n".join([f"- {LEGAL_CORPUS[i]}" for i in I[0]])
    prompt    = (
        f"<|im_start|>system\n{SYSTEM_PROMPT_RAG.format(context=context)}<|im_end|>\n"
        f"<|im_start|>user\n{body.question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    answer  = llm(prompt, max_new_tokens=300, temperature=0.7, repetition_penalty=1.1)
    latency = round(time.time() - start, 2)

    logs.insert_one({
        "question":  body.question,
        "answer":    answer,
        "latency":   latency,
        "timestamp": datetime.utcnow(),
    })

    return {"answer": answer, "latency": latency}

@app.get("/history")
def history(limit: int = 10):
    recent = list(logs.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit))
    return {"history": recent}