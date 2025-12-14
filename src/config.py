"""
Deep Agent RAG Configuration
Deep Agentsライブラリを活用したハーネス構成のRAGシステム設定
"""

from pathlib import Path
import torch

# ===== Paths =====
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data" / "kasensabo_knowledge_base"
OUTPUT_DIR = ROOT_DIR / "output"
SRC_DIR = ROOT_DIR / "src"
MODELS_DIR = ROOT_DIR / "models"

# 出力ディレクトリ作成
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# ===== Document Processing =====
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MAX_DOCUMENT_LENGTH = 512

# ===== Models =====
# Naive RAG
NAIVE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ColBERT RAG
COLBERT_MODEL = "colbert-ir/colbertv2.0"
COLBERT_SAMPLE_RATIO = 0.5  # 50%サンプリング（速度重視）

# Selector Agent (LLM)
SELECTOR_MODEL = "elyza/ELYZA-japanese-Llama-2-7b"
SELECTOR_USE_LOCAL = False  # Ollama使用
SELECTOR_API_BASE = "http://localhost:11434"

# ===== Retrieval Settings =====
TOP_K_RETRIEVAL = 5

# ===== Deep Agents Settings =====
# ハーネス構成の設定
HARNESS_CONFIG = {
    "max_iterations": 3,
    "confidence_threshold": 0.75,
    "enable_feedback_loop": True,
    "enable_multi_agent": True,
}

# エージェント設定
AGENT_CONFIG = {
    "selector": {
        "type": "classification",
        "model": SELECTOR_MODEL,
        "temperature": 0.1,
    },
    "retriever": {
        "type": "hybrid",
        "naive_weight": 0.4,
        "colbert_weight": 0.6,
    },
    "generator": {
        "type": "llm",
        "model": "elyza",
        "max_tokens": 512,
    }
}

# ===== Question Dataset =====
FINE_GRAINED_QUESTIONS = 100  # 細かい粒度（具体的・数値的）
COARSE_GRAINED_QUESTIONS = 100  # 粗い粒度（概念的・抽象的）
TOTAL_QUESTIONS = FINE_GRAINED_QUESTIONS + COARSE_GRAINED_QUESTIONS

# ===== Logging =====
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# ===== Device Configuration =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===== Cache Settings =====
ENABLE_CACHE = True
CACHE_DIR = OUTPUT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True, parents=True)
