from pathlib import Path
import chromadb

from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

# OpenAI API Key must be set in environment variable:
#   OPENAI_API_KEY
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

Settings.llm = OpenAI(model="gpt-4.1-mini")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")

# ====== 設定 ======
REPO_DIR = Path(r"C:\workspace\wukong-glulam-quality-label-system-web")   # ★ここを変更（Git repoのルート）
PERSIST_DIR = Path("./rag_chroma")        # インデックス保存先

INCLUDE_EXTS = {
    ".js", ".ts", ".java", 

    # Backend / Frontend Code
    ".php",        # PHP / Laravel
    ".js", ".jsx", # JavaScript / React
    ".ts", ".tsx", # TypeScript / Vue / React
    ".vue",        # Vue SFC
    ".blade.php",  # Laravel Blade
    ".json",
    ".yaml", ".yml",
    ".env.example",

    # Text documents
    ".md",
    ".txt",
    ".rst",
    ".adoc",

    # DB / Infra
    ".sql",
    ".tf",
    ".tfvars",
    ".dockerfile",
    ".dockerignore",
    ".env.example",
    ".ini",
    ".conf",

    # Binary documents (PoC only)
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".xls",
    ".csv"

}

EXCLUDE_DIRS = {
    ".git", "node_modules", "dist", "build", "target", ".venv", "venv",
    "__pycache__", ".idea", ".vscode",
    "vendor",                 # Composer依存（最重要）
    "bootstrap/cache",        # Laravelキャッシュ
    "storage",                # ログ・キャッシュ・ファイル
    "public/storage",         # シンボリックリンク先
    "tests",                  # テストコード（PoCでは外す）
    "database/migrations",    # マイグレーション（状況次第）
    "database/seeders",
    "coverage",               # カバレッジ
    ".cache",
    ".parcel-cache",
    ".eslintcache",
    ".stylelintcache",
    ".DS_Store",
    "Thumbs.db",

    # generated artifacts
    "storage/framework",
    "storage/logs",

    # optional (static assets / noise)
    "public/fonts",
}

# ====== ファイル収集 ======
def iter_files(root: Path):
    for p in root.rglob("*"):
        if p.is_dir():
            continue
        if any(part in EXCLUDE_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in INCLUDE_EXTS:
            yield p


def load_documents(repo_dir: Path):
    docs = []
    for f in iter_files(repo_dir):
        # 進捗ログ
        print(f"Reading: {f}")

        text = f.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            continue
        docs.append(Document(text=text, metadata={"path": str(f.relative_to(repo_dir))}))

    print(f"Total documents loaded: {len(docs)}")
    return docs

# def load_documents(repo_dir: Path):
#     docs = []
#     for f in iter_files(repo_dir):
#         text = f.read_text(encoding="utf-8", errors="ignore")
#         if not text.strip():
#             continue
#         docs.append(Document(text=text, metadata={"path": str(f.relative_to(repo_dir))}))
#     return docs

# ====== インデックス作成 or ロード ======
def build_or_load_index():
    Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=120)

    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    collection = client.get_or_create_collection("repo_rag")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 既に保存済みならロード
    if PERSIST_DIR.exists() and any(PERSIST_DIR.iterdir()):
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
        )

    # 初回は作る
    docs = load_documents(REPO_DIR)
    print(f"Loaded {len(docs)} documents. Building index...")
    return VectorStoreIndex.from_documents(docs, storage_context=storage_context)

# ====== 実行 ======
index = build_or_load_index()
qe = index.as_query_engine(similarity_top_k=100)

while True:
    q = input("\nQuestion (or 'exit'): ").strip()
    if q.lower() in {"exit", "quit"}:
        break

    res = qe.query(q)
    print("\n--- Answer ---")
    print(res)

    # 根拠（上位3件）
    try:
        print("\n--- Sources (top 3) ---")
        for sn in res.source_nodes[:3]:
            path = sn.node.metadata.get("path")
            snippet = sn.node.text[:200].replace("\n", " ")
            print(f"- {path}: {snippet} ...")
    except Exception:
        pass
