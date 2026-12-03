import io
import os
import re
import json
import numpy as np
from pypdf import PdfReader
from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL


class RAGService:
    def __init__(self, storage_dir: str = "rag_storage", embedding_model: str = "text-embedding-v4"):
        self.client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        self.embedding_model = embedding_model
        self.storage_dir = storage_dir
        self.chunks_path = os.path.join(storage_dir, "chunks.json")
        self.vectors_path = os.path.join(storage_dir, "vectors.npz")

        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None

        os.makedirs(self.storage_dir, exist_ok=True)
        self._load_cache()

    def _load_cache(self):
        """启动时自动加载本地已有知识库缓存"""
        if os.path.exists(self.chunks_path) and os.path.exists(self.vectors_path):
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            self.vectors = np.load(self.vectors_path)["vectors"]

    def _save_cache(self):
        """将当前知识库持久化到本地"""
        if self.chunks and self.vectors is not None:
            with open(self.chunks_path, "w", encoding="utf-8") as f:
                json.dump(self.chunks, f, ensure_ascii=False, indent=2)
            np.savez(self.vectors_path, vectors=self.vectors)

    def _split_text(self, text: str, chunk_size: int = 350, overlap: int = 60) -> list[str]:
        """优先按句末标点切分并保留重叠"""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{2,}", "\n", text).strip()
        if not text:
            return []

        units = [u.strip() for u in re.split(r"(?<=[。！？.!?\n])", text) if u.strip()]
        chunks, current = [], ""

        for unit in units:
            if len(unit) > chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                step = chunk_size - overlap
                for i in range(0, len(unit), step):
                    sub = unit[i:i + chunk_size].strip()
                    if sub:
                        chunks.append(sub)
                    if i + chunk_size >= len(unit):
                        break
                continue

            if len(current) + len(unit) + 1 <= chunk_size:
                current = f"{current}\n{unit}".strip() if current else unit
            else:
                if current:
                    chunks.append(current)
                prefix = current[-overlap:] if overlap > 0 and current else ""
                current = f"{prefix}\n{unit}".strip() if prefix else unit

        if current:
            chunks.append(current)
        return chunks

    def _get_embeddings(self, texts: list[str], batch_size: int = 10) -> np.ndarray:
        """分批调用 Embedding 接口（百炼单次上限 10 条）"""
        all_vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = self.client.embeddings.create(
                model=self.embedding_model,
                input=batch
            )
            all_vectors.extend([item.embedding for item in resp.data])
        return np.array(all_vectors, dtype=np.float32)

    def add_file(self, filename: str, file_bytes: bytes) -> dict:
        """解析上传的文件、切块、向量化并加入知识库"""
        ext = os.path.splitext(filename)[1].lower()
        new_chunks: list[dict] = []

        if ext in (".txt", ".md"):
            try:
                raw_text = file_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raw_text = file_bytes.decode("gbk", errors="ignore")
            for text in self._split_text(raw_text):
                new_chunks.append({"source": filename, "page": None, "text": text})

        elif ext == ".pdf":
            reader = PdfReader(io.BytesIO(file_bytes))
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                for text in self._split_text(page_text):
                    new_chunks.append({"source": filename, "page": page_num, "text": text})
        else:
            raise ValueError("目前仅支持上传 .pdf、.txt 和 .md 文件")

        if not new_chunks:
            raise ValueError("未能从文件中提取到文字（如果是纯图片扫描版 PDF 暂不支持）")

        new_vectors = self._get_embeddings([c["text"] for c in new_chunks])

        # 新增：如果知识库里已有同名文件，先剔除旧切片和旧向量，避免重复入库
        if self.chunks and self.vectors is not None:
            keep_indices = [i for i, c in enumerate(self.chunks) if c["source"] != filename]
            if len(keep_indices) < len(self.chunks):
                self.chunks = [self.chunks[i] for i in keep_indices]
                self.vectors = self.vectors[keep_indices] if keep_indices else None

        self.chunks.extend(new_chunks)
        if self.vectors is None:
            self.vectors = new_vectors
        else:
            self.vectors = np.vstack([self.vectors, new_vectors])

        self._save_cache()
        return {
            "filename": filename,
            "added_chunks": len(new_chunks),
            "total_chunks": len(self.chunks)
        }

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.35) -> list[dict]:
        """检索与问题最相关的 top_k 个片段，低于阈值自动过滤"""
        if self.vectors is None or not self.chunks:
            return []

        query_vec = self._get_embeddings([query])[0]
        dot_products = self.vectors @ query_vec
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query_vec) + 1e-10
        scores = dot_products / norms

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= min_score:
                item = dict(self.chunks[idx])
                item["score"] = round(score, 4)
                results.append(item)
        return results

    def build_rag_prompt(self, query: str, hits: list[dict]) -> str:
        """把检索命中的原文和溯源信息拼装成防幻觉 Prompt"""
        context_parts = []
        for h in hits:
            loc = f"{h['source']} 第 {h['page']} 页" if h.get("page") else h["source"]
            context_parts.append(f"【来源：{loc} | 相关度：{h['score']}】\n{h['text']}")
        context = "\n\n---\n\n".join(context_parts)

        return f"""请严格根据以下参考资料回答用户问题，并在回答中注明来源文件名及页码（如有）。如果参考资料中没有提及相关内容，请直接回复“当前知识库中未找到相关信息”，不要编造。

【参考资料】
{context}

【用户问题】
{query}"""

    def get_status(self) -> dict:
        """返回当前知识库已加载的文档列表和总块数"""
        files = sorted(set(c["source"] for c in self.chunks))
        return {
            "files": files,
            "total_chunks": len(self.chunks)
        }

    def clear(self):
        """清空知识库内存与本地缓存"""
        self.chunks = []
        self.vectors = None
        for path in (self.chunks_path, self.vectors_path):
            if os.path.exists(path):
                os.remove(path)



# 全局单例，供 routers.py 和 services.py 直接导入使用
rag_service = RAGService()