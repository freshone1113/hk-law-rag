# hk_law_langchain_rerank.py
"""
香港法律文档重排序系统 - Windows 适配版
使用 Cross-Encoder 模型对检索结果进行重排序
"""

from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from pathlib import Path
import math
import time
import numpy as np
import re
import sys

# Windows 适配：确保导入路径正确
sys.path.insert(0, str(Path(__file__).parent))


# 1. Cross-Encoder 重排序器

class HKLawRerankRetriever:
    """香港法律文档重排序检索器：使用 Cross-Encoder 重排序"""

    def __init__(
            self,
            base_retriever,
            model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
            top_k: int = 20,
            rerank_top_k: int = 10
    ):
        """
        初始化重排序检索器

        Args:
            base_retriever: 基础检索器（语义/混合检索器）
            model_name: Cross-Encoder 模型名称
            top_k: 初始检索数量
            rerank_top_k: 重排序后返回数量
        """
        self.base_retriever = base_retriever
        self.model_name = model_name
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k

        # 加载 Cross-Encoder 模型
        self.cross_encoder = None
        self._score_cache: Dict[Tuple[str, str], float] = {}
        self._last_rerank_metrics: Dict[str, Any] = {}
        self._load_cross_encoder()

        print(f"\n✅ 重排序检索器初始化完成")
        print(f"   - 模型: {self.model_name}")
        print(f"   - 初始检索: {self.top_k}")
        print(f"   - 重排序返回: {self.rerank_top_k}")

    def _load_cross_encoder(self):
        print(f"\n🔍 加载 Cross-Encoder 模型...")

        # 策略1：尝试直接加载
        try:
            from sentence_transformers import CrossEncoder
            device = "cpu"
            try:
                import torch
                if torch.cuda.is_available():
                    device = "cuda"
            except Exception:
                pass
            self.cross_encoder = CrossEncoder(self.model_name, device=device)
            print(f"   ✅ Cross-Encoder 加载成功")
            return
        except ImportError:
            print(f"   ⚠️  sentence-transformers 未安装")
        except Exception as e:
            print(f"   ⚠️  加载失败: {e}")

        # 策略2：尝试安装并加载
        print(f"   🔄 尝试自动安装 sentence-transformers...")
        try:
            import subprocess
            subprocess.check_call(
                ["pip", "install", "sentence-transformers", "-q"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            from sentence_transformers import CrossEncoder
            self.cross_encoder = CrossEncoder(self.model_name)
            print(f"   ✅ 安装成功，模型已加载")
            return
        except Exception as e:
            print(f"   ⚠️  自动安装失败: {e}")

        # 策略3：使用简单评分
        print(f"   ⚠️  将使用简单相关性评分作为备选")
        self.cross_encoder = None

    def _simple_relevance_score(
            self,
            query: str,
            doc_text: str,
            metadata: Optional[Dict[str, Any]] = None
    ) -> float:
        """简单的相关性评分（备选方案）"""
        query_terms = {t for t in re.findall(r"[\w\u4e00-\u9fff]+", query.lower()) if t}
        doc_terms = {t for t in re.findall(r"[\w\u4e00-\u9fff]+", doc_text.lower()) if t}

        if not query_terms:
            return 0.0

        # 词汇重叠率
        intersection = query_terms.intersection(doc_terms)
        overlap_ratio = len(intersection) / len(query_terms)

        # 长度惩罚
        doc_length = len(doc_text)
        length_penalty = 1.0
        if doc_length < 50:
            length_penalty = 0.8
        elif doc_length > 1000:
            length_penalty = 0.9

        base_meta_score = 0.0
        if metadata:
            base_meta_score = self._to_float(metadata.get("score"), default=0.0)
            keyword_bonus = self._to_float(metadata.get("keyword_bonus"), default=0.0)
            base_meta_score += 0.2 * keyword_bonus

        return (overlap_ratio * length_penalty) * 0.7 + base_meta_score * 0.3

    def rerank(
            self,
            query: str,
            documents: List[Document],
            top_k: Optional[int] = None
    ) -> List[Document]:
        """对文档进行重排序"""
        if not documents:
            return []

        top_k = top_k or self.rerank_top_k

        print(f"\n   🔄 重排序 {len(documents)} 个文档...")
        start_time = time.time()

        query_profile = self._analyze_query(query)
        unique_docs = self._deduplicate_documents(documents)
        if len(unique_docs) != len(documents):
            print(f"   ℹ️  检测到重复文档，已过滤重复后的数量: {len(unique_docs)}")

        unique_docs = unique_docs[:self.top_k]
        total_docs = len(unique_docs)
        if total_docs == 0:
            return []

        base_scores = [
            self._extract_base_score(doc, idx, total_docs)
            for idx, doc in enumerate(unique_docs)
        ]

        cross_scores: List[Optional[float]] = [None] * total_docs
        pending_pairs: List[List[str]] = []
        pending_indices: List[int] = []
        pending_keys: List[Tuple[str, str]] = []

        if self.cross_encoder is not None:
            for idx, doc in enumerate(unique_docs):
                cache_key = self._build_cache_key(query, doc)
                if cache_key in self._score_cache:
                    cross_scores[idx] = self._score_cache[cache_key]
                else:
                    pending_pairs.append([query, doc.page_content[:512]])
                    pending_indices.append(idx)
                    pending_keys.append(cache_key)

            if pending_pairs:
                try:
                    predictions = self.cross_encoder.predict(pending_pairs)
                    for pred, idx, key in zip(predictions, pending_indices, pending_keys):
                        score_val = float(pred)
                        cross_scores[idx] = score_val
                        self._score_cache[key] = score_val
                except Exception as e:
                    print(f"   ⚠️  Cross-Encoder 预测失败: {e}，使用简单评分")
                    self.cross_encoder = None
                    cross_scores = [None] * total_docs

        for idx, doc in enumerate(unique_docs):
            if cross_scores[idx] is None:
                cross_scores[idx] = self._simple_relevance_score(
                    query,
                    doc.page_content,
                    metadata=doc.metadata
                )

        calibrated_cross = [self._calibrate_cross_score(score) for score in cross_scores]
        norm_cross_scores = self._normalize_list([self._to_float(s, default=0.0) for s in calibrated_cross])
        norm_base_scores = self._normalize_list([self._to_float(s, default=0.0) for s in base_scores])
        semantic_signals = [
            self._semantic_alignment(query_profile, doc)
            for doc in unique_docs
        ]

        combined_scores = [
            self._combine_scores(norm_cross_scores[i], norm_base_scores[i], semantic_signals[i])
            for i in range(total_docs)
        ]

        scored_docs = []
        for idx, doc in enumerate(unique_docs):
            scored_docs.append({
                "doc": doc,
                "combined": combined_scores[idx],
                "cross_norm": norm_cross_scores[idx],
                "base_norm": norm_base_scores[idx],
                "cross_raw": self._to_float(cross_scores[idx], default=0.0),
                "base_raw": self._to_float(base_scores[idx], default=0.0),
                "semantic_signal": float(semantic_signals[idx])
            })

        filtered_docs = [
            item for item in scored_docs
            if item["combined"] >= 0.08 or item["cross_norm"] >= 0.25
        ]
        if not filtered_docs:
            filtered_docs = scored_docs

        filtered_docs.sort(key=lambda x: x["combined"], reverse=True)

        reranked_docs = []
        for rank, info in enumerate(filtered_docs[:top_k], 1):
            doc = info["doc"]
            new_doc = Document(
                page_content=doc.page_content,
                metadata=doc.metadata.copy()
            )
            scores_dict = new_doc.metadata.get("scores", {})
            if not isinstance(scores_dict, dict):
                scores_dict = {}

            scores_dict.update({
                "cross_encoder_raw": float(info["cross_raw"]),
                "cross_encoder_norm": float(info["cross_norm"]),
                "hybrid_raw": float(info["base_raw"]),
                "hybrid_norm": float(info["base_norm"]),
                "semantic_alignment": float(info["semantic_signal"]),
                "final": float(info["combined"])
            })

            new_doc.metadata["scores"] = scores_dict
            new_doc.metadata["rerank_score"] = float(info["cross_norm"])
            new_doc.metadata["score"] = float(info["combined"])  # 更新总分
            new_doc.metadata["rerank_rank"] = rank
            new_doc.metadata["confidence"] = float(
                np.clip(info["combined"] * 0.8 + info["semantic_signal"] * 0.2, 0.0, 1.0)
            )
            self._record_reason(new_doc.metadata, "cross_encoder", info["cross_norm"])
            self._record_reason(new_doc.metadata, "hybrid_signal", info["base_norm"])
            if info["semantic_signal"]:
                self._record_reason(new_doc.metadata, "semantic_alignment", info["semantic_signal"])
            new_doc.metadata["rerank_explanation"] = self._build_explanation(new_doc.metadata)
            reranked_docs.append(new_doc)

        self._last_rerank_metrics = {
            "best_base_norm": float(max(norm_base_scores) if norm_base_scores else 0.0),
            "best_combined": float(filtered_docs[0]["combined"] if filtered_docs else 0.0),
            "avg_cross_norm": float(np.mean(norm_cross_scores) if norm_cross_scores else 0.0),
            "docs_considered": len(filtered_docs),
            "docs_original": len(scored_docs)
        }

        elapsed = time.time() - start_time
        print(f"   ✅ 重排序完成，耗时: {elapsed:.3f}秒")

        return reranked_docs

    def get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """执行检索和重排序"""
        # 1. 基础检索
        print(f"\n🔍 执行基础检索...")
        try:
            initial_docs = self.base_retriever.get_relevant_documents(query, k=self.top_k)
            print(f"   ✅ 基础检索返回 {len(initial_docs)} 个文档")
        except Exception as e:
            print(f"   ❌ 基础检索失败: {e}")
            return []

        if not initial_docs:
            print(f"   ⚠️  没有检索到任何文档")
            return []

        # 2. 重排序
        reranked_docs = self.rerank(query, initial_docs, top_k=self.rerank_top_k)

        metrics = getattr(self, "_last_rerank_metrics", {})
        best_base = metrics.get("best_base_norm", 0.0)
        best_combined = metrics.get("best_combined", 0.0)
        avg_cross = metrics.get("avg_cross_norm", 0.0)

        if not reranked_docs:
            print(f"   ⚠️  重排序结果为空，返回基础检索结果")
            return initial_docs[:self.rerank_top_k]

        if best_combined + 0.02 < best_base or avg_cross < 0.05:
            print(f"   ℹ️  重排序未显著优于基础检索，使用基础排序结果")
            return initial_docs[:self.rerank_top_k]

        return reranked_docs

    def _deduplicate_documents(self, documents: List[Document]) -> List[Document]:
        seen_ids = set()
        unique_docs = []
        for doc in documents:
            chunk_id = doc.metadata.get("chunk_id") if isinstance(doc.metadata, dict) else None
            signature = chunk_id or f"hash_{abs(hash(doc.page_content))}"
            if signature in seen_ids:
                continue
            seen_ids.add(signature)
            unique_docs.append(doc)
        return unique_docs

    def _extract_base_score(self, doc: Document, rank: int, total: int) -> float:
        metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
        scores = metadata.get("scores") if isinstance(metadata.get("scores"), dict) else {}

        candidate_scores = [
            scores.get("final"),
            scores.get("final_score"),
            scores.get("hybrid_norm"),
            metadata.get("score")
        ]

        base_score = None
        for value in candidate_scores:
            base_score = self._to_float(value, default=None)
            if base_score is not None:
                break

        if base_score is None:
            base_score = 1.0 - (rank / max(total, 1))

        keyword_bonus = self._to_float(metadata.get("keyword_bonus"), default=0.0)
        return float(base_score + 0.1 * keyword_bonus)

    def _normalize_list(self, scores: List[float]) -> List[float]:
        if not scores:
            return []

        scores_array = np.asarray(scores, dtype=float)
        finite_mask = np.isfinite(scores_array)

        if not finite_mask.any():
            return [0.0] * len(scores)

        valid_scores = scores_array[finite_mask]
        max_score = float(valid_scores.max())
        min_score = float(valid_scores.min())

        normalized = np.zeros_like(scores_array, dtype=float)
        if math.isclose(max_score, min_score):
            normalized[finite_mask] = 1.0 if not math.isclose(max_score, 0.0) else 0.0
        else:
            normalized[finite_mask] = (scores_array[finite_mask] - min_score) / (max_score - min_score)

        normalized[~finite_mask] = 0.0
        normalized = np.clip(normalized, 0.0, 1.0)
        return normalized.tolist()

    def _combine_scores(self, cross_score: float, base_score: float, semantic_signal: float) -> float:
        weight_cross = 0.7 if self.cross_encoder is not None else 0.5
        semantic_weight = 0.15
        combined = (
            weight_cross * cross_score +
            (1 - weight_cross - semantic_weight) * base_score +
            semantic_weight * semantic_signal
        )
        return float(np.clip(combined, 0.0, 1.0))

    def _build_cache_key(self, query: str, doc: Document) -> Tuple[str, str]:
        metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
        chunk_id = metadata.get("chunk_id") or f"anon_{abs(hash(doc.page_content[:128]))}"
        return (query, str(chunk_id))

    def _analyze_query(self, query: str) -> Dict[str, Any]:
        terms = [t for t in re.findall(r"[\w\u4e00-\u9fff]+", query) if t]
        lower_terms = [t.lower() for t in terms]
        clause_match = re.search(r"第(\d+)条", query)
        doc_type = None
        if "条例" in query:
            doc_type = "条例"
        elif "指引" in query:
            doc_type = "指引"
        elif "案例" in query:
            doc_type = "案例"
        return {
            "terms": terms,
            "lower_terms": lower_terms,
            "term_set": set(lower_terms),
            "clause": clause_match.group(1) if clause_match else None,
            "doc_type": doc_type
        }

    def _semantic_alignment(self, query_profile: Dict[str, Any], doc: Document) -> float:
        if not query_profile.get("term_set"):
            return 0.0
        text_lower = doc.page_content.lower()
        metadata = doc.metadata if isinstance(doc.metadata, dict) else {}

        term_hits = sum(1 for term in query_profile["term_set"] if term and term in text_lower)
        coverage = term_hits / max(len(query_profile["term_set"]), 1)

        clause_bonus = 0.0
        if query_profile.get("clause"):
            clause_bonus = 0.2 if metadata.get("clause_num") == query_profile["clause"] else 0.0

        doc_type_bonus = 0.0
        if query_profile.get("doc_type") and metadata.get("doc_type") == query_profile["doc_type"]:
            doc_type_bonus = 0.1

        semantic_signal = min(1.0, coverage * 0.7 + clause_bonus + doc_type_bonus)
        return float(semantic_signal)

    def _calibrate_cross_score(self, score: Optional[float]) -> float:
        value = self._to_float(score, default=0.0)
        try:
            return 1.0 / (1.0 + math.exp(-value))
        except OverflowError:
            return 1.0 if value > 0 else 0.0

    def _build_explanation(self, metadata: Dict[str, Any]) -> str:
        reasons = metadata.get("score_reasons", [])
        parts = []
        for item in reasons[:5]:
            reason = item.get("reason")
            delta = item.get("delta")
            if reason is not None and delta is not None:
                parts.append(f"{reason}:{delta}")
        return "; ".join(parts)

    def _record_reason(self, metadata: Dict[str, Any], reason: str, delta: float):
        try:
            delta_float = float(delta)
        except (TypeError, ValueError):
            delta_float = 0.0
        reasons = metadata.setdefault("score_reasons", [])
        if len(reasons) < 25:
            reasons.append({"reason": reason, "delta": round(delta_float, 4)})

    def _to_float(self, value, default: Optional[float] = 0.0) -> Optional[float]:
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            try:
                return float(str(value))
            except (TypeError, ValueError):
                return default


# 2. 加载检索器

def load_base_retriever():
    """加载基础检索器 - 多策略加载"""
    print("\n🔍 加载基础检索器...")

    # 策略1：从混合检索演示加载
    try:
        from hk_law_langchain_hybrid_search import (
            load_milvus_retriever,
            create_bm25_retriever,
            HybridRetriever
        )

        milvus_retriever = load_milvus_retriever()
        bm25_retriever = create_bm25_retriever()

        hybrid_retriever = HybridRetriever(
            milvus_retriever=milvus_retriever,
            bm25_retriever=bm25_retriever
        )

        print("✅ 从混合检索模块加载成功")
        return hybrid_retriever
    except Exception as e:
        print(f"   ⚠️  从混合检索模块加载失败: {e}")

    # 策略2：从 PKL 文件加载
    try:
        from hk_law_langchain_retriever import HKLangChainRetriever
        retriever = HKLangChainRetriever(
            collection_name="hk_law_chunk_collection",
            search_kwargs={"k": 20}
        )
        print("✅ 从模块直接加载成功")
        return retriever
    except Exception as e:
        print(f"   ⚠️  从模块加载失败: {e}")

    # 策略3：模拟检索器
    print("   ⚠️  使用模拟检索器")

    class MockRetriever:
        def get_relevant_documents(self, query, **kwargs):
            return [Document(
                page_content="模拟检索结果",
                metadata={"chunk_id": "mock_001", "score": 0.5}
            )]

    return MockRetriever()


# 3. 便捷函数

def create_rerank_retriever(
        base_retriever=None,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 20,
        rerank_top_k: int = 10
) -> HKLawRerankRetriever:
    """创建重排序检索器"""
    if base_retriever is None:
        base_retriever = load_base_retriever()

    return HKLawRerankRetriever(
        base_retriever=base_retriever,
        model_name=model_name,
        top_k=top_k,
        rerank_top_k=rerank_top_k
    )


# 4. 主函数（测试）

def main():
    """主函数 - 测试重排序系统"""
    print("=" * 80)
    print("🏛️  香港法律文档重排序系统")
    print("=" * 80)

    # 1. 加载基础检索器
    base_retriever = load_base_retriever()

    # 2. 创建重排序检索器
    rerank_retriever = create_rerank_retriever(
        base_retriever=base_retriever,
        top_k=20,
        rerank_top_k=5
    )

    # 3. 测试查询
    test_queries = [
        "Legal Consequences of Breaching a Hong Kong Lease Agreement",
        "Procedures and Requirements for Real Estate Transfer",
        "Main Provisions of the Property Management Regulations"
    ]

    print("\n" + "=" * 80)
    print("📊 测试查询")
    print("=" * 80)

    for i, query in enumerate(test_queries, 1):
        print(f"\n【查询 {i}】{query}")
        print("-" * 80)

        try:
            # 执行检索和重排序
            results = rerank_retriever.get_relevant_documents(query)

            print(f"\n✅ 返回 {len(results)} 个重排序结果：\n")

            # 显示结果
            for j, doc in enumerate(results, 1):
                print(f"  [{j}] chunk_id: {doc.metadata.get('chunk_id', 'N/A')}")
                print(f"      来源: {doc.metadata.get('source_retriever', 'unknown')}")
                print(f"      内容预览: {doc.page_content[:80]}...")
                print()

        except Exception as e:
            print(f"❌ 检索失败: {e}")
            import traceback
            traceback.print_exc()

    print("=" * 80)
    print("✅ 测试完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
