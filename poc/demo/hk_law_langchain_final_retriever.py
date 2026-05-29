"""
香港法律文档最终检索系统 - Windows 适配版
整合：Milvus 语义检索 + BM25 关键词检索 + Cross-Encoder 重排序
"""

from typing import List, Dict, Any, Optional, Set
from langchain_core.documents import Document
from pathlib import Path
import time
import json
import pickle
import re
import sys
# Windows 适配：确保导入路径正确
sys.path.insert(0, str(Path(__file__).parent))


# 1. 最终检索器

class HKLawFinalRetriever:
    """香港法律文档最终检索器：完整的检索链"""

    def __init__(
            self,
            milvus_retriever=None,
            docs_jsonl_path: str = "hk_law_langchain_docs.jsonl",
            use_hybrid: bool = True,
            use_rerank: bool = True,  
            semantic_weight: float = 0.5,
            bm25_weight: float = 0.5,
            initial_k: int = 30,
            rerank_k: int = 20,
            final_k: int = 5
    ):
        """
        初始化最终检索器

        Args:
            milvus_retriever: Milvus 检索器实例
            docs_jsonl_path: 文档 JSONL 文件路径
            use_hybrid: 是否使用混合检索
            use_rerank: 是否使用重排序
            semantic_weight: 语义检索权重
            bm25_weight: BM25 检索权重
            initial_k: 初始检索数量
            rerank_k: 重排序前的数量
            final_k: 最终返回数量
        """
        self.milvus_retriever = milvus_retriever
        self.docs_jsonl_path = docs_jsonl_path
        self.use_hybrid = use_hybrid
        self.use_rerank = use_rerank
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight
        self.initial_k = initial_k
        self.rerank_k = rerank_k
        self.final_k = final_k

        # 各级检索器
        self.hybrid_retriever = None
        self.rerank_retriever = None

        # 初始化检索器
        self._initialize_retrievers()

        print(f"\n✅ 最终检索链初始化完成")
        print(f"   - 混合检索: {'启用' if use_hybrid else '禁用'}")
        print(f"   - 重排序: {'启用' if use_rerank else '禁用'}")
        print(f"   - 检索流程: 初始({initial_k}) → 重排序({rerank_k if use_rerank else '跳过'}) → 最终({final_k})")

    def _initialize_retrievers(self):
        """初始化各级检索器"""
        print(f"\n🔧 初始化检索器...")

        # 1. 加载 Milvus 检索器（如果未提供）
        if self.milvus_retriever is None:
            print(f"   🔍 加载 Milvus 检索器...")
            try:
                from hk_law_langchain_hybrid_search import load_milvus_retriever
                self.milvus_retriever = load_milvus_retriever()
            except Exception as e:
                print(f"   ⚠️  加载 Milvus 检索器失败: {e}")

        # 2. 初始化混合检索器（如果启用）
        if self.use_hybrid:
            print(f"   🔍 初始化混合检索器...")
            try:
                from hk_law_langchain_hybrid_search import (
                    create_bm25_retriever,
                    HybridRetriever
                )

                bm25_retriever = create_bm25_retriever(
                    doc_path=self.docs_jsonl_path,
                    k=self.initial_k
                )

                self.hybrid_retriever = HybridRetriever(
                    milvus_retriever=self.milvus_retriever,
                    bm25_retriever=bm25_retriever,
                    milvus_weight=self.semantic_weight,
                    bm25_weight=self.bm25_weight
                )

                print(f"   ✅ 混合检索器初始化成功")
            except Exception as e:
                print(f"   ⚠️  混合检索器初始化失败: {e}")
                self.use_hybrid = False

        # 3. 初始化重排序检索器（如果启用）
        if self.use_rerank:
            print(f"   🔍 初始化重排序检索器...")
            try:
                from hk_law_langchain_rerank import create_rerank_retriever

                base_retriever = self.hybrid_retriever if self.use_hybrid else self.milvus_retriever

                self.rerank_retriever = create_rerank_retriever(
                    base_retriever=base_retriever,
                    top_k=self.rerank_k,
                    rerank_top_k=self.final_k
                )

                print(f"   ✅ 重排序检索器初始化成功")
            except Exception as e:
                print(f"   ⚠️  重排序检索器初始化失败: {e}")
                self.use_rerank = False

    def _finalize_results(
            self,
            query: str,
            results: List[Document],
            limit: int
    ) -> List[Document]:
        if not results:
            return []

        deduplicated = self._deduplicate_results(results)
        enriched = self._harmonize_scores(query, deduplicated)

        if len(enriched) < limit:
            enriched = self._backfill_results(query, enriched, limit)
        quality_filtered = self._filter_low_quality(enriched)
        if quality_filtered:
            enriched = quality_filtered

        sorted_results = sorted(
            enriched,
            key=lambda doc: self._to_float(
                self._ensure_metadata_dict(doc).get("score"),
                default=0.0
            ),
            reverse=True
        )

        trimmed = sorted_results[:limit]
        return self._annotate_results(query, trimmed)

    def _deduplicate_results(self, results: List[Document]) -> List[Document]:
        unique = []
        seen = set()
        for doc in results:
            chunk_id = self._get_chunk_id(doc)
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            unique.append(doc)
        return unique

    def _backfill_results(
            self,
            query: str,
            current_results: List[Document],
            limit: int
    ) -> List[Document]:
        merged = list(current_results)
        seen_ids = {self._get_chunk_id(doc) for doc in merged}

        if len(merged) >= limit:
            return merged

        if self.use_hybrid and self.hybrid_retriever:
            try:
                hybrid_candidates = self.hybrid_retriever.get_relevant_documents(
                    query,
                    k=self.initial_k
                )
                merged = self._merge_with_backfill(merged, hybrid_candidates, seen_ids, limit)
            except Exception as e:
                print(f"   ⚠️  混合检索补充失败: {e}")

        if len(merged) < limit and self.milvus_retriever:
            try:
                milvus_candidates = self.milvus_retriever.get_relevant_documents(query)
                merged = self._merge_with_backfill(merged, milvus_candidates, seen_ids, limit)
            except Exception as e:
                print(f"   ⚠️  Milvus 补充失败: {e}")

        return merged

    def _merge_with_backfill(
            self,
            base_results: List[Document],
            candidates: List[Document],
            seen_ids: Set[str],
            limit: int
    ) -> List[Document]:
        if not candidates:
            return base_results

        for doc in candidates:
            chunk_id = self._get_chunk_id(doc)
            if chunk_id in seen_ids:
                continue
            base_results.append(doc)
            seen_ids.add(chunk_id)
            if len(base_results) >= limit:
                break

        return base_results

    def _annotate_results(self, query: str, results: List[Document]) -> List[Document]:
        chain_desc = self._describe_chain()
        for rank, doc in enumerate(results, 1):
            metadata = self._ensure_metadata_dict(doc)
            scores_dict = metadata.get("scores")
            if not isinstance(scores_dict, dict):
                scores_dict = {}
            scores_dict["final"] = self._to_float(metadata.get("score"), default=0.0)
            metadata["scores"] = scores_dict
            metadata["final_rank"] = rank
            metadata["retrieval_chain"] = chain_desc
            metadata["query"] = query
            if "score_reasons" in metadata:
                metadata["score_reasons"] = metadata["score_reasons"][:30]
        return results

    def _get_chunk_id(self, doc: Document) -> str:
        metadata = self._ensure_metadata_dict(doc)
        chunk_id = metadata.get("chunk_id")
        if not chunk_id:
            chunk_id = f"chunk_{abs(hash(doc.page_content))}"
            metadata["chunk_id"] = chunk_id
        return chunk_id

    def _ensure_metadata_dict(self, doc: Document) -> Dict[str, Any]:
        if not isinstance(doc.metadata, dict):
            doc.metadata = {}
        return doc.metadata

    def _describe_chain(self) -> str:
        components = []
        if self.use_hybrid and self.hybrid_retriever:
            components.append("hybrid")
        if self.use_rerank and self.rerank_retriever:
            components.append("rerank")
        if not components and self.milvus_retriever:
            components.append("semantic")
        return "+".join(components) or "basic"

    def _harmonize_scores(self, query: str, results: List[Document]) -> List[Document]:
        if not results:
            return []
        query_profile = self._analyze_query(query)
        for doc in results:
            metadata = self._ensure_metadata_dict(doc)
            base_score = self._to_float(metadata.get("score"), default=0.0)
            adjustment = 0.0

            if metadata.get("source_retriever") == "both":
                delta = 0.08
                adjustment += delta
                self._record_reason(metadata, "final_dual_channel", delta)

            rerank_score = metadata.get("rerank_score")
            if rerank_score is not None:
                rerank_boost = 0.12 * self._to_float(rerank_score, default=0.0)
                if rerank_boost:
                    adjustment += rerank_boost
                    self._record_reason(metadata, "final_rerank", rerank_boost)

            if query_profile.get("doc_type") and metadata.get("doc_type") == query_profile["doc_type"]:
                delta = 0.1
                adjustment += delta
                self._record_reason(metadata, "final_doc_type", delta)

            if query_profile.get("clause") and metadata.get("clause_num") == query_profile["clause"]:
                delta = 0.15
                adjustment += delta
                self._record_reason(metadata, "final_clause_match", delta)

            keyword_bonus = metadata.get("keyword_bonus")
            if keyword_bonus:
                delta = 0.05 * self._to_float(keyword_bonus, default=0.0)
                if delta:
                    adjustment += delta
                    self._record_reason(metadata, "final_keyword_bonus", delta)

            confidence = metadata.get("confidence")
            if confidence is not None:
                conf_val = self._to_float(confidence, default=0.0)
                delta = 0.12 * (conf_val - 0.5)
                if delta:
                    adjustment += delta
                    self._record_reason(metadata, "final_confidence", delta)

            metadata["score"] = float(base_score + adjustment)
        return results

    def _analyze_query(self, query: str) -> Dict[str, Any]:
        clause_match = re.search(r"第(\d+)条", query)
        doc_type = None
        if "条例" in query:
            doc_type = "条例"
        elif "指引" in query:
            doc_type = "指引"
        elif "案例" in query:
            doc_type = "案例"
        return {
            "clause": clause_match.group(1) if clause_match else None,
            "doc_type": doc_type
        }

    def _record_reason(self, metadata: Dict[str, Any], reason: str, delta: float):
        try:
            delta_float = float(delta)
        except (TypeError, ValueError):
            delta_float = 0.0
        reasons = metadata.setdefault("score_reasons", [])
        if len(reasons) < 40:
            reasons.append({"reason": reason, "delta": round(delta_float, 4)})

    def _to_float(self, value, default: float = 0.0) -> float:
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            try:
                return float(str(value))
            except (TypeError, ValueError):
                return default

    def _filter_low_quality(self, results: List[Document]) -> List[Document]:
        if not results:
            return []
        filtered = []
        for doc in results:
            metadata = self._ensure_metadata_dict(doc)
            score = self._to_float(metadata.get("score"), default=0.0)
            confidence = self._to_float(metadata.get("confidence"), default=0.0)
            if score < 0.05 and confidence < 0.2:
                self._record_reason(metadata, "final_low_score_filtered", -score)
                continue
            filtered.append(doc)
        return filtered

    def retrieve(
            self,
            query: str,
            k: Optional[int] = None
    ) -> List[Document]:

        k = k or self.final_k

        print(f"\n🔍 执行一键检索：'{query}'")
        print("=" * 80)

        start_time = time.time()

        # 选择检索器
        if self.use_rerank and self.rerank_retriever:
            print(f"📊 使用完整检索链（混合检索 + 重排序）")
            try:
                results = self.rerank_retriever.get_relevant_documents(query)
            except Exception as e:
                print(f"   ❌ 完整检索链失败: {e}")
                results = []
        elif self.use_hybrid and self.hybrid_retriever:
            print(f"📊 使用混合检索")
            try:
                results = self.hybrid_retriever.get_relevant_documents(query, k=k)
            except Exception as e:
                print(f"   ❌ 混合检索失败: {e}")
                results = []
        elif self.milvus_retriever:
            print(f"📊 使用语义检索")
            try:
                results = self.milvus_retriever.get_relevant_documents(query)
                results = results[:k]
            except Exception as e:
                print(f"   ❌ 语义检索失败: {e}")
                results = []
        else:
            print(f"   ❌ 没有可用的检索器")
            results = []

        elapsed = time.time() - start_time

        print(f"\n✅ 检索完成！")
        print(f"   - 耗时: {elapsed:.3f}秒")
        print(f"   - 返回结果数: {len(results)}")

        results = self._finalize_results(query, results, k)

        return results

    def get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """LangChain 兼容接口"""
        k = kwargs.get('k', self.final_k)
        return self.retrieve(query, k=k)

    def export_results(
            self,
            query: str,
            results: List[Document],
            output_path: str = "retrieval_results.json"
    ):
        """导出检索结果到 JSON 文件"""
        print(f"\n💾 导出检索结果...")

        try:
            export_data = {
                "query": query,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "num_results": len(results),
                "results": []
            }

            for i, doc in enumerate(results, 1):
                result_item = {
                    "rank": i,
                    "score": doc.metadata.get("score", 0),
                    "chunk_id": doc.metadata.get("chunk_id", ""),
                    "law_field": doc.metadata.get("law_field", ""),
                    "doc_type": doc.metadata.get("doc_type", ""),
                    "source": doc.metadata.get("source", ""),
                    "content": doc.page_content,
                    "metadata": doc.metadata
                }
                export_data["results"].append(result_item)

            # Windows 适配：确保目录存在
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(str(output_file), 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)

            print(f"   ✅ 结果已导出到: {output_path}")

        except Exception as e:
            print(f"   ❌ 导出失败: {e}")


# 2. 便捷函数

def create_final_retriever(
        milvus_retriever=None,
        docs_jsonl_path: str = "hk_law_langchain_docs.jsonl",
        use_hybrid: bool = True,
        use_rerank: bool = True,
        **kwargs
) -> HKLawFinalRetriever:
    """创建最终检索器"""
    return HKLawFinalRetriever(
        milvus_retriever=milvus_retriever,
        docs_jsonl_path=docs_jsonl_path,
        use_hybrid=use_hybrid,
        use_rerank=use_rerank,
        **kwargs
    )


def one_click_search(
        query: str,
        k: int = 5,
        use_hybrid: bool = True,
        use_rerank: bool = False,
        export: bool = False
) -> List[Document]:

    print("=" * 80)
    print("🚀 启动一键检索系统...")
    print("=" * 80)

    # 创建检索器
    retriever = create_final_retriever(
        use_hybrid=use_hybrid,
        use_rerank=use_rerank,
        final_k=k
    )

    # 执行检索
    results = retriever.retrieve(query, k=k)

    # 导出结果（如果需要）
    if export and results:
        retriever.export_results(query, results)

    return results


# 3. 主函数（测试）

def main():
    """主函数 - 测试最终检索系统"""
    print("=" * 80)
    print("🏛️  香港法律文档最终检索系统")
    print("=" * 80)

    # 1. 创建最终检索器
    final_retriever = create_final_retriever(
        use_hybrid=True,
        use_rerank=True,  
        semantic_weight=0.5,
        bm25_weight=0.5,
        final_k=5
    )

    # 2. 测试查询
    test_queries = [
        "Legal Consequences of Breaching a Hong Kong Lease Agreement",
        "What procedures are required for real estate transfer?",
        "Key Provisions of the Property Management Regulations"
    ]

    print("\n" + "=" * 80)
    print("📊 测试查询")
    print("=" * 80)

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'=' * 80}")
        print(f"【查询 {i}】{query}")
        print('=' * 80)

        try:
            # 执行检索
            results = final_retriever.retrieve(query, k=3)

            if results:
                print(f"\n📄 检索结果：\n")

                for j, doc in enumerate(results, 1):
                    print(f"  [{j}] chunk_id: {doc.metadata.get('chunk_id', 'N/A')}")
                    print(f"      分数: {doc.metadata.get('score', 0):.4f}")
                    print(f"      来源: {doc.metadata.get('source_retriever', 'unknown')}")
                    print(f"      法律领域: {doc.metadata.get('law_field', 'N/A')}")
                    print(f"      文档类型: {doc.metadata.get('doc_type', 'N/A')}")
                    print(f"      内容预览: {doc.page_content[:100]}...")
                    print()

                # 导出第一个查询的结果
                if i == 1:
                    final_retriever.export_results(
                        query,
                        results,
                        output_path=f"test_results_{i}.json"
                    )
            else:
                print(f"\n   ⚠️  未找到相关结果")

        except Exception as e:
            print(f"❌ 检索失败: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("✅ 测试完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
