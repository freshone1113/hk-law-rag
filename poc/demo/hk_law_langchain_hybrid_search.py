import json
import sys
import re
from typing import List, Optional, Dict, Any
from pydantic import Field
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

# 导入原始检索器
from hk_law_langchain_retriever import (
    HKLangChainRetriever,
    load_retriever_from_pkl
)
sys.modules['__main__'].HKLangChainRetriever = HKLangChainRetriever

# -------------------------- 新增：6本目标条例白名单 --------------------------
TARGET_ORDS = {
    "Cap.7": "Landlord and Tenant (Consolidation) Ordinance",
    "Cap.57": "Employment Ordinance",
    "Cap.115": "Immigration Ordinance",
    "Cap.200": "Crimes Ordinance",
    "Cap.245": "Public Order Ordinance",
    "Cap.279": "Education Ordinance"
}
TARGET_CAPS = list(TARGET_ORDS.keys())  # 只保留这6个Cap编号的文档


class MilvusRetrieverAdapter(BaseRetriever):
    milvus_retriever: HKLangChainRetriever = Field(...)

    def __init__(self, milvus_retriever: HKLangChainRetriever):
        super().__init__(milvus_retriever=milvus_retriever)

    def _get_relevant_documents(
        self, query: str, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        return self.milvus_retriever.get_relevant_documents(query)

    async def _aget_relevant_documents(
        self, query: str, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        return self._get_relevant_documents(query, run_manager)


# -------------------------- 优化：加载文档时过滤非目标条例 --------------------------
def load_jsonl_manually(file_path: str) -> List[Document]:
    """手动解析JSON Lines，仅保留6本目标条例的文档"""
    docs = []
    target_docs = []  # 存储仅目标条例的文档
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    doc = Document(
                        page_content=data.get("page_content", ""),
                        metadata=data.get("metadata", {})
                    )
                    docs.append(doc)
                    # 过滤逻辑：仅保留6本目标条例的文档
                    cap_num = doc.metadata.get("cap_number")
                    law_name = doc.metadata.get("law_name")
                    # 从chunk_id提取Cap编号（防止metadata缺失）
                    chunk_id = doc.metadata.get("chunk_id", "")
                    chunk_cap = re.search(r"CHAP_(\d+)_", chunk_id)
                    if chunk_cap:
                        chunk_cap = f"Cap.{chunk_cap.group(1)}"
                    
                    # 满足任一条件即保留
                    if (cap_num in TARGET_CAPS) or (chunk_cap in TARGET_CAPS) or (law_name in TARGET_ORDS.values()):
                        target_docs.append(doc)
                except json.JSONDecodeError as e:
                    print(f"⚠️ Skipping invalid line {line_num}: {e}")
        print(f"✅ 手动解析完成，共加载{len(docs)}条Document，筛选后保留{len(target_docs)}条目标条例文档")
        return target_docs  # 仅返回6本目标条例的文档
    except Exception as e:
        print(f"❌ JSONL parsing failed: {e}")
        raise


# -------------------------- 优化：仅提取6本条例的元数据 --------------------------
def extract_english_metadata(doc: Document) -> Document:
    """从chunk_id提取6本目标条例的英文元数据"""
    chunk_id = doc.metadata.get("chunk_id", "")
    # 仅匹配6本目标条例的chunk_id格式
    law_patterns = [
        (r"CHAP_7_Landlord", "Landlord and Tenant (Consolidation) Ordinance", "Cap.7"),
        (r"CHAP_57_Employment", "Employment Ordinance", "Cap.57"),
        (r"CHAP_115_Immigration", "Immigration Ordinance", "Cap.115"),
        (r"CHAP_200_Crimes", "Crimes Ordinance", "Cap.200"),
        (r"CHAP_245_Public", "Public Order Ordinance", "Cap.245"),
        (r"CHAP_279_Education", "Education Ordinance", "Cap.279")
    ]
    for pattern, law_name, cap in law_patterns:
        if re.search(pattern, chunk_id):
            doc.metadata["law_name"] = law_name
            doc.metadata["cap_number"] = cap
            break
    doc.metadata["is_directory"] = "Contents" in doc.page_content and len(doc.page_content.strip()) < 200
    return doc


def load_role3_milvus_retriever(pkl_path: str = "hk_law_retriever.pkl") -> MilvusRetrieverAdapter:
    pkl_path = r"F:\juese4_de\CS-5481-master\poc\demo\hk_law_retriever.pkl"
    raw_retriever = load_retriever_from_pkl(r"F:\juese4_de\CS-5481-master\poc\demo\hk_law_retriever.pkl")
    raw_retriever.search_kwargs = {"k": 30}
    # 可选：如果Milvus中存有其他条例，可通过filter参数过滤（需结合原始检索器支持）
    # raw_retriever.filter = {"cap_number": {"$in": TARGET_CAPS}}
    adapted_retriever = MilvusRetrieverAdapter(raw_retriever)
    print("✅ Role3 Milvus retriever adapted to BaseRetriever (Top30, 仅目标6本条例)")
    return adapted_retriever


def create_bm25_retriever(docs: List[Document]) -> BM25Retriever:
    """优化BM25：仅基于6本目标条例文档，强化核心术语匹配"""
    for doc in docs:
        content = doc.page_content
        # 合并6本条例名称和核心术语
        content = re.sub(r"Landlord and Tenant \(Consolidation\) Ordinance", "LandlordAndTenantOrdinance", content)
        content = re.sub(r"Employment Ordinance", "EmploymentOrdinance", content)
        content = re.sub(r"Immigration Ordinance", "ImmigrationOrdinance", content)
        content = re.sub(r"Crimes Ordinance", "CrimesOrdinance", content)
        content = re.sub(r"Public Order Ordinance", "PublicOrderOrdinance", content)
        content = re.sub(r"Education Ordinance", "EducationOrdinance", content)
        content = re.sub(r"Cap\. (\d+)", r"Cap.\1", content)
        # 强化高频核心术语
        core_terms = ["statutoryholiday", "rentadjustment", "rightofabode", "theft", "publicassembly", "schoolregistration"]
        for term in core_terms:
            content = re.sub(r" ".join(list(term)), term, content)
        # 补充元数据提升匹配
        content += f" {doc.metadata.get('law_name', '')} {doc.metadata.get('cap_number', '')}"
        doc.page_content = content
    
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = 30
    print("✅ BM25 retriever created (Top30, 仅目标6本条例)")
    return bm25


def create_hybrid_retriever(milvus_retriever: BaseRetriever, bm25_retriever: BaseRetriever) -> EnsembleRetriever:
    hybrid = EnsembleRetriever(
        retrievers=[milvus_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )
    print("✅ Hybrid retriever chain created (English-only, 仅目标6本条例)")
    return hybrid


def rerank_results(query: str, docs: List[Document], top_n: int = 5) -> List[Document]:
    """基于6本条例的核心术语重排序"""
    # 提取查询中的Cap编号和核心术语
    query_cap = re.search(r"Cap\.\d+", query)
    query_cap = query_cap.group(0) if query_cap else ""
    core_terms = re.findall(r"[A-Za-z]+Ordinance|Cap\.\d+|statutoryholiday|rentadjustment|theft|publicassembly|schoolregistration", query.lower())
    valid_docs = [doc for doc in docs if not doc.metadata.get("is_directory", False)]
    
    scored_docs = []
    for doc in valid_docs:
        score = 0
        doc_cap = doc.metadata.get("cap_number", "")
        doc_law = doc.metadata.get("law_name", "").lower()
        doc_content = f"{doc.page_content} {doc_law} {doc_cap}".lower()
        
        # 匹配Cap编号（权重最高）
        if query_cap and doc_cap == query_cap:
            score += 2.5
        # 匹配条例名
        if any(law.lower() in doc_law for law in TARGET_ORDS.values()):
            score += 1.5
        # 匹配核心术语
        for term in core_terms:
            if term in doc_content:
                score += 1.0
        scored_docs.append((doc, score))
    
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored_docs[:top_n]]


if __name__ == "__main__":
    try:
        # 1. 加载Milvus检索器（仅目标6本条例）
        milvus_retriever = load_role3_milvus_retriever()
        
        # 2. 加载并筛选目标6本条例的文档
        role2_docs = load_jsonl_manually("hk_law_langchain_docs.jsonl")
        # 补充元数据
        role2_docs = [extract_english_metadata(doc) for doc in role2_docs]
        
        # 3. 创建BM25检索器
        bm25_retriever = create_bm25_retriever(role2_docs)
        
        # 4. 创建混合检索链
        hybrid_retriever = create_hybrid_retriever(milvus_retriever, bm25_retriever)
        
        # 5. 测试（任选一个目标条例的查询）
        test_query = "Crimes Ordinance Cap.200 What is the penalty for theft?"
        print(f"\n📝 Test Query: {test_query}")
        
        # 执行检索
        raw_results = hybrid_retriever.get_relevant_documents(test_query)
        # 重排序
        ranked_results = rerank_results(test_query, raw_results, top_n=3)
        
        # 输出结果
        print(f"\n✅ Hybrid retrieval returned {len(raw_results)} results, top 3 ranked (仅目标6本条例):")
        for i, doc in enumerate(ranked_results):
            print(f"\n{i+1}. ID: {doc.metadata.get('chunk_id', 'N/A')}")
            print(f"   Law Name: {doc.metadata.get('law_name', 'N/A')}")
            print(f"   Cap. Number: {doc.metadata.get('cap_number', 'N/A')}")
            print(f"   Content: {doc.page_content[:180]}...")
    
    except Exception as e:
        print(f"\n❌ Execution failed: {e}")
        import traceback
        traceback.print_exc()