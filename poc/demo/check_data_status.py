# hk_law_langchain_retriever.py
from langchain_community.vectorstores import Milvus
from langchain_community.embeddings import HuggingFaceEmbeddings
from milvus import default_server
from pymilvus import connections, utility, Collection
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from typing import List, Optional, Dict, Any
import json
import time


class HKLangChainRetriever(BaseRetriever):
    """香港法律文档检索器 - 兼容角色2输出和角色3使用"""

    def __init__(
            self,
            collection_name: str = "hk_law_chunk_collection",
            embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
            search_kwargs: Optional[Dict[str, Any]] = None,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.search_kwargs = search_kwargs or {"k": 5}

        # 初始化嵌入模型
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        # 延迟连接 Milvus
        self._vector_store = None

    @property
    def vector_store(self):
        """延迟初始化向量存储"""
        if self._vector_store is None:
            self._connect_to_milvus()
        return self._vector_store

    def _connect_to_milvus(self):
        """连接到 Milvus 数据库"""
        try:
            # 确保服务器运行
            if not default_server.running:
                default_server.set_base_dir('./milvus_lite_data')
                default_server.start(timeout=120000)
                print(f"✅ Milvus Lite 已启动，端口: {default_server.listen_port}")

            # 连接 Milvus
            connections.connect(
                alias="default",
                host="127.0.0.1",
                port=default_server.listen_port
            )

            # 检查集合是否存在
            if not utility.has_collection(self.collection_name):
                raise ValueError(f"集合 '{self.collection_name}' 不存在，请先运行写入程序")

            # 初始化向量存储
            self._vector_store = Milvus(
                embedding_function=self.embeddings,
                collection_name=self.collection_name,
                connection_args={
                    "host": "127.0.0.1",
                    "port": default_server.listen_port
                },
                search_params={"metric_type": "L2", "params": {"ef": 20}},
                auto_id=False
            )

            print(f"✅ 成功连接到集合: {self.collection_name}")

        except Exception as e:
            print(f"❌ 连接 Milvus 失败: {e}")
            raise

    def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: CallbackManagerForRetrieverRun,
            **kwargs
    ) -> List[Document]:
        """核心检索方法"""
        search_kwargs = {**self.search_kwargs, **kwargs}
        k = search_kwargs.get("k", 5)

        try:
            # 使用向量存储进行相似性搜索
            docs = self.vector_store.similarity_search(
                query=query,
                k=k,
                **search_kwargs
            )

            # 格式化输出，包含所有角色2的metadata字段
            formatted_docs = []
            for doc in docs:
                formatted_doc = Document(
                    page_content=doc.page_content,
                    metadata=self._format_metadata(doc.metadata)
                )
                formatted_docs.append(formatted_doc)

            print(f"✅ 检索到 {len(formatted_docs)} 个相关文档")
            return formatted_docs

        except Exception as e:
            print(f"❌ 检索失败: {e}")
            return []

    def _format_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """格式化 metadata，确保包含所有角色2字段"""
        # 定义完整的字段列表
        full_fields = {
            # 角色1核心字段
            'chunk_id', 'law_field', 'doc_type', 'source',
            'metadata_ref', 'official_org',
            # 角色2可能添加的字段
            'source_file', 'source_path', 'current_chapter', 'clause_num',
            'chunk_length', 'generated_time', 'amend_records'
        }

        formatted_metadata = {}

        # 确保所有字段都存在
        for field in full_fields:
            formatted_metadata[field] = metadata.get(field, "")

        # 添加检索相关的元数据
        formatted_metadata['retrieved_time'] = time.strftime("%Y-%m-%d %H:%M:%S")
        formatted_metadata['retriever_type'] = "HKLangChainRetriever"

        return formatted_metadata

    def get_collection_info(self) -> Dict[str, Any]:
        """获取集合信息"""
        try:
            connections.connect(host="127.0.0.1", port=default_server.listen_port)
            collection = Collection(self.collection_name)

            info = {
                "collection_name": self.collection_name,
                "total_entities": collection.num_entities,
                "schema": [str(field) for field in collection.schema.fields],
                "indexes": [str(index) for index in collection.indexes]
            }

            connections.disconnect("default")
            return info

        except Exception as e:
            print(f"❌ 获取集合信息失败: {e}")
            return {}

    def similarity_search_with_score(
            self,
            query: str,
            k: int = 5,
            **kwargs
    ) -> List[tuple[Document, float]]:
        """带分数的相似性搜索"""
        try:
            results = self.vector_store.similarity_search_with_score(
                query=query,
                k=k,
                **kwargs
            )

            formatted_results = []
            for doc, score in results:
                formatted_doc = Document(
                    page_content=doc.page_content,
                    metadata=self._format_metadata(doc.metadata)
                )
                formatted_results.append((formatted_doc, score))

            return formatted_results

        except Exception as e:
            print(f"❌ 带分数检索失败: {e}")
            return []

    def search_by_field(
            self,
            field_name: str,
            field_value: str,
            k: int = 10
    ) -> List[Document]:
        """按字段值搜索文档"""
        try:
            connections.connect(host="127.0.0.1", port=default_server.listen_port)
            collection = Collection(self.collection_name)

            # 构建查询表达式
            query_expr = f"{field_name} == '{field_value}'"

            # 执行查询
            results = collection.query(
                expr=query_expr,
                output_fields=[
                    "chunk_id", "law_field", "doc_type", "page_content",
                    "source", "metadata_ref", "official_org",
                    "source_file", "source_path", "current_chapter",
                    "clause_num", "chunk_length", "generated_time", "amend_records"
                ],
                limit=k
            )

            connections.disconnect("default")

            # 转换为 Document 对象
            docs = []
            for result in results:
                doc = Document(
                    page_content=result.get("page_content", ""),
                    metadata={
                        'chunk_id': result.get("chunk_id", ""),
                        'law_field': result.get("law_field", ""),
                        'doc_type': result.get("doc_type", ""),
                        'source': result.get("source", ""),
                        'metadata_ref': result.get("metadata_ref", ""),
                        'official_org': result.get("official_org", ""),
                        'source_file': result.get("source_file", ""),
                        'source_path': result.get("source_path", ""),
                        'current_chapter': result.get("current_chapter", ""),
                        'clause_num': result.get("clause_num", ""),
                        'chunk_length': result.get("chunk_length", ""),
                        'generated_time': result.get("generated_time", ""),
                        'amend_records': result.get("amend_records", ""),
                        'retrieved_time': time.strftime("%Y-%m-%d %H:%M:%S"),
                        'retrieval_method': 'field_search'
                    }
                )
                docs.append(doc)

            print(f"✅ 按字段 '{field_name}' 检索到 {len(docs)} 个文档")
            return docs

        except Exception as e:
            print(f"❌ 字段搜索失败: {e}")
            return []

    def hybrid_search(
            self,
            query: str,
            field_filters: Optional[Dict[str, str]] = None,
            k: int = 5
    ) -> List[Document]:
        """混合搜索：结合向量搜索和字段过滤"""
        try:
            # 首先进行向量搜索
            vector_docs = self.similarity_search_with_score(query, k=k * 2)

            # 如果有字段过滤器，进行过滤
            if field_filters:
                filtered_docs = []
                for doc, score in vector_docs:
                    match_all = True
                    for field, value in field_filters.items():
                        if doc.metadata.get(field) != value:
                            match_all = False
                            break
                    if match_all:
                        filtered_docs.append((doc, score))

                # 按分数排序并返回前k个
                filtered_docs.sort(key=lambda x: x[1])
                result_docs = [doc for doc, score in filtered_docs[:k]]
            else:
                result_docs = [doc for doc, score in vector_docs[:k]]

            print(f"✅ 混合搜索检索到 {len(result_docs)} 个文档")
            return result_docs

        except Exception as e:
            print(f"❌ 混合搜索失败: {e}")
            return []


def create_retriever(
        collection_name: str = "hk_law_chunk_collection",
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        search_kwargs: Optional[Dict[str, Any]] = None
) -> HKLangChainRetriever:
    """创建检索器实例的便捷函数"""
    return HKLangChainRetriever(
        collection_name=collection_name,
        embedding_model=embedding_model,
        search_kwargs=search_kwargs
    )


def test_retriever_functionality():
    """测试检索器功能"""
    print("🧪 测试检索器功能...")

    try:
        # 创建检索器 - 修复参数传递方式
        retriever = HKLangChainRetriever(
            collection_name="hk_law_chunk_collection",
            embedding_model="sentence-transformers/all-mpnet-base-v2",
            search_kwargs={"k": 3}
        )

        # 测试1: 获取集合信息
        print("\n1. 集合信息:")
        info = retriever.get_collection_info()
        if info:
            print(f"   - 集合名称: {info.get('collection_name')}")
            print(f"   - 实体数量: {info.get('total_entities')}")
        else:
            print("   - 无法获取集合信息")
            return False

        # 测试2: 基本检索
        print("\n2. 基本检索测试:")
        test_queries = [
            "不动产转让",
            "租赁合同",
            "法律责任"
        ]

        for query in test_queries:
            print(f"\n   查询: '{query}'")
            docs = retriever.get_relevant_documents(query)
            if docs:
                for i, doc in enumerate(docs):
                    print(f"     {i + 1}. {doc.metadata.get('chunk_id', 'N/A')} - {doc.page_content[:50]}...")
            else:
                print(f"     - 未找到相关文档")

        # 测试3: 带分数检索
        print("\n3. 带分数检索测试:")
        scored_docs = retriever.similarity_search_with_score("合同条款", k=2)
        if scored_docs:
            for i, (doc, score) in enumerate(scored_docs):
                print(f"     {i + 1}. 分数: {score:.4f} - {doc.metadata.get('chunk_id', 'N/A')}")
        else:
            print("     - 未找到相关文档")

        # 测试4: 字段搜索
        print("\n4. 字段搜索测试:")
        field_docs = retriever.search_by_field("law_field", "民事法律>不动产转让及财产", k=2)
        if field_docs:
            for i, doc in enumerate(field_docs):
                print(f"     {i + 1}. {doc.metadata.get('chunk_id', 'N/A')} - {doc.metadata.get('law_field', 'N/A')}")
        else:
            print("     - 未找到相关文档")

        print("\n✅ 所有测试通过!")
        return True

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def save_retrieval_results(docs: List[Document], filename: str = "retrieval_results.json"):
    """保存检索结果到文件"""
    try:
        results = []
        for doc in docs:
            result = {
                "page_content": doc.page_content,
                "metadata": doc.metadata
            }
            results.append(result)

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"✅ 检索结果已保存到: {filename}")

    except Exception as e:
        print(f"❌ 保存检索结果失败: {e}")


def check_milvus_status():
    """检查 Milvus 服务器状态"""
    try:
        connections.connect(host="127.0.0.1", port=default_server.listen_port)

        # 检查集合是否存在
        collections = utility.list_collections()
        print(f"📊 可用的集合: {collections}")

        if "hk_law_chunk_collection" in collections:
            collection = Collection("hk_law_chunk_collection")
            print(f"✅ 集合 'hk_law_chunk_collection' 存在，包含 {collection.num_entities} 个实体")
        else:
            print("❌ 集合 'hk_law_chunk_collection' 不存在")

        connections.disconnect("default")
        return True

    except Exception as e:
        print(f"❌ 检查 Milvus 状态失败: {e}")
        return False


# 使用示例
def main():
    """主函数 - 演示检索器使用"""
    print("🏛️ 香港法律文档检索系统启动...")

    # 检查 Milvus 状态
    if not check_milvus_status():
        print("❌ Milvus 服务器或集合有问题，请先运行写入程序")
        return

    # 创建检索器
    retriever = HKLangChainRetriever(
        collection_name="hk_law_chunk_collection",
        search_kwargs={"k": 5}  # 默认返回5个最相关文档
    )

    # 演示基本检索
    print("\n📚 基本检索演示:")
    query = "不动产转让的条件"
    docs = retriever.get_relevant_documents(query)

    print(f"查询: '{query}'")
    print(f"找到 {len(docs)} 个相关文档:\n")

    for i, doc in enumerate(docs, 1):
        print(f"{i}. 文档ID: {doc.metadata.get('chunk_id', 'N/A')}")
        print(f"   法律领域: {doc.metadata.get('law_field', 'N/A')}")
        print(f"   文档类型: {doc.metadata.get('doc_type', 'N/A')}")
        print(f"   条款号: {doc.metadata.get('clause_num', 'N/A')}")
        print(f"   内容: {doc.page_content[:100]}...")
        print(f"   来源: {doc.metadata.get('source', 'N/A')}")
        print("   " + "-" * 50)

    # 保存检索结果
    if docs:
        save_retrieval_results(docs, "demo_retrieval_results.json")

    # 显示集合信息
    info = retriever.get_collection_info()
    print(f"\n📊 集合信息:")
    print(f"   总文档数: {info.get('total_entities', 'N/A')}")
    print(f"   集合名称: {info.get('collection_name', 'N/A')}")


if __name__ == "__main__":
    # 首先检查 Milvus 状态
    print("🔍 检查系统状态...")

    # 运行功能测试
    test_success = test_retriever_functionality()

    if test_success:
        # 运行主演示
        main()
    else:
        print("❌ 功能测试失败，请检查 Milvus 服务器和集合状态")
        print("\n💡 建议执行以下步骤:")
        print("1. 确保已运行 hk_law_langchain_vector_write.py 写入数据")
        print("2. 检查 Milvus Lite 服务器是否正在运行")
        print("3. 确认集合 'hk_law_chunk_collection' 存在且包含数据")