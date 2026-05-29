# hk_law_langchain_retriever.py
from langchain_community.embeddings import HuggingFaceEmbeddings
from milvus import default_server
from pymilvus import connections, utility, Collection
from langchain_core.documents import Document
from typing import List, Optional, Dict, Any
import json
import time
import numpy as np
import pickle  # 用于pkl序列化

class HKLangChainRetriever:
    """香港法律文档检索器 - 兼容角色2输出和角色3使用"""

    def __init__(
            self,
            collection_name: str = "hk_law_chunk_collection",
            embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
            search_kwargs: Optional[Dict[str, Any]] = None
    ):
        # 直接设置实例属性
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.search_kwargs = search_kwargs or {"k": 5}

        # 初始化嵌入模型 - 与写入代码保持一致
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        # 连接状态
        self._is_connected = False
        self._collection = None

    def _ensure_connected(self):
        """确保连接到 Milvus"""
        if not self._is_connected:
            self._connect_to_milvus()

    def _connect_to_milvus(self):
        """连接到 Milvus 数据库 - 直接使用 pymilvus"""
        try:
            # 确保服务器运行 - 与初始化代码相同配置
            if not default_server.running:
                default_server.set_base_dir('./milvus_lite_data')
                default_server.start()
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

            # 获取集合
            self._collection = Collection(self.collection_name)
            self._collection.load()

            self._is_connected = True
            print(f"✅ 成功连接到集合: {self.collection_name}")

        except Exception as e:
            print(f"❌ 连接 Milvus 失败: {e}")
            raise

    def get_relevant_documents(
            self,
            query: str,
            **kwargs
    ) -> List[Document]:
        """核心检索方法 - 兼容角色2的所有metadata字段"""
        search_kwargs = {**self.search_kwargs, **kwargs}
        k = search_kwargs.get("k", 5)

        try:
            self._ensure_connected()

            # 生成查询向量
            query_vector = self.embeddings.embed_query(query)
            query_vector = query_vector[:768]  # 确保维度匹配

            # 执行向量搜索
            search_params = {
                "metric_type": "L2",
                "params": {"ef": 50}
            }

            results = self._collection.search(
                data=[query_vector],
                anns_field="vector",
                param=search_params,
                limit=k,
                output_fields=[
                    "chunk_id", "law_field", "doc_type", "page_content",
                    "source", "metadata_ref", "official_org",
                    "source_file", "source_path", "current_chapter",
                    "clause_num", "chunk_length", "generated_time", "amend_records"
                ]
            )

            # 转换为 Document 对象 - 使用更直接的方式访问字段
            docs = []
            for hits in results:
                for hit in hits:
                    # 使用更直接的方式访问字段
                    entity_dict = hit.fields

                    doc = Document(
                        page_content=entity_dict.get("page_content", ""),
                        metadata=self._format_metadata({
                            'chunk_id': entity_dict.get("chunk_id", ""),
                            'law_field': entity_dict.get("law_field", ""),
                            'doc_type': entity_dict.get("doc_type", ""),
                            'source': entity_dict.get("source", ""),
                            'metadata_ref': entity_dict.get("metadata_ref", ""),
                            'official_org': entity_dict.get("official_org", ""),
                            'source_file': entity_dict.get("source_file", ""),
                            'source_path': entity_dict.get("source_path", ""),
                            'current_chapter': entity_dict.get("current_chapter", ""),
                            'clause_num': entity_dict.get("clause_num", ""),
                            'chunk_length': entity_dict.get("chunk_length", ""),
                            'generated_time': entity_dict.get("generated_time", ""),
                            'amend_records': entity_dict.get("amend_records", ""),
                            'score': float(hit.score)  # 确保分数是浮点数
                        })
                    )
                    docs.append(doc)

            print(f"✅ 检索到 {len(docs)} 个相关文档")
            return docs

        except Exception as e:
            print(f"❌ 检索失败: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _format_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """格式化 metadata，确保包含所有角色2字段 - 与写入代码字段一致"""
        # 定义完整的字段列表 - 与写入代码的字段结构完全匹配
        full_fields = {
            # 角色1核心字段
            'chunk_id', 'law_field', 'doc_type', 'source',
            'metadata_ref', 'official_org',
            # 角色2可能添加的字段
            'source_file', 'source_path', 'current_chapter', 'clause_num',
            'chunk_length', 'generated_time', 'amend_records',
            # 检索相关字段
            'score'
        }

        formatted_metadata = {}

        # 确保所有字段都存在，与写入时的清理逻辑一致
        for field in full_fields:
            value = metadata.get(field, "")
            # 保持与写入时相同的数据类型处理
            if isinstance(value, (str, int, float, bool)):
                formatted_metadata[field] = str(value)
            elif value is None:
                formatted_metadata[field] = ""
            else:
                formatted_metadata[field] = str(value)

        # 添加检索相关的元数据
        formatted_metadata['retrieved_time'] = time.strftime("%Y-%m-%d %H:%M:%S")
        formatted_metadata['retriever_type'] = "HKLangChainRetriever"

        return formatted_metadata

    def get_collection_info(self) -> Dict[str, Any]:
        """获取集合信息 - 显示与写入代码相同的字段结构"""
        try:
            self._ensure_connected()

            info = {
                "collection_name": self.collection_name,
                "total_entities": self._collection.num_entities,
                "schema_fields": [
                    {
                        "name": field.name,
                        "type": str(field.dtype),
                        "max_length": getattr(field, 'max_length', 'N/A')
                    }
                    for field in self._collection.schema.fields
                ],
                "indexes": [str(index) for index in self._collection.indexes]
            }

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
            self._ensure_connected()

            # 生成查询向量
            query_vector = self.embeddings.embed_query(query)
            query_vector = query_vector[:768]  # 确保维度匹配

            # 执行向量搜索
            search_params = {
                "metric_type": "L2",
                "params": {"ef": 50}
            }

            results = self._collection.search(
                data=[query_vector],
                anns_field="vector",
                param=search_params,
                limit=k,
                output_fields=[
                    "chunk_id", "law_field", "doc_type", "page_content",
                    "source", "metadata_ref", "official_org",
                    "source_file", "source_path", "current_chapter",
                    "clause_num", "chunk_length", "generated_time", "amend_records"
                ]
            )

            # 转换为 Document 对象
            scored_docs = []
            for hits in results:
                for hit in hits:
                    # 使用更直接的方式访问字段
                    entity_dict = hit.fields

                    doc = Document(
                        page_content=entity_dict.get("page_content", ""),
                        metadata=self._format_metadata({
                            'chunk_id': entity_dict.get("chunk_id", ""),
                            'law_field': entity_dict.get("law_field", ""),
                            'doc_type': entity_dict.get("doc_type", ""),
                            'source': entity_dict.get("source", ""),
                            'metadata_ref': entity_dict.get("metadata_ref", ""),
                            'official_org': entity_dict.get("official_org", ""),
                            'source_file': entity_dict.get("source_file", ""),
                            'source_path': entity_dict.get("source_path", ""),
                            'current_chapter': entity_dict.get("current_chapter", ""),
                            'clause_num': entity_dict.get("clause_num", ""),
                            'chunk_length': entity_dict.get("chunk_length", ""),
                            'generated_time': entity_dict.get("generated_time", ""),
                            'amend_records': entity_dict.get("amend_records", ""),
                        })
                    )
                    scored_docs.append((doc, float(hit.score)))

            return scored_docs

        except Exception as e:
            print(f"❌ 带分数检索失败: {e}")
            import traceback
            traceback.print_exc()
            return []

    def search_by_field(
            self,
            field_name: str,
            field_value: str,
            k: int = 10
    ) -> List[Document]:
        """按字段值搜索文档 - 支持所有角色2字段"""
        try:
            self._ensure_connected()

            # 构建查询表达式
            query_expr = f"{field_name} == '{field_value}'"

            # 执行查询 - 返回所有角色2字段
            results = self._collection.query(
                expr=query_expr,
                output_fields=[
                    "chunk_id", "law_field", "doc_type", "page_content",
                    "source", "metadata_ref", "official_org",
                    "source_file", "source_path", "current_chapter",
                    "clause_num", "chunk_length", "generated_time", "amend_records"
                ],
                limit=k
            )

            # 转换为 Document 对象 - 保持与写入时相同的metadata结构
            docs = []
            for result in results:
                doc = Document(
                    page_content=result.get("page_content", ""),
                    metadata=self._format_metadata({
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
                    })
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

    def get_document_by_id(self, chunk_id: str) -> Optional[Document]:
        """根据chunk_id获取特定文档"""
        try:
            docs = self.search_by_field("chunk_id", chunk_id, k=1)
            return docs[0] if docs else None
        except Exception as e:
            print(f"❌ 根据ID获取文档失败: {e}")
            return None

    def close_connection(self):
        """关闭连接"""
        try:
            if self._is_connected:
                connections.disconnect("default")
                self._is_connected = False
                self._collection = None
                print("✅ 已断开 Milvus 连接")
        except Exception as e:
            print(f"❌ 关闭连接失败: {e}")


def create_hk_law_retriever(
        collection_name: str = "hk_law_chunk_collection",
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        search_kwargs: Optional[Dict[str, Any]] = None
) -> HKLangChainRetriever:
    """创建香港法律检索器实例的便捷函数"""
    return HKLangChainRetriever(
        collection_name=collection_name,
        embedding_model=embedding_model,
        search_kwargs=search_kwargs
    )

def save_retriever_to_pkl(retriever: HKLangChainRetriever, pkl_path: str = "hk_law_retriever.pkl"):
    """将检索器保存为pkl文件（保存前断开连接，避免序列化资源句柄）"""
    try:
        # 保存前断开Milvus连接（连接对象不可序列化）
        retriever.close_connection()
        
        # 序列化检索器实例
        with open(pkl_path, "wb") as f:
            pickle.dump(retriever, f, protocol=4)  # 使用protocol=4兼容多数Python版本
        
        print(f"✅ 检索器已成功保存到 {pkl_path}")
        return True
    except Exception as e:
        print(f"❌ 保存pkl失败: {e}")
        import traceback
        traceback.print_exc()
        return False
def load_retriever_from_pkl(pkl_path: str) -> HKLangChainRetriever:
    """从pkl文件加载检索器（加载后需重新连接Milvus）"""
    try:
        with open(pkl_path, "rb") as f:
            retriever = pickle.load(f)
        # 重新连接Milvus（因为保存前已断开）
        retriever._ensure_connected()
        print(f"✅ 已从 {pkl_path} 加载检索器并重新连接Milvus")
        return retriever
    except Exception as e:
        print(f"❌ 加载pkl失败: {e}")
        raise

def check_milvus_collection_status():
    """检查 Milvus 集合状态 - 与写入代码兼容"""
    try:
        # 启动服务器（如果未运行）
        if not default_server.running:
            default_server.set_base_dir('./milvus_lite_data')
            default_server.start()

        connections.connect(host="127.0.0.1", port=default_server.listen_port)

        # 检查集合是否存在
        collections = utility.list_collections()
        print(f"📊 可用的集合: {collections}")

        if "hk_law_chunk_collection" in collections:
            collection = Collection("hk_law_chunk_collection")
            collection.load()
            entity_count = collection.num_entities
            print(f"✅ 集合 'hk_law_chunk_collection' 存在，包含 {entity_count} 个实体")

            # 显示字段结构
            print("📋 集合字段结构:")
            for field in collection.schema.fields:
                max_len = getattr(field, 'max_length', 'N/A')
                print(f"   - {field.name}: {field.dtype} (最大长度: {max_len})")

            connections.disconnect("default")
            return entity_count > 0
        else:
            print("❌ 集合 'hk_law_chunk_collection' 不存在")
            connections.disconnect("default")
            return False

    except Exception as e:
        print(f"❌ 检查 Milvus 状态失败: {e}")
        return False


def test_retriever_functionality():
    """测试检索器功能 - 兼容角色2的输出"""
    print("🧪 测试香港法律检索器功能...")

    try:
        # 首先检查集合状态
        if not check_milvus_collection_status():
            print("❌ 集合不存在或为空，请先运行写入程序")
            return False

        # 创建检索器
        retriever = create_hk_law_retriever(search_kwargs={"k": 3})

        # 测试1: 获取集合信息
        print("\n1. 集合信息:")
        info = retriever.get_collection_info()
        if info:
            print(f"   - 集合名称: {info.get('collection_name')}")
            print(f"   - 实体数量: {info.get('total_entities')}")
            print(f"   - 字段数量: {len(info.get('schema_fields', []))}")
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
                    chunk_id = doc.metadata.get('chunk_id', 'N/A')
                    law_field = doc.metadata.get('law_field', 'N/A')
                    score = doc.metadata.get('score', 'N/A')
                    print(f"     {i + 1}. [{chunk_id}] {law_field} - 分数: {score}")
                    print(f"        内容: {doc.page_content[:50]}...")
            else:
                print(f"     - 未找到相关文档")

        # 测试3: 带分数检索
        print("\n3. 带分数检索测试:")
        scored_docs = retriever.similarity_search_with_score("合同条款", k=2)
        if scored_docs:
            for i, (doc, score) in enumerate(scored_docs):
                chunk_id = doc.metadata.get('chunk_id', 'N/A')
                print(f"     {i + 1}. 分数: {score:.4f} - [{chunk_id}]")
        else:
            print("     - 未找到相关文档")

        # 测试4: 字段搜索
        print("\n4. 字段搜索测试:")
        field_docs = retriever.search_by_field("law_field", "民事法律>不动产转让及财产", k=2)
        if field_docs:
            for i, doc in enumerate(field_docs):
                chunk_id = doc.metadata.get('chunk_id', 'N/A')
                law_field = doc.metadata.get('law_field', 'N/A')
                print(f"     {i + 1}. [{chunk_id}] - {law_field}")
        else:
            print("     - 未找到相关文档")

        print("\n✅ 所有测试通过!")
        retriever.close_connection()
        return True

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def save_retrieval_results(docs: List[Document], filename: str = "retrieval_results.json"):
    """保存检索结果到文件 - 兼容角色2的JSONL格式"""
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
        return True

    except Exception as e:
        print(f"❌ 保存检索结果失败: {e}")
        return False


def demo_retriever_usage():
    """演示检索器使用方法"""
    print("🏛️ 香港法律文档检索系统演示...")

    # 检查系统状态
    if not check_milvus_collection_status():
        print("❌ 系统未就绪，请先运行数据写入程序")
        return

    # 创建检索器
    retriever = create_hk_law_retriever(
        search_kwargs={"k": 5}  # 默认返回5个最相关文档
    )

    # 演示基本检索
    print("\n📚 基本检索演示:")
    queries = [
        "how can i go to hongkong university?",
        "education",
        "employment"
    ]

    for query in queries:
        print(f"\n🔍 查询: '{query}'")
        docs = retriever.get_relevant_documents(query)

        print(f"   找到 {len(docs)} 个相关文档:")

        for i, doc in enumerate(docs, 1):
            metadata = doc.metadata
            print(f"   {i}. 文档ID: {metadata.get('chunk_id', 'N/A')}")
            print(f"      法律领域: {metadata.get('law_field', 'N/A')}")
            print(f"      文档类型: {metadata.get('doc_type', 'N/A')}")
            print(f"      条款号: {metadata.get('clause_num', 'N/A')}")
            print(f"      内容预览: {doc.page_content[:80]}...")
            print(f"      来源: {metadata.get('source', 'N/A')}")
            print(f"      相似度: {metadata.get('score', 'N/A')}")
            print("      " + "-" * 40)

    # 保存检索结果
    if docs:
        save_retrieval_results(docs, "hk_law_retrieval_demo.json")

    # 显示集合信息
    info = retriever.get_collection_info()
    print(f"\n📊 系统信息:")
    print(f"   总文档数: {info.get('total_entities', 'N/A')}")
    print(f"   集合名称: {info.get('collection_name', 'N/A')}")
    print(f"   支持字段: {len(info.get('schema_fields', []))} 个")

    # 关闭连接
    retriever.close_connection()


# 命令行接口
def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="香港法律文档检索系统")
    parser.add_argument("--test", action="store_true", help="运行功能测试")
    parser.add_argument("--demo", action="store_true", help="运行演示")
    parser.add_argument("--query", type=str, help="执行查询")
    parser.add_argument("--count", type=int, default=5, help="返回结果数量")
    parser.add_argument("--check", action="store_true", help="检查系统状态")
    parser.add_argument("--save-pkl", type=str, help="将检索器保存为pkl文件（如 --save-pkl ./hk_law_retriever.pkl）")
    args = parser.parse_args()

    if args.check:
        check_milvus_collection_status()

    elif args.test:
        test_retriever_functionality()

    elif args.demo:
        demo_retriever_usage()

    elif args.query:
        retriever = create_hk_law_retriever(search_kwargs={"k": args.count})
        docs = retriever.get_relevant_documents(args.query)

        print(f"\n🔍 查询: '{args.query}'")
        print(f"📊 找到 {len(docs)} 个相关文档:\n")

        for i, doc in enumerate(docs, 1):
            metadata = doc.metadata
            print(f"{i}. [{metadata.get('chunk_id', 'N/A')}]")
            print(f"   领域: {metadata.get('law_field', 'N/A')}")
            print(f"   类型: {metadata.get('doc_type', 'N/A')}")
            print(f"   相似度: {metadata.get('score', 'N/A')}")
            print(f"   内容: {doc.page_content[:100]}...")
            print()

        retriever.close_connection()
    elif args.save_pkl:
        # 创建检索器
        retriever = create_hk_law_retriever()
        # 保存为pkl
        save_retriever_to_pkl(retriever, args.save_pkl)
    else:
        # 默认运行演示
        demo_retriever_usage()


if __name__ == "__main__":
    main()