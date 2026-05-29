from langchain_community.vectorstores import Milvus
from langchain_community.embeddings import HuggingFaceEmbeddings
from milvus import default_server
from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection, MilvusException
from langchain_core.documents import Document
import csv
from datetime import datetime
import json
import sys

# -------------------------- 全局常量 (统一管理字段长度限制) --------------------------
FIELD_MAX_LENGTHS = {
    "chunk_id": 64,
    "law_field": 128,
    "doc_type": 64,
    "page_content": 65535,  # 核心：page_content 最大 65535 字节
    "source": 512,
    "metadata_ref": 512,
    "official_org": 128,
    "source_file": 512,
    "source_path": 512,
    "current_chapter": 128,
    "clause_num": 32,
    "chunk_length": 16,
    "generated_time": 32,
    "amend_records": 512,
}
EMBEDDING_DIM = 768
COLLECTION_NAME = "hk_law_chunk_collection"

# -------------------------- 工具函数 --------------------------
def load_law_docs(jsonl_path):
    """加载法律文档JSONL文件，生成LangChain的Document列表（基础校验）"""
    docs = []
    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if "page_content" not in data or "metadata" not in data:
                        print(f"第{line_num}行跳过：缺少 page_content 或 metadata")
                        continue
                    docs.append(Document(page_content=data["page_content"], metadata=data["metadata"]))
                except json.JSONDecodeError:
                    print(f"第{line_num}行跳过：JSON格式错误")
                except Exception as e:
                    print(f"第{line_num}行跳过：未知错误 - {str(e)[:50]}")
        print(f"成功加载 {len(docs)} 个法律文档分块")
    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 {jsonl_path}")
        sys.exit(1)
    return docs

def truncate_by_bytes(s, max_bytes):
    """
    按字节长度截断字符串，确保UTF-8编码后不超过max_bytes。
    :param s: 输入字符串
    :param max_bytes: 最大字节长度
    :return: 截断后的字符串
    """
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)
        
    encoded = s.encode('utf-8')
    if len(encoded) <= max_bytes:
        return s
    return encoded[:max_bytes].decode('utf-8', errors='ignore')

def clean_and_truncate_doc(doc):
    """清理单个文档：截断所有超长字段（按字节数）"""
    truncated_fields = []

    original_page_content = doc.page_content
    truncated_page_content = truncate_by_bytes(original_page_content, FIELD_MAX_LENGTHS["page_content"])
    if len(original_page_content.encode('utf-8')) != len(truncated_page_content.encode('utf-8')):
        truncated_fields.append("page_content")

    cleaned_metadata = {}
    for field_name, max_len in FIELD_MAX_LENGTHS.items():
        if field_name in ["page_content", "vector"]:
            continue
        value = doc.metadata.get(field_name, "")
        truncated_value = truncate_by_bytes(value, max_len)
        cleaned_metadata[field_name] = truncated_value
        if len(str(value).encode('utf-8')) > max_len:
            truncated_fields.append(field_name)

    cleaned_metadata.setdefault("chunk_id", f"DEFAULT_{datetime.now().strftime('%Y%m%d%H%M%S%f')[:-3]}")
    cleaned_metadata.setdefault("law_field", "民事法律>不动产转让及财产")
    cleaned_metadata.setdefault("doc_type", "未知")
    cleaned_metadata.setdefault("source", "未知")

    return Document(page_content=truncated_page_content, metadata=cleaned_metadata), truncated_fields

def prepare_documents(docs):
    """批量准备文档：清理+截断所有字段"""
    prepared_docs = []
    total_truncated_docs = 0

    for doc in docs:
        cleaned_doc, truncated_fields = clean_and_truncate_doc(doc)
        prepared_docs.append(cleaned_doc)
        if truncated_fields:
            total_truncated_docs += 1

    print(f"\n文档处理完成：共 {len(prepared_docs)} 个有效文档")
    if total_truncated_docs > 0:
        print(f"⚠️  有 {total_truncated_docs} 个文档因字段超长被截断。")
    else:
        print("✅ 所有文档字段均符合长度限制。")

    return prepared_docs

def recreate_milvus_collection():
    """重新创建 Milvus 集合"""
    connections.connect(host="127.0.0.1", port=default_server.listen_port)

    if utility.has_collection(COLLECTION_NAME):
        utility.drop_collection(COLLECTION_NAME)
        print(f"✅ 已删除旧集合 {COLLECTION_NAME}")

    fields = [
        FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["chunk_id"]),
        FieldSchema(name="law_field", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["law_field"]),
        FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["doc_type"]),
        FieldSchema(name="page_content", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["page_content"]),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["source"]),
        FieldSchema(name="metadata_ref", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["metadata_ref"]),
        FieldSchema(name="official_org", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["official_org"]),
        FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["source_file"]),
        FieldSchema(name="source_path", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["source_path"]),
        FieldSchema(name="current_chapter", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["current_chapter"]),
        FieldSchema(name="clause_num", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["clause_num"]),
        FieldSchema(name="chunk_length", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["chunk_length"]),
        FieldSchema(name="generated_time", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["generated_time"]),
        FieldSchema(name="amend_records", dtype=DataType.VARCHAR, max_length=FIELD_MAX_LENGTHS["amend_records"]),
    ]

    schema = CollectionSchema(fields=fields, description="香港法律文档分块向量库", enable_dynamic_field=False)
    collection = Collection(name=COLLECTION_NAME, schema=schema)

    index_params = {"metric_type": "L2", "index_type": "HNSW", "params": {"M": 16, "efConstruction": 200}}
    collection.create_index("vector", index_params)
    print(f"✅ 已创建新集合 {COLLECTION_NAME}，索引构建完成")

    connections.disconnect("default")

def insert_documents_to_milvus(prepared_docs, embeddings, batch_size=50):
    """批量将文档写入 Milvus（兼容旧版本 pymilvus）"""
    connections.connect(host="127.0.0.1", port=default_server.listen_port)
    collection = Collection(COLLECTION_NAME)

    total_docs = len(prepared_docs)
    success_count = 0
    failed_batches = []

    print(f"\n开始批量写入 Milvus：共 {total_docs} 个文档，批次大小 {batch_size}")

    for i in range(0, total_docs, batch_size):
        batch_start = datetime.now()
        batch_docs = prepared_docs[i:i + batch_size]
        batch_num = i // batch_size + 1
        batch_len = len(batch_docs)
        batch_chunk_ids = [doc.metadata["chunk_id"] for doc in batch_docs]

        try:
            # 生成向量
            texts = [doc.page_content for doc in batch_docs]
            vectors = embeddings.embed_documents(texts)
            vectors = [vec[:EMBEDDING_DIM] for vec in vectors]
            vectors = [vec + [0.0]*(EMBEDDING_DIM - len(vec)) for vec in vectors]

            # 准备插入的数据（按字段分组）
            entities = [
                [doc.metadata["chunk_id"] for doc in batch_docs],
                [doc.metadata["law_field"] for doc in batch_docs],
                [doc.metadata["doc_type"] for doc in batch_docs],
                [doc.page_content for doc in batch_docs],
                vectors,
                [doc.metadata["source"] for doc in batch_docs],
                [doc.metadata["metadata_ref"] for doc in batch_docs],
                [doc.metadata["official_org"] for doc in batch_docs],
                [doc.metadata["source_file"] for doc in batch_docs],
                [doc.metadata["source_path"] for doc in batch_docs],
                [doc.metadata["current_chapter"] for doc in batch_docs],
                [doc.metadata["clause_num"] for doc in batch_docs],
                [doc.metadata["chunk_length"] for doc in batch_docs],
                [doc.metadata["generated_time"] for doc in batch_docs],
                [doc.metadata["amend_records"] for doc in batch_docs],
            ]

            # 执行插入（旧版本中失败会直接抛异常）
            collection.insert(entities)
            
            # 如果没有抛异常，说明插入成功
            success_count += batch_len
            batch_duration = (datetime.now() - batch_start).total_seconds()
            print(f"✅ 批次 {batch_num}：成功写入 {batch_len} 个文档 (耗时: {batch_duration:.2f}s)")

        except MilvusException as e:
            # 捕获 Milvus 特定异常
            error_msg = str(e)[:100]
            failed_batches.append({"批次号": batch_num, "错误信息": error_msg})
            print(f"❌ 批次 {batch_num}：写入失败 - Milvus 错误：{error_msg}")
        except Exception as e:
            # 捕获其他未知异常
            error_msg = str(e)[:100]
            failed_batches.append({"批次号": batch_num, "错误信息": error_msg})
            print(f"❌ 批次 {batch_num}：写入失败 - 未知错误：{error_msg}")

    # 确保数据持久化
    collection.flush()
    connections.disconnect("default")

    return success_count, failed_batches

# -------------------------- 主流程 --------------------------
def main():
    # 1. 启动 Milvus Lite 服务器
    print("🚀 启动 Milvus Lite 服务器...")
    default_server.set_base_dir('./milvus_lite_data')
    default_server.start()
    print(f"✅ Milvus Lite 运行在端口：{default_server.listen_port}")

    try:
        # 2. 重新创建集合
        print("\n🔧 初始化 Milvus 集合...")
        recreate_milvus_collection()

        # 3. 加载嵌入模型
        print("\n📦 加载嵌入模型...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        print("✅ 嵌入模型加载完成")

        # 4. 加载并处理文档
        print("\n📄 加载并处理法律文档...")
        docs = load_law_docs("F:\juese4_de\CS-5481-master\poc\demo\hk_law_langchain_docs.jsonl")
        if not docs:
            print("❌ 未加载到任何文档，程序退出")
            return
        prepared_docs = prepare_documents(docs)

        # 5. 批量写入 Milvus
        success_count, failed_batches = insert_documents_to_milvus(prepared_docs, embeddings, batch_size=50)

        # 6. 验证并生成报告
        print("\n" + "="*60)
        print("🎉 写入任务完成报告")
        print("="*60)
        print(f"📝 总文档数：{len(prepared_docs)}")
        print(f"✅ 成功写入：{success_count}")
        print(f"❌ 写入失败：{len(prepared_docs) - success_count}")
        if failed_batches:
            print(f"\n⚠️  失败批次详情（共 {len(failed_batches)} 个）：")
            for batch in failed_batches:
                print(f"   - 批次 {batch['批次号']}：{batch['错误信息']}")

    except KeyboardInterrupt:
        print("\n\n⚠️  程序被用户手动中断。")
    except Exception as e:
        print(f"\n\n❌ 程序执行过程中发生严重错误：{str(e)}")
    finally:
        # 7. 停止 Milvus Lite 服务器
        print("\n🛑 正在停止 Milvus Lite 服务器...")
        default_server.stop()
        print("✅ Milvus Lite 服务器已停止。")

if __name__ == "__main__":
    main()