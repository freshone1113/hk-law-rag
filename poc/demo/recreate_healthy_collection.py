from milvus import default_server
from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
import time


def recreate_healthy_collection():
    """重新创建健康的集合"""

    print("🔧 重新创建健康的集合...")

    default_server.set_base_dir('./milvus_lite_data')
    default_server.start()
    time.sleep(3)

    connections.connect(host="127.0.0.1", port=19530)

    # 删除损坏的集合
    if utility.has_collection("hk_law_chunk_collection"):
        print("🗑️ 删除损坏的集合...")
        utility.drop_collection("hk_law_chunk_collection")
        print("✅ 已删除损坏的集合")

    # 创建健康的集合结构 - 使用角色2的实际字段
    fields = [
        # 主键字段
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),

        # 向量字段
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768),

        # 内容字段
        FieldSchema(name="page_content", dtype=DataType.VARCHAR, max_length=65535),

        # 元数据字段
        FieldSchema(name="law_field", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="metadata_ref", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="official_org", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="source_path", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="current_chapter", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="clause_num", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="chunk_length", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(name="generated_time", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="amend_records", dtype=DataType.VARCHAR, max_length=512),
    ]

    schema = CollectionSchema(
        fields=fields,
        description="香港法律文档向量库 - 修复版本",
        enable_dynamic_field=False
    )

    collection = Collection("hk_law_chunk_collection", schema)

    # 创建索引
    index_params = {
        "metric_type": "L2",
        "index_type": "HNSW",
        "params": {"M": 16, "efConstruction": 200}
    }
    collection.create_index("vector", index_params)

    print("✅ 健康集合创建完成")
    print("📋 字段结构 (15个字段):")
    for field in fields:
        print(f"  - {field.name} ({field.dtype})")

    # 测试集合是否健康
    try:
        collection.load()
        print("✅ 集合加载测试成功")
        collection.release()
    except Exception as e:
        print(f"❌ 集合加载测试失败: {e}")

    connections.disconnect("default")
    return True


if __name__ == "__main__":
    recreate_healthy_collection()