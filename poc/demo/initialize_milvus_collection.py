"""
Milvus Lite 集合初始化脚本 - 修复参数错误版本
"""
try:
    from pymilvus import MilvusClient, connections, DataType, CollectionSchema, FieldSchema, Collection
    from milvus import default_server
except ImportError:
    print("请安装: pip install milvus pymilvus")
    exit(1)

import json

def initialize_milvus_collection(embedding_dim=768):
    """初始化 Milvus Lite 集合 - 使用正确的参数"""

    print(f"🔧 初始化 Milvus Lite 集合，维度: {embedding_dim} 维")

    # 启动 Milvus Lite 服务器（如果未运行）
    if not default_server.running:
        print("🚀 启动 Milvus Lite 服务器...")
        default_server.start()

    # 连接到服务器
    connections.connect(
        alias="default",
        host="localhost",
        port=default_server.listen_port
    )

    # 创建 MilvusClient
    client = MilvusClient(
        uri=f"http://localhost:{default_server.listen_port}"
    )

    # 检查集合是否存在
    collections = client.list_collections()
    if "hk_law_chunk_collection" in collections:
        print("✅ 集合已存在")
        try:
            collection_stats = client.get_collection_stats("hk_law_chunk_collection")
            print(f"📊 集合统计: {collection_stats}")
            return True
        except Exception as e:
            print(f"⚠️ 检查集合失败: {e}")
            client.drop_collection("hk_law_chunk_collection")

    # 使用正确的方式创建集合
    try:
        # 方法1: 使用 MilvusClient 的简化创建方式
        # 注意: 这里使用正确的参数名称
        schema = client.create_schema(
            auto_id=False,
            enable_dynamic_field=True
        )

        schema.add_field(field_name="chunk_id", datatype=DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field(field_name="law_field", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="doc_type", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=256)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=embedding_dim)

        # 创建索引参数
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="AUTOINDEX",
            metric_type="L2"
        )

        # 创建集合
        client.create_collection(
            collection_name="hk_law_chunk_collection",
            schema=schema,
            index_params=index_params
        )

        print(f"✅ 集合创建成功: hk_law_chunk_collection ({embedding_dim}维)")
        return True

    except Exception as e:
        print(f"❌ 方法1失败: {e}")
        print("🔄 尝试方法2...")
        return initialize_with_pymilvus_directly(embedding_dim)

def initialize_with_pymilvus_directly(embedding_dim=768):
    """使用 pymilvus 直接创建集合"""
    try:
        # 定义字段
        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="law_field", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=embedding_dim)
        ]

        # 创建 schema
        schema = CollectionSchema(fields, description="香港法律文档向量集合")

        # 创建集合
        collection = Collection(
            name="hk_law_chunk_collection",
            schema=schema,
            using='default'
        )

        # 创建索引
        index_params = {
            "index_type": "AUTOINDEX",
            "metric_type": "L2",
            "params": {}
        }

        collection.create_index("vector", index_params)
        print(f"✅ 方法2成功: 集合创建完成 ({embedding_dim}维)")
        return True

    except Exception as e:
        print(f"❌ 方法2失败: {e}")
        print("🔄 尝试方法3: 使用最简单的创建方式...")
        return initialize_simple_way(embedding_dim)

def initialize_simple_way(embedding_dim=768):
    """使用最简单的方式创建集合"""
    try:
        client = MilvusClient(
            uri=f"http://localhost:{default_server.listen_port}"
        )

        # 使用最简化的参数创建集合
        client.create_collection(
            collection_name="hk_law_chunk_collection",
            dimension=embedding_dim,
            auto_id=False
        )

        print(f"✅ 方法3成功: 集合创建完成 ({embedding_dim}维)")
        return True

    except Exception as e:
        print(f"❌ 所有方法都失败: {e}")
        return False

if __name__ == "__main__":
    success = initialize_milvus_collection(embedding_dim=768)
    if success:
        print("🎉 Milvus Lite 集合初始化完成!")
    else:
        print("💥 初始化失败，请检查错误信息")