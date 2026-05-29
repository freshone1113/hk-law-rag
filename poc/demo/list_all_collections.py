"""
列出所有 Milvus Lite 集合
"""
try:
    from pymilvus import connections, utility
    from milvus import default_server
except ImportError:
    print("请安装: pip install milvus pymilvus")
    exit(1)


def list_all_collections():
    """列出所有集合"""

    print("📋 列出所有 Milvus Lite 集合...")

    # 启动服务器
    if not default_server.running:
        default_server.start()
        print(f"✅ Milvus Lite 已启动，端口: {default_server.listen_port}")

    # 连接
    connections.connect(host="localhost", port=default_server.listen_port)

    # 获取所有集合
    collections = utility.list_collections()

    if not collections:
        print("❌ 没有找到任何集合")
        return

    print(f"✅ 找到 {len(collections)} 个集合:")
    for i, collection_name in enumerate(collections, 1):
        print(f"  {i}. {collection_name}")

        # 获取集合信息
        try:
            from pymilvus import Collection
            collection = Collection(collection_name)
            print(f"     实体数量: {collection.num_entities}")

            # 获取字段
            schema = collection.schema
            fields = [field.name for field in schema.fields]
            print(f"     字段: {fields}")

        except Exception as e:
            print(f"     获取信息失败: {e}")


if __name__ == "__main__":
    list_all_collections()