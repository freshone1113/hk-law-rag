from milvus import default_server
from pymilvus import connections, utility, Collection
import time


def diagnose_retriever_issue():
    """诊断检索器问题的根本原因"""

    print("🔍 开始诊断检索器问题...")

    # 启动 Milvus
    default_server.set_base_dir('./milvus_lite_data')
    default_server.start()
    time.sleep(3)

    connections.connect(host="127.0.0.1", port=19530)

    print("📋 检查集合状态...")

    # 检查集合是否存在
    collections = utility.list_collections()
    print(f"✅ 现有集合: {collections}")

    if "hk_law_chunk_collection" not in collections:
        print("❌ 目标集合 'hk_law_chunk_collection' 不存在")
        return False

    # 加载集合
    collection = Collection("hk_law_chunk_collection")
    collection.load()

    # 检查实体数量
    entity_count = collection.num_entities
    print(f"📊 集合实体数量: {entity_count}")

    if entity_count == 0:
        print("❌ 集合为空，没有数据")
        return False

    # 检查字段结构
    schema = collection.schema
    print("\n📋 集合字段结构:")
    for field in schema.fields:
        print(f"  - {field.name} ({field.dtype})")

    # 检查 LangChain 必需字段是否存在
    required_fields = ["pk", "vector", "text"]
    missing_fields = []
    existing_fields = [field.name for field in schema.fields]

    for field in required_fields:
        if field not in existing_fields:
            missing_fields.append(field)

    if missing_fields:
        print(f"\n❌ 缺少 LangChain 必需字段: {missing_fields}")
        print("💡 问题原因: LangChain Milvus 类期望找到这些字段")
    else:
        print(f"\n✅ 所有 LangChain 必需字段都存在")

    # 检查主键字段
    primary_field = None
    for field in schema.fields:
        if field.is_primary:
            primary_field = field.name
            break

    print(f"\n🔑 主键字段: {primary_field}")

    if primary_field != "pk":
        print(f"❌ 主键字段应该是 'pk'，但实际是 '{primary_field}'")
        print("💡 问题原因: LangChain 期望主键字段名为 'pk'")

    # 检查向量字段
    vector_fields = [field.name for field in schema.fields if field.dtype.name == "FLOAT_VECTOR"]
    print(f"\n🔢 向量字段: {vector_fields}")

    if "vector" not in vector_fields:
        print("❌ 缺少 'vector' 向量字段")

    # 检查文本字段
    text_fields = [field.name for field in schema.fields if
                   field.dtype.name == "VARCHAR" and field.name in ["text", "page_content"]]
    print(f"\n📝 文本字段: {text_fields}")

    if "text" not in text_fields:
        print("❌ 缺少 'text' 文本字段")
        print("💡 LangChain 期望文本字段名为 'text'")

    # 采样检查数据
    print(f"\n🔎 数据采样检查:")
    try:
        sample_data = collection.query(
            expr="",
            output_fields=existing_fields[:5],  # 只检查前5个字段
            limit=2
        )

        for i, item in enumerate(sample_data):
            print(f"\n  文档 {i + 1}:")
            for field in existing_fields[:5]:
                value = item.get(field, "N/A")
                if field == "vector" and isinstance(value, list):
                    value = f"向量[{len(value)}维]"
                elif isinstance(value, str) and len(value) > 50:
                    value = value[:50] + "..."
                print(f"    {field}: {value}")

    except Exception as e:
        print(f"   采样失败: {e}")

    # 分析问题根源
    print(f"\n🎯 问题分析:")
    if missing_fields:
        print(f"  ❌ 根本问题: 集合缺少 LangChain 必需的字段 {missing_fields}")
        print(f"  💡 解决方案: 需要创建包含 'pk', 'vector', 'text' 字段的集合")
    elif primary_field != "pk":
        print(f"  ❌ 根本问题: 主键字段名不正确")
        print(f"  💡 解决方案: 主键字段必须命名为 'pk'")
    else:
        print(f"  ✅ 字段结构正确，可能是其他问题")

    connections.disconnect("default")
    return True


if __name__ == "__main__":
    diagnose_retriever_issue()