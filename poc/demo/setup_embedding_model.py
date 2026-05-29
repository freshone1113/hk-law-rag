"""
设置768维嵌入模型
"""
from langchain_community.embeddings import HuggingFaceEmbeddings
import os


def setup_768d_embedding_model():
    """设置768维嵌入模型"""

    # 使用768维的嵌入模型
    model_name = "BAAI/bge-base-en"  # 768维

    print(f"🔧 设置768维嵌入模型: {model_name}")

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32
        }
    )

    # 测试维度
    test_text = "香港物业转让条例"
    vector = embeddings.embed_query(test_text)

    print(f"✅ 嵌入模型维度: {len(vector)} 维")

    # 保存模型配置
    model_config = {
        "model_name": model_name,
        "dimension": len(vector),
        "description": "768维英文嵌入模型，适用于香港法律文档"
    }

    with open("embedding_model_config.json", "w", encoding="utf-8") as f:
        import json
        json.dump(model_config, f, ensure_ascii=False, indent=2)

    return embeddings, len(vector)


if __name__ == "__main__":
    embeddings, dim = setup_768d_embedding_model()
    print(f"🎉 768维嵌入模型设置完成，维度: {dim}")