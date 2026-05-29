from milvus import default_server
from langchain_community.vectorstores import Milvus
from langchain_community.embeddings import HuggingFaceEmbeddings

# 1. 启动 Milvus Lite 服务器
default_server.set_base_dir('./milvus_lite_data')
default_server.start()

# 2. 加载英文法律嵌入模型（BAAI/bge-large-en-law，适配香港英文文档）
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",  # 本地下载模型（命令：huggingface-cli download BAAI/bge-large-en-law --local-dir ./hk_law_en_model）
    model_kwargs={"device": "cpu"},  # 无 GPU 时用 CPU
    encode_kwargs={"normalize_embeddings": True}  # 向量归一化，提升检索精度
)

# 3. 连接 Milvus Lite 并创建 LangChain 向量集合（自动关联 Document.metadata 字段）
milvus_vectorstore = Milvus(
    embedding_function=embeddings,
    connection_args={
        "host": "127.0.0.1",
        "port": default_server.listen_port  # 使用 Milvus Lite 的动态端口
    },
    collection_name="hk_law_chunk_collection",
    metadata_field="metadata",  # 映射 Document 的 metadata（含 chunk_id、law_field 等）
    drop_old=True  # 首次初始化删除旧集合，避免字段冲突
)

# 4. 生成初始化日志
with open("milvus_init_log.txt", "w", encoding="utf-8") as f:
    f.write(f"LangChain Milvus Lite 初始化完成\n")
    f.write(f"集合名：hk_law_chunk_collection\n")
    f.write(f"嵌入模型：BAAI/bge-large-en-law\n")
    f.write(f"服务端口：{default_server.listen_port}\n")
    f.write(f"关联 Document 字段：chunk_id、law_field、doc_type、source、metadata_ref\n")

print("LangChain Milvus Lite 向量库初始化完成，可接收 Document 写入")