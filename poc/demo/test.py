import json

def load_jsonl_manually(file_path: str):
    """手动解析JSON Lines文件（每行一个JSON对象）"""
    docs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                data = json.loads(line)  # 每行解析为独立JSON
                # 提取page_content和metadata（根据你的数据结构调整字段名）
                doc = {
                    "page_content": data.get("page_content", ""),
                    "metadata": data.get("metadata", {})
                }
                docs.append(doc)
            except json.JSONDecodeError as e:
                print(f"⚠️ 第{line_num}行JSON格式错误，已跳过：{e}")
    print(f"✅ 手动解析完成，共加载{len(docs)}条Document（跳过{line_num - len(docs)}条错误行）")
    return docs

# 在load_role2_documents中调用手动解析函数
def load_role2_documents(doc_jsonl_path: str = "hk_law_langchain_docs.jsonl"):
    try:
        return load_jsonl_manually(doc_jsonl_path)
    except FileNotFoundError:
        print(f"❌ 未找到文件：{doc_jsonl_path}")
        raise