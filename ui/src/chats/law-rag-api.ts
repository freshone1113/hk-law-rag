// src/chats/law-rag-api.ts
import { ref } from 'vue';

// 定义法律查询的请求参数（和后端rag_api.py的入参对齐）
interface LawRagRequest {
  query: string;
  model: string;
  top_k?: number;
  keyword_top_n?: number;
  char_limit?: number;
  include_prompt?: boolean;
}

// 定义法律查询的响应结果（和后端rag_api.py的返回对齐）
interface LawRagResponse {
  answer: string;
  retrieved_sources: string[];
}

// 封装法律查询的API请求函数
export async function fetchLawAnswer(params: LawRagRequest): Promise<LawRagResponse> {
  const response = await fetch('http://127.0.0.1:8000/rag', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      query: params.query,
      model: params.model,
      top_k: params.top_k || 6,
      keyword_top_n: params.keyword_top_n || 6,
      char_limit: params.char_limit || 2000,
      include_prompt: params.include_prompt || false,
    }),
  });

  if (!response.ok) {
    throw new Error('法律查询接口请求失败');
  }

  return response.json();
}

// 封装可复用的查询逻辑（结合Vue响应式）
export function useLawQuery() {
  const answer = ref('');
  const sources = ref<string[]>([]);
  const loading = ref(false);

  const queryLaw = async (question: string, model: string = 'qwen3:4b') => {
    loading.value = true;
    try {
      const result = await fetchLawAnswer({ query: question, model });
      answer.value = result.answer;
      sources.value = result.retrieved_sources;
    } catch (error) {
      console.error('法律查询失败:', error);
    } finally {
      loading.value = false;
    }
  };

  return { answer, sources, loading, queryLaw };
}