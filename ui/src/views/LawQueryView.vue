<template>
  <div class="min-h-screen bg-gradient-to-b from-slate-50 to-slate-100 dark:from-slate-900 dark:to-slate-800 flex flex-col">
    <!-- Header -->
    <header class="bg-white/80 dark:bg-slate-800/80 backdrop-blur-sm border-b border-slate-200 dark:border-slate-700 sticky top-0 z-10">
      <div class="container mx-auto px-4 py-4 flex items-center justify-between">
        <div class="flex items-center gap-2">
          <svg class="w-6 h-6 text-blue-600 dark:text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 3v4M3 5h4M6 17v4m-2-2h4m5-16l2.286 6.857L21 12l-5.714 2.143L13 21l-2.286-6.857L5 12l5.714-2.143L13 3z" />
          </svg>
          <h1 class="text-xl font-bold text-slate-800 dark:text-white">Hong Kong Legal Assistant</h1>
        </div>
        <div class="flex items-center">
          <!-- 替换 PrimeVue Button 为原生按钮 -->
          <button 
            class="p-2 mr-2 rounded-full hover:bg-slate-100 dark:hover:bg-slate-700 transition-colors"
            @click="showHelp = true"
          >
            <i class="pi pi-question-circle text-slate-600 dark:text-slate-400"></i>
          </button>
          
          <!-- 替换 PrimeVue ToggleButton 为原生按钮组 -->
          <div class="relative w-12 h-12" @click="isDarkMode = !isDarkMode">
            <button class="w-full h-full rounded-full flex items-center justify-center transition-colors" 
              :class="isDarkMode ? 'bg-slate-700' : 'bg-yellow-200'">
              <i :class="isDarkMode ? 'pi pi-moon text-white' : 'pi pi-sun text-amber-700'"></i>
            </button>
          </div>
        </div>
      </div>
    </header>

    <!-- Main Content -->
    <main class="flex-1 container mx-auto px-4 py-8 max-w-4xl">
      <!-- Query Card -->
      <div class="bg-white dark:bg-slate-800 rounded-xl shadow-lg overflow-hidden transition-all duration-300 hover:shadow-xl mb-8">
        <div class="p-6">
          <h2 class="text-2xl font-bold text-slate-800 dark:text-white mb-6">Legal Query Assistant</h2>
          
          <!-- Query Form -->
          <div class="space-y-4">
            <div>
              <label class="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Ask a Legal Question</label>
              <!-- 替换 PrimeVue Textarea 为原生 textarea -->
              <textarea 
                v-model="question" 
                rows="4" 
                placeholder="e.g., What are the penalties for forgery under Hong Kong law?"
                class="w-full p-3 border border-slate-300 dark:border-slate-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 dark:bg-slate-700 dark:text-white resize-none"
                @keydown.enter.exact.prevent="handleQuery"
                @keydown.enter.shift.exact.prevent="question += '\n'"
              ></textarea>
            </div>

            <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label class="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Select Model</label>
                <!-- 原生 select 元素 -->
                <select 
                  v-model="selectedModel" 
                  class="w-full p-3 border border-slate-300 dark:border-slate-600 rounded-lg bg-white dark:bg-slate-700 text-slate-800 dark:text-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
                >
                  <option value="qwen3:4b">Qwen3-4B</option>
                  <option value="qwen3:8b">Qwen3-8B (More Powerful)</option>
                </select>
              </div>

              <div class="flex items-end">
                <!-- 替换 PrimeVue Button 为原生按钮 -->
                <button 
                  @click="handleQuery" 
                  :disabled="loading || !question.trim()"
                  class="w-full bg-blue-600 hover:bg-blue-700 text-white rounded-lg p-3 font-medium transition-all duration-300 flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  <span>Submit Query</span>
                  <!-- 替换 PrimeVue Spinner 为简单加载动画 -->
                  <div v-if="loading" class="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Results Card -->
      <div v-if="answer" class="bg-white dark:bg-slate-800 rounded-xl shadow-lg overflow-hidden transition-all duration-300 hover:shadow-xl">
        <div class="p-6">
          <!-- AI Answer -->
          <div class="mb-8">
            <div class="flex items-center gap-2 mb-4">
              <svg class="w-5 h-5 text-blue-600 dark:text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2" />
              </svg>
              <h2 class="text-xl font-bold text-slate-800 dark:text-white">Legal Answer</h2>
            </div>
            <div class="prose dark:prose-invert max-w-none text-slate-700 dark:text-slate-300">
              {{ answer }}
            </div>
          </div>

          <!-- Reference Sources -->
          <div>
            <div class="flex items-center gap-2 mb-4">
              <svg class="w-5 h-5 text-blue-600 dark:text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <h2 class="text-xl font-bold text-slate-800 dark:text-white">Reference Provisions</h2>
            </div>
            
            <div v-if="filteredSources.length > 0" class="space-y-4">
              <div v-for="(source, index) in filteredSources" :key="index" class="bg-slate-50 dark:bg-slate-700/50 rounded-lg p-4 border border-slate-200 dark:border-slate-700">
                <div class="font-medium text-slate-800 dark:text-white mb-1">{{ source.source }}</div>
                <div class="text-sm text-slate-600 dark:text-slate-400">{{ source.snippet }}</div>
              </div>
            </div>
            
            <div v-else class="text-slate-500 dark:text-slate-400 italic">
              No specific reference provisions were identified for this query.
            </div>
          </div>
        </div>
      </div>

      <!-- Empty State -->
      <div v-if="!answer && !loading" class="text-center py-16 text-slate-500 dark:text-slate-400">
        <svg class="w-16 h-16 mx-auto mb-4 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
        </svg>
        <h3 class="text-lg font-medium mb-2">Ready to Assist with Your Legal Questions</h3>
        <p class="max-w-md mx-auto">Enter your legal query above to receive a comprehensive answer based on Hong Kong law.</p>
      </div>

      <!-- Loading State -->
      <div v-if="loading" class="text-center py-16">
        <!-- 原生加载动画 -->
        <div class="w-12 h-12 border-4 border-blue-200 border-t-blue-600 rounded-full animate-spin mx-auto mb-4"></div>
        <h3 class="text-lg font-medium text-slate-700 dark:text-slate-300 mb-2">Processing Your Query</h3>
        <p class="text-slate-500 dark:text-slate-400 max-w-md mx-auto">We're analyzing your question and retrieving relevant legal information.</p>
      </div>
    </main>

    <!-- Footer -->
    <footer class="bg-white dark:bg-slate-800 border-t border-slate-200 dark:border-slate-700 py-4">
      <div class="container mx-auto px-4 text-center text-sm text-slate-500 dark:text-slate-400">
        <p>© 2025 Hong Kong Legal Assistant. For informational purposes only. Not legal advice.</p>
      </div>
    </footer>

    <!-- Help Dialog (用原生 div 实现) -->
    <div v-if="showHelp" class="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4">
      <div class="bg-white dark:bg-slate-800 rounded-xl shadow-xl max-w-lg w-full max-h-[90vh] overflow-auto">
        <div class="p-6 border-b border-slate-200 dark:border-slate-700 flex justify-between items-center">
          <h3 class="text-xl font-bold text-slate-800 dark:text-white">How to Use the Legal Assistant</h3>
          <button @click="showHelp = false" class="text-slate-500 hover:text-slate-700 dark:hover:text-slate-300">
            <i class="pi pi-times"></i>
          </button>
        </div>
        <div class="p-6 space-y-4">
          <div>
            <h4 class="font-medium text-slate-800 dark:text-white">Asking Questions</h4>
            <p class="text-slate-600 dark:text-slate-400">Enter your legal question in clear English. Be specific about the legal issue you're asking about.</p>
          </div>
          <div>
            <h4 class="font-medium text-slate-800 dark:text-white">Example Queries</h4>
            <ul class="list-disc pl-5 text-slate-600 dark:text-slate-400">
              <li>What is the penalty for theft under Hong Kong law?</li>
              <li>How does contract termination work in Hong Kong?</li>
              <li>What are the requirements for a valid will?</li>
            </ul>
          </div>
          <div>
            <h4 class="font-medium text-slate-800 dark:text-white">Disclaimer</h4>
            <p class="text-slate-600 dark:text-slate-400">This tool provides general legal information only and should not be considered as legal advice. For specific legal matters, consult a qualified lawyer.</p>
          </div>
        </div>
        <div class="p-4 border-t border-slate-200 dark:border-slate-700">
          <button 
            @click="showHelp = false" 
            class="w-full bg-blue-600 hover:bg-blue-700 text-white rounded-lg p-3 font-medium transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue';
import { useLawQuery } from '../chats/law-rag-api';

// 移除 PrimeVue 的 useDarkMode，用简单的 ref 管理暗黑模式
const isDarkMode = ref(false);

// 监听暗黑模式变化，添加全局 class 控制样式

//isDarkMode.value = window.matchMedia('(prefers-color-scheme: dark)').matches;
//isDarkMode.value && document.documentElement.classList.add('dark');
//isDarkMode.watch((val) => {
//  if (val) document.documentElement.classList.add('dark');
//  else document.documentElement.classList.remove('dark');
//});

// 其他状态保持不变
const question = ref('');
const selectedModel = ref('qwen3:4b');
const showHelp = ref(false);
const { answer, sources, loading, queryLaw } = useLawQuery();

const filteredSources = computed(() => {
  if (!Array.isArray(sources.value)) return [];
  return sources.value
    .map(source => {
      if (typeof source === 'string') {
        try { return JSON.parse(source); } 
        catch { return { source: 'Unknown Source', snippet: source }; }
      }
      return source;
    })
    .filter(item => {
      const source = String(item.source || '');
      return !source.includes('Simulated retrieval') && 
             !source.includes('Milvus retriever') &&
             !source.toLowerCase().includes('mock') &&
             !source.toLowerCase().includes('jsonl');
    })
    .map(item => ({
      source: item.source || 'Legal Provision',
      snippet: item.snippet || 'No preview available'
    }));
});

const handleQuery = async () => {
  if (!question.value.trim()) return;
  await queryLaw(question.value, selectedModel.value);
};

onMounted(() => {
  // 自动聚焦文本框
  const textarea = document.querySelector('textarea');
  textarea?.focus();
});
</script>

<style>
/* 移除 PrimeVue 相关样式，保留基础样式 */
@import 'primeicons/primeicons.css'; /* 只保留图标库（可选，也可替换为其他图标） */

/* 基础样式 */
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  transition: background-color 0.3s;
}

/* 暗黑模式基础样式 */
.dark {
  color-scheme: dark;
}

/* 自定义滚动条 */
::-webkit-scrollbar {
  width: 8px;
  height: 8px;
}
::-webkit-scrollbar-track {
  background: transparent;
}
::-webkit-scrollbar-thumb {
  background-color: rgba(156, 163, 175, 0.5);
  border-radius: 20px;
}

/* 动画 */
.animate-spin {
  animation: spin 1s linear infinite;
}
@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
</style>