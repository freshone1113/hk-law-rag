<template>
  <header style="height: var(--header-height)" class="sticky top-0 bg-white z-10">
    <Menubar :model="items" class="h-full">
      <template #start>CS-5481</template>
    </Menubar>
  </header>

  <RouterView />
</template>

<script setup lang="ts">
import { RouterLink, RouterView } from 'vue-router'
// HelloWorld 组件如果在首页不需要，可以暂时保留或移除
import HelloWorld from './components/HelloWorld.vue'
import { ref } from 'vue'

const items = ref([
  {
    label: 'Home',
    icon: 'pi pi-home',
    // 假设你的首页组件是 HelloWorld 或者其他，请确保路由配置正确
    to: '/' 
  },
  {
    label: 'Law Query',  // 新增的菜单项名称
    icon: 'pi pi-question-circle', // 一个合适的图标
    to: '/law-query'     // 指向我们之前配置的法律查询页面的路由
  }
])
</script>