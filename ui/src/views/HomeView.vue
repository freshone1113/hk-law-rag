<template>
  <div class="absolute w-full flex flex-col" style="height: calc(100vh - var(--header-height))">
    <div class="grow-1 mx-8 md:mx-32 lg:mx-64">
      <h1 class="text-xl my-4 font-bold">Chat History</h1>
      <div>
        <Card class="mb-2" v-if="store.history.length === 0">
          <template #content>
            <p class="mb-2">
              Welcome! You can start prompting in the message box below.
            </p>
            <p>
              You can also give an instruction to the Chatbot to customize it.
            </p>
          </template>
        </Card>
      </div>
      <div class="flex flex-col gap-2 mb-2">
        <p v-for="(msg, idx) in store.history" :key="msg.id" ref="historyEntry">
          <Panel :header="formatHeader(msg)" :class="formatPanel(msg)" :pt="{
            header: () => ({
              class: ['!text-inherit']
            })
          }">
            <template #icons>
              <Button type="button" icon="pi pi-ellipsis-v" @click="onMsgMenuClick($event, idx)" severity="secondary"
                rounded variant="text" size="small" class="!text-inherit" />
              <Menu ref="msgMenus" :model="createMsgMenuItem(msg)" :popup="true" />
            </template>
            <template #footer>
              <div class="justify-end text-xs te flex gap-1">
                <span>{{ formatDate(msg.timestamp) }}</span>
                <span v-if="msg.type === 'HumanMessage'">
                  <i :class="statusIcon(msg)"></i>
                </span>
              </div>
            </template>
            <p>
              {{ msg.content }}
            </p>
          </Panel>
        </p>
      </div>
      <div class="my-2" v-show="showRefresh">
        <Button label="Refresh" icon="pi pi-refresh" size="small" severity="secondary" @click="onRefresh" />
      </div>
    </div>
    <div class="sticky bottom-0 bg-white border-t-1 border-gray-100 border-solid">
      <Form @submit="onFormSubmit" class="my-2 mx-8 md:mx-32 lg:mx-64">
        <Textarea class="resize-none" v-model="newMsg.content" rows="1" autoResize placeholder="Message"
          @keydown.enter.exact.prevent="onFormSubmit" @keydown.enter.shift.exact.prevent="newMsg.content += '\n'"
          size="small" fluid />
        <div class="flex">
          <div class="flex items-center gap-2 grow-1">
            <Checkbox v-model="newMsg.isInstruction" inputId="instruction" binary size="small" />
            <label for="instruction"> As an instruction </label>
          </div>
          <Button type="submit" label="Submit" severity="secondary" size="small" :disabled="submitDisabled" />
        </div>
      </Form>
    </div>
  </div>
</template>

<script setup lang="ts">
import axios from 'axios'
import { ref, nextTick, computed } from 'vue'
import { postChat, removeMsg, useChatsStore, refreshChat, type ChatMessage } from '../chats/chats'
import { last } from 'lodash'

const store = useChatsStore()

const historyEntry = ref()
const scrollToLast = () => {
  const lastEntry = last(historyEntry.value) as HTMLElement | null
  lastEntry?.scrollIntoView({ behavior: 'smooth' })
}

const submitDisabled = computed(() => newMsg.value.content.trim().length === 0 || store.history.some(e => e.status === 'pending'))
const newMsg = ref({
  content: '',
  isInstruction: false
})
const onFormSubmit = async () => {
  if (submitDisabled.value) {
    return;
  }

  const content = newMsg.value.content
  newMsg.value.content = ''
  const msgType = newMsg.value.isInstruction ? 'SystemMessage' : 'HumanMessage'
  const response = postChat(axios, store, content, msgType)

  await nextTick()
  scrollToLast()
  await response
  scrollToLast()
}

const statusIcon = (msg: ChatMessage) => {
  if (msg.status === 'ready') {
    return 'fa-solid fa-check-double'
  } else if (msg.status === 'pending') {
    return 'fa-solid fa-check'
  } else if (msg.status === 'error') {
    return 'fa-solid fa-circle-exclamation'
  } else {
    return 'fa-solid fa-question'
  }
}

const msgMenus = ref();
const createMsgMenuItem = (msg: ChatMessage) =>
  [
    {
      label: 'Remove',
      icon: 'pi pi-trash',
      command: () => {
        removeMsg(store, msg)
      }
    },
    {
      label: 'Log',
      icon: 'pi pi-plus',
      command: () => {
        console.log(msg)
      }
    }
  ]
const onMsgMenuClick = (evt: any, index: number) => {
  msgMenus.value[index].toggle(evt);
}

const formatDate = (date: Date) => {
  const formatter = new Intl.DateTimeFormat('en-US', {
    dateStyle: 'short',
    timeStyle: 'short'
  });

  return formatter.format(date);
}

const formatPanel = (msg: ChatMessage) => {
  const humanClasses = ['!bg-blue-400', '!text-white']

  return msg.type === 'HumanMessage' ? humanClasses : null
}

const formatHeader = (msg: ChatMessage) => {
  if (msg.type === 'AIMessage') {
    return 'AI'
  } else if (msg.type === 'HumanMessage') {
    return 'You'
  } else if (msg.type === 'SystemMessage') {
    return 'You (System)'
  } else {
    return 'Undefined Role'
  }
}

const showRefresh = computed(() => store.history.length > 0 && store.history.every(e => e.status === 'ready'))
const onRefresh = async () => {
  await refreshChat(axios, store)

  scrollToLast()
}
</script>
