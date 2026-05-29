import type { AxiosStatic } from 'axios'
import { ref } from 'vue'
import { defineStore } from 'pinia'
import { map, filter, uniqueId, findLastIndex, slice } from 'lodash'

export interface BaseChatMessage {
  type: 'HumanMessage' | 'AIMessage' | 'SystemMessage'
  timestamp: Date
  content: string
}

export interface BaseChatRequest {
  messages: BaseChatMessage[]
}

export interface BaseChatResponse {
  content: string
}

export interface ChatMessage extends BaseChatMessage {
  id: string
  parentId: string | null
  status: 'pending' | 'ready' | 'error'
  error: string | null
}

export const postChat = async (
  axios: AxiosStatic,
  store: ReturnType<typeof useChatsStore>,
  content: string,
  type: 'HumanMessage' | 'SystemMessage',
) => {
  const humanMsg = <ChatMessage>{
    type: type,
    timestamp: new Date(),
    content: content,
    status: 'pending',
    error: null,
    id: uniqueId(),
    parentId: null,
  }
  store.history.push(humanMsg)

  const messages = map(
    store.history,
    (entry): BaseChatMessage => ({
      type: entry.type,
      timestamp: entry.timestamp,
      content: entry.content,
    }),
  )
  const response = await axios.post('/api/chat', { messages })

  const aiMsg = <ChatMessage>{
    type: 'AIMessage',
    timestamp: new Date(),
    content: response.data.content,
    status: 'ready',
    error: null,
    id: uniqueId(),
    parentId: humanMsg.id,
  }
  store.history.push(aiMsg)
  humanMsg.status = 'ready'
}

export const refreshChat = async (axios: AxiosStatic, store: ReturnType<typeof useChatsStore>) => {
  const lastHumanMsgIdx = findLastIndex(store.history, (e) => e.type === 'HumanMessage')

  if (lastHumanMsgIdx === -1) {
    return
  }

  const lastHumanMsg = store.history[lastHumanMsgIdx]!
  const oldMessages = slice(store.history, 0, lastHumanMsgIdx + 1)
  const messages = map(
    oldMessages,
    (entry): BaseChatMessage => ({
      type: entry.type,
      timestamp: entry.timestamp,
      content: entry.content,
    }),
  )
  lastHumanMsg.status = 'pending'
  store.history = oldMessages

  const response = await axios.post('/api/chat', { messages })
  const aiMsg = <ChatMessage>{
    type: 'AIMessage',
    timestamp: new Date(),
    content: response.data.content,
    status: 'ready',
    error: null,
    id: uniqueId(),
    parentId: lastHumanMsg.id,
  }
  lastHumanMsg.status = 'ready'
  store.history.push(aiMsg)
}

export const removeMsg = (store: ReturnType<typeof useChatsStore>, msg: ChatMessage) => {
  store.history = filter(store.history, (e) => ![e.id, e.parentId].includes(msg.id))
}

export const useChatsStore = defineStore('chats', () => {
  const history = ref<ChatMessage[]>([])

  return { history }
})
