import './assets/main.css'

import { createApp } from 'vue'
import { createPinia } from 'pinia'
// 1. 官方要求：从 primevue/config 导入核心插件
import PrimeVue from 'primevue/config'

// 2. 导入主题样式（官方推荐）
import 'primevue/resources/themes/saga-blue/theme.css'  // 主题
import 'primevue/resources/primevue.min.css'            // 核心样式
import 'primeicons/primeicons.css'                      // 图标

// 3. 官方要求：组件单独从 primevue/组件名 导入（而非从 'primevue' 导入）
import Menubar from 'primevue/menubar'
import Button from 'primevue/button'
import Card from 'primevue/card'
import Textarea from 'primevue/textarea'
import Panel from 'primevue/panel'
import Menu from 'primevue/menu'
import RadioButton from 'primevue/radiobutton'
import Checkbox from 'primevue/checkbox'

import { createAppTheme } from './themes/themes'
import App from './App.vue'
import router from './router'

const app = createApp(App)

// 4. 官方要求：必须通过 use() 注册 PrimeVue 插件
app.use(PrimeVue, {
  theme: {
    preset: createAppTheme(),
    options: {
      darkModeSelector: false
    }
  }
})

// 5. 注册组件
app.component('Menubar', Menubar)
app.component('Button', Button)
app.component('Card', Card)
app.component('Textarea', Textarea)
app.component('Panel', Panel)
app.component('Menu', Menu)
app.component('RadioButton', RadioButton)
app.component('Checkbox', Checkbox)

app.use(createPinia())
app.use(router)

app.mount('#app')