import {defineConfig} from 'vite';
const backend = process.env.ASKDESK_BACKEND_URL || 'http://127.0.0.1:8000';
// 保持浏览器请求同源，并让旧版后台可以继续管理知识库。
export default defineConfig({server: {proxy: Object.fromEntries(
  ['/api', '/admin', '/static', '/healthz'].map(path => [path, backend])
)}});
