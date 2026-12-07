const workspace = document.querySelector('#workspace');
const conversation = document.querySelector('#conversation');
const composer = document.querySelector('#composer');
const questionInput = document.querySelector('#question');
const sendButton = document.querySelector('#send');
const examples = [...document.querySelectorAll('.suggestion-buttons button')];
const dialog = document.querySelector('#password-dialog');
const passwordForm = document.querySelector('#password-form');
const passwordButton = passwordForm.querySelector('button[type="submit"]');
const passwordInput = document.querySelector('#password');
const passwordError = document.querySelector('#password-error');
// 新旧版共用原页面和交互。问答 API 使用新版接口，口令单独记忆以免沿用旧值。
const chatSettings = window.askdeskChat || {};
const storageKey = chatSettings.storageKey || 'askdesk-app-password';
let pending = null;
let busy = false;
let followScroll = true;
let previousTop = workspace.scrollTop;

// 移动端键盘有时只缩小可见视口，使用它的实际高度调整底部输入栏。
if (window.visualViewport) {
  const resize = () => document.documentElement.style.setProperty('--app-height', `${window.visualViewport.height}px`);
  window.visualViewport.addEventListener('resize', resize);
  resize();
}

function readPassword() {
  // 发问时现读本地存储，其他标签页更新口令后也以最新值为准。
  try { return localStorage.getItem(storageKey) || ''; }
  catch { return ''; }
}

function openPassword(message = '') {
  passwordInput.value = '';
  passwordError.textContent = message;
  if (!dialog.open) dialog.showModal();
  passwordInput.focus();
}

workspace.addEventListener('wheel', event => { if (event.deltaY < 0) followScroll = false; }, { passive: true });
workspace.addEventListener('scroll', () => {
  const top = workspace.scrollTop;
  if (top < previousTop) followScroll = false;
  else if (top > previousTop && workspace.scrollHeight - top - workspace.clientHeight < 16) followScroll = true;
  previousTop = top;
});

function scrollDown(force = false) {
  if (force) followScroll = true;
  requestAnimationFrame(() => {
    if (!followScroll) return; // 用户上滚后保留阅读位置，回到底部才继续跟随。
    workspace.scrollTop = workspace.scrollHeight;
    previousTop = workspace.scrollTop;
  });
}

function updateControls() {
  sendButton.disabled = Boolean(pending) || questionInput.value.trim().length < 2;
  questionInput.disabled = Boolean(pending);
  for (const button of examples) button.disabled = Boolean(pending);
}

function discardPending(message = '') {
  pending.userBubble.remove();
  pending.bubble.remove();
  pending = null;
  updateControls();
  openPassword(message);
}

function addMessage(role, text = '') {
  const bubble = document.createElement('div');
  bubble.className = `message ${role}`;
  bubble.textContent = text;
  conversation.append(bubble);
  return bubble;
}

function showLoading(bubble) {
  const waiting = document.createElement('span');
  waiting.className = 'waiting';
  waiting.textContent = '正在检索资料…';
  const dots = document.createElement('span');
  dots.className = 'dots';
  dots.setAttribute('aria-hidden', 'true');
  for (let i = 0; i < 3; i++) dots.append(document.createElement('i'));
  waiting.append(dots);
  bubble.replaceChildren(waiting);
}

function cleanPreview(text) {
  // 仅去掉指定的 Markdown 标记；用空格和制表符匹配前缀，避免吞掉换行。
  return text.replace(/^[ \t]*(?:[#>]+[ \t]*)+/gm, '').replace(/\*\*|`/g, '');
}

function renderAnswer(bubble, data) {
  const sourceRows = new Map();
  const previews = new Map(data.retrieved.map(block => [block.chunk_id, block.text_preview]));
  const sources = document.createElement('section');
  sources.className = 'sources';
  const heading = document.createElement('h3');
  heading.textContent = '引用来源';
  sources.append(heading);
  for (const citation of data.citations) {
    const details = document.createElement('details');
    details.className = 'source';
    const summary = document.createElement('summary');
    summary.textContent = `《${citation.doc}》· ${citation.chunk_id}`;
    const preview = document.createElement('p');
    preview.textContent = cleanPreview(citation.text_preview || previews.get(citation.chunk_id) || '') || '暂无正文预览。';
    details.append(summary, preview);
    sources.append(details);
    sourceRows.set(citation.n, details);
  }
  // 回答和文档原文都作为文本插入，引用按钮单独创建。
  const answer = document.createElement('p');
  answer.className = 'answer';
  let cursor = 0;
  for (const match of data.answer.matchAll(/\[(\d+)\]/g)) {
    answer.append(data.answer.slice(cursor, match.index));
    const details = sourceRows.get(Number(match[1]));
    if (details) {
      const sup = document.createElement('sup');
      const link = document.createElement('button');
      link.type = 'button';
      link.className = 'citation-link';
      link.textContent = match[0];
      link.setAttribute('aria-label', `查看引用 ${match[1]}`);
      link.addEventListener('click', () => {
        details.open = true;
        details.scrollIntoView({ block: 'nearest' });
      });
      sup.append(link);
      answer.append(sup);
    } else answer.append(match[0]);
    cursor = match.index + match[0].length;
  }
  answer.append(data.answer.slice(cursor));
  bubble.replaceChildren(answer);
  if (data.refused) {
    const handoff = document.createElement('p');
    handoff.className = 'refused';
    handoff.textContent = '已为你转接人工客服';
    bubble.append(handoff);
  }
  if (sourceRows.size) bubble.append(sources);
}

async function readEvents(body, handleEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      // 保留跨块的 UTF-8 字节和半截 SSE 消息，到完整事件才解析 JSON。
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf('\n\n')) !== -1) {
        const frame = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        if (frame.startsWith('data: ')) handleEvent(JSON.parse(frame.slice(6)));
      }
      if (done) break;
    }
  } finally { reader.releaseLock(); }
}

function showError(status, detail) {
  const serverMessage = typeof detail === 'string' && detail.trim() ? detail : '';
  let message = '服务暂时不可用，请稍后再试';
  if (status === 400) message = serverMessage || '请求有误，请检查问题后重试';
  if (status === 429) message = serverMessage || '请求太频繁，请稍后再试';
  // textContent 将后端提示作为普通文本显示，避免把它解析成 HTML。
  if (pending) {
    pending.bubble.textContent = message;
    pending = null;
  } else {
    passwordError.textContent = message;
  }
}

async function showResponseError(response) {
  let detail;
  if (response.status === 400 || response.status === 429) {
    // json() 解析响应体；代理返回非 JSON 时用该状态码的默认提示。
    const payload = await response.json().catch(() => null);
    detail = payload?.detail;
  }
  showError(response.status, detail);
}

async function sendPending() {
  if (!pending || busy) return;
  const password = readPassword();
  if (!password && !chatSettings.preview) { discardPending(); return; }
  const { question } = pending;
  let { bubble } = pending;
  busy = true;
  showLoading(bubble);
  scrollDown(true);
  try {
    const response = await fetch(chatSettings.endpoint || '/api/v2/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream', 'X-App-Password': password },
      body: JSON.stringify({ question, k: 6 })
    });
    if (response.status === 401) {
      try { localStorage.removeItem(storageKey); } catch { /* 存储不可用时也照常打开遮罩。 */ }
      discardPending('口令已失效，请重新输入');
      return; // 鉴权失败只提示在遮罩里，移除本轮两条临时气泡。
    }
    if (response.status !== 200) {
      await showResponseError(response);
      return;
    }
    if (!response.body) throw new Error('响应缺少数据流');
    const draft = document.createElement('p');
    draft.className = 'answer';
    const text = document.createTextNode('');
    const cursor = document.createElement('span');
    cursor.className = 'stream-cursor';
    cursor.textContent = '▌';
    cursor.setAttribute('aria-hidden', 'true');
    draft.append(text);
    let retrieved = [];
    let finished = false;
    await readEvents(response.body, event => {
      if (finished) return;
      if (event.type === 'start') {
        retrieved = event.retrieved || [];
        const active = document.createElement('div');
        active.className = bubble.className;
        active.append(...bubble.childNodes);
        bubble.replaceWith(active);
        bubble = pending.bubble = active;
        bubble.querySelector('.waiting').append(cursor);
      } else if (event.type === 'delta') {
        if (!draft.isConnected) {
          draft.append(cursor);
          bubble.replaceChildren(draft);
        }
        text.appendData(event.text); // 生成中只追加纯文本，完整答案到达后才解析引用。
      } else if (event.type === 'done') {
        renderAnswer(bubble, { ...event, answer: event.answer ?? text.data, citations: event.citations || [], retrieved });
        finished = true;
      } else if (event.type === 'refused') {
        bubble.textContent = '这个问题资料里没有写，我帮你转人工客服。';
        finished = true;
      } else if (event.type === 'error') throw new Error('流式请求失败');
      scrollDown();
    });
    if (!finished) throw new Error('连接提前结束');
    pending = null;
  } catch {
    showError(0);
  } finally {
    busy = false;
    updateControls();
    scrollDown();
  }
}

function ask(value) {
  const question = value.trim();
  if (question.length < 2 || pending) return; // 提交入口也检查，防止回车绕过按钮状态。
  const userBubble = addMessage('user', question);
  pending = { question, userBubble, bubble: addMessage('assistant') };
  questionInput.value = '';
  updateControls();
  sendPending();
}

composer.addEventListener('submit', event => {
  event.preventDefault();
  ask(questionInput.value);
});
questionInput.addEventListener('input', updateControls);
questionInput.addEventListener('keydown', event => {
  if (event.key !== 'Enter' || event.isComposing || event.keyCode === 229) return;
  event.preventDefault(); // 回车和点击共用 ask()，中文选词时不触发发送。
  ask(questionInput.value);
});
for (const button of examples) button.addEventListener('click', () => {
  questionInput.value = button.textContent;
  ask(questionInput.value);
});

passwordForm.addEventListener('submit', async event => {
  event.preventDefault();
  const candidate = passwordInput.value;
  if (!candidate || passwordButton.disabled) return;
  passwordButton.disabled = true;
  passwordButton.textContent = '验证中…';
  passwordError.textContent = '';
  try {
    const response = await fetch(chatSettings.access || '/api/v2/access', {
      method: 'GET', headers: { 'X-App-Password': candidate }
    });
    if (response.status === 401) {
      passwordError.textContent = '口令不正确，请重新输入';
      return;
    }
    if (response.status !== 200) {
      await showResponseError(response);
      return;
    }
    // 只有验证成功才写入本地存储，后续问答不使用输入框里的值。
    try { localStorage.setItem(storageKey, candidate); }
    catch { passwordError.textContent = '无法保存口令，请允许本地存储后重试'; return; }
    passwordInput.value = '';
    dialog.close();
    questionInput.focus();
  } catch {
    showError(0);
  } finally {
    passwordButton.disabled = false;
    passwordButton.textContent = '继续';
  }
});
dialog.addEventListener('cancel', event => event.preventDefault());
updateControls();
if (!chatSettings.preview && !readPassword()) openPassword();
