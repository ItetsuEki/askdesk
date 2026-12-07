import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

type Citation = { n: number; chunk_id: string; doc: string; text: string; effective_date: string };
type Metrics = { id: string; chunks: number; citations: number; first_ms: number | null; total_ms: number; tokens: [number, number] | null; refused: boolean; preview: boolean };
type SearchResult = { id: string; doc: string; score: number; text: string; effective_date: string };
type SearchReport = { mode: string; elapsed_ms: number; results: SearchResult[] };
type Turn = { question: string; answer: string; citations: Citation[]; error?: boolean; metrics?: Metrics };
type Event = { type: 'delta'; text: string } | { type: 'done'; answer: string; citations: Citation[]; metrics: Metrics } | { type: 'error'; detail: string };

async function request(url: string, options?: RequestInit) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请检查服务状态。');
  }
  return response;
}

async function stream(response: Response, receive: (event: Event) => void) {
  // 缓存跨数据包的半行和中文字节，只有读到 SSE 空行后才解析。
  const reader = response.body?.getReader();
  if (!reader) throw new Error('服务没有返回数据流。');
  const decoder = new TextDecoder();
  let buffer = '';
  let finished = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';
      for (const frame of frames) {
        if (!frame.startsWith('data: ')) continue;
        const event: Event = JSON.parse(frame.slice(6));
        if (event.type === 'error') throw new Error(event.detail);
        if (event.type === 'done') finished = true;
        receive(event);
      }
      if (done) break;
    }
    if (!finished) throw new Error('连接提前结束。');
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

const examples = ['电池保修多久？', '保外维修要不要先报价？', '你们周末上班吗？'];
const categories = ['通用', '产品手册', '售后政策', '物流仓储', '支付发票', '安装使用', '故障排查'];

function App() {
  const [preview, setPreview] = useState<boolean | null>(null);
  const [searchSync, setSearchSync] = useState(false);
  const [diagnostics, setDiagnostics] = useState(false);
  const [status, setStatus] = useState('');
  const [password, setPassword] = useState(() => sessionStorage.getItem('askdesk-v2-visitor') || '');
  const [question, setQuestion] = useState('');
  const [category, setCategory] = useState('');
  const [asOf, setAsOf] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [admin, setAdmin] = useState(window.location.pathname === '/diagnostics');
  const [adminKey, setAdminKey] = useState('');
  const [verified, setVerified] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchReport, setSearchReport] = useState<SearchReport | null>(null);
  const [runs, setRuns] = useState<Metrics[]>([]);
  const [adminStatus, setAdminStatus] = useState('');
  const [adminBusy, setAdminBusy] = useState(false);

  useEffect(() => {
    request('/api/v2/mode').then(r => r.json()).then(data => {
      setPreview(data.preview);
      setSearchSync(data.search_sync);
      setDiagnostics(data.diagnostics);
    })
      .catch(() => setStatus('无法连接 AskDesk 后端。请确认后端已启动，再刷新页面。'));
  }, []);

  async function submit(value: string) {
    const text = value.trim();
    if (!text || busy || preview === null) return;
    setBusy(true);
    setQuestion('');
    const current: Turn = {question: text, answer: '', citations: []};
    setTurns(list => [...list, current]);
    const update = (patch: Partial<Turn>) => setTurns(list => [...list.slice(0, -1), {...list[list.length - 1], ...patch}]);
    let answer = '';
    try {
      const response = await request('/api/v2/chat', {method: 'POST',
        headers: {'Content-Type': 'application/json', 'X-App-Password': password},
        body: JSON.stringify({question: text, category, as_of: asOf})});
      await stream(response, event => {
        if (event.type === 'delta') {
          answer += event.text;
          update({ answer });
        } else if (event.type === 'done') update(event);
      });
      if (password) sessionStorage.setItem('askdesk-v2-visitor', password);
    } catch (error) {
      update({answer: error instanceof Error ? error.message : '问答失败。', error: true});
    } finally {
      setBusy(false);
    }
  }

  async function verifyPassword(event: FormEvent) {
    event.preventDefault();
    setAdminBusy(true);
    setAdminStatus('');
    try {
      // 使用管理后台同一接口验证，验证过程不发送检索问题。
      await request('/api/admin/config', {headers: {'X-Admin-Password': adminKey}});
      setVerified(true);
      setAdminStatus('口令验证成功。现在可以输入问题检索。');
    } catch (error) {
      setVerified(false);
      setAdminStatus(error instanceof Error ? error.message : '口令验证失败。');
    } finally { setAdminBusy(false); }
  }

  async function searchDocuments(event: FormEvent) {
    event.preventDefault();
    if (!verified || !searchQuery.trim()) return;
    setSearchReport(null);
    setAdminBusy(true);
    setAdminStatus('');
    try {
      const response = await request('/api/v2/diagnose', {method:'POST',
        headers:{'Content-Type':'application/json','X-Admin-Password':adminKey},
        body:JSON.stringify({question:searchQuery.trim()})});
      setSearchReport(await response.json());
    } catch (error) {
      setAdminStatus(error instanceof Error ? error.message : '检索失败。');
    } finally { setAdminBusy(false); }
  }

  async function diagnose(action: 'index' | 'runs') {
    setAdminBusy(true);
    setAdminStatus('');
    try {
      const response = await request('/api/v2/' + action, {method: action === 'index' ? 'POST' : 'GET', headers: {'X-Admin-Password': adminKey}});
      const data = await response.json();
      if (action === 'runs') {
        setRuns(data.runs);
        setAdminStatus(data.enabled ? ('已读取 ' + data.runs.length + ' 条记录') : '此环境未启用 PostgreSQL。');
      } else setAdminStatus('已同步 ' + data.count + ' 个知识块。');
    } catch (error) {
      setAdminStatus(error instanceof Error ? error.message : '操作失败。');
    } finally { setAdminBusy(false); }
  }

  return <>
    <header><div className="shell masthead">
      <a className="brand" href="/">AskDesk <span>售后助手</span></a>
      {admin ? <a href="/">返回问答</a> : <button className="quiet" type="button" onClick={() => setAdmin(true)}>检索诊断</button>}
    </div></header>
    <main className="shell">
      {admin ? <section className="panel">
        <h1>检索诊断</h1>
        <p>{status || '输入一个售后问题，查看系统找到的资料。这里不生成回答。'}</p>
        <form className="filters" onSubmit={verifyPassword}>
          <label>管理员口令<input type="password" autoComplete="current-password" value={adminKey}
            disabled={adminBusy} onChange={e => {setAdminKey(e.target.value); setVerified(false); setSearchReport(null); setRuns([]); setAdminStatus('');}} /></label>
          <button disabled={!adminKey || adminBusy}>{verified ? '重新验证' : '验证口令'}</button>
        </form>
        <form className="filters" onSubmit={searchDocuments}>
          <label>检索问题<input value={searchQuery} maxLength={500} onChange={e => setSearchQuery(e.target.value)}
            placeholder={verified ? '例如：电池保修多久？' : '先验证管理员口令'} disabled={!verified || adminBusy}/></label>
          <button disabled={!verified || !searchQuery.trim() || adminBusy}>检索</button>
        </form>
        {(adminBusy || adminStatus) && <p role="status">{adminBusy ? '处理中…' : adminStatus}</p>}
        {searchReport && <section aria-label="检索结果">
          <p>{searchReport.mode} · 找到 {searchReport.results.length} 条资料 · {searchReport.elapsed_ms} ms</p>
          {searchReport.results.length === 0 && <p>没有找到达到当前阈值的资料。可以换个问法，或在管理后台核对知识库和筛选设置。</p>}
          {searchReport.results.map((row, index) => <details key={row.id} open={index === 0}>
            <summary>{index + 1}. {row.doc} · 得分 {row.score.toFixed(3)}{row.effective_date && ' · 生效于 ' + row.effective_date}</summary>
            <p>{row.text}</p>
          </details>)}
        </section>}
        <div className="actions">
          {/* 同步与诊断记录是维护动作，只有启用对应服务时才显示。 */}
          {searchSync && <button disabled={!verified || adminBusy} onClick={() => void diagnose('index')}>同步搜索索引</button>}
          {diagnostics && <button disabled={!verified || adminBusy} onClick={() => void diagnose('runs')}>读取诊断记录</button>}
          <a href="/admin">文档与参数管理</a>
        </div>
        {runs.length > 0 && <div className="table"><table><thead><tr><th>检索块数</th><th>引用数</th><th>耗时</th><th>拒答</th></tr></thead>
          <tbody>{runs.map(run => <tr key={run.id}><td>{run.chunks}</td><td>{run.citations}</td><td>{run.total_ms} ms</td><td>{run.refused ? '是' : '否'}</td></tr>)}</tbody></table></div>}
      </section> : <>
        <section className="panel">
          <h1>查产品资料与售后政策</h1>
          <p>{status || (preview === true ? '离线预览 · 只检索本机资料，不调用模型。' : '回答会标注可核对的资料出处。')}</p>
          <div className="filters">
            <label>资料分类<select value={category} onChange={e => setCategory(e.target.value)}><option value="">全部分类</option>{categories.map(item => <option key={item}>{item}</option>)}</select></label>
            <label>截至日期<input type="date" value={asOf} onChange={e => setAsOf(e.target.value)}/></label>
            {preview === false && <label>访问口令<input type="password" autoComplete="current-password" value={password} onChange={e => setPassword(e.target.value)}/></label>}
          </div>
          <div className="actions">{examples.map(example => <button className="quiet" key={example} disabled={busy || preview === null} onClick={() => void submit(example)}>{example}</button>)}</div>
        </section>
        <div className="thread" role="log" aria-label="问答记录">
          {turns.map((turn, i) => <section key={i} className="turn">
            <p className="question">{turn.question}</p>
            <div className="panel">
              <p className={turn.error ? 'answer error' : 'answer'}>{turn.answer || '正在检索资料…'}</p>
              {turn.citations.map(cite => <details key={cite.n}><summary>[{cite.n}] {cite.doc} {cite.effective_date && ' · ' + cite.effective_date}</summary><p>{cite.text}</p></details>)}
              {turn.metrics && <small>检索 {turn.metrics.chunks} 块 · {turn.metrics.total_ms} ms</small>}
            </div>
          </section>)}
        </div>
        <form className="composer" onSubmit={(event: FormEvent) => {event.preventDefault(); void submit(question);}}>
          <input aria-label="问题" placeholder="输入售后问题" value={question} maxLength={500} onChange={e => setQuestion(e.target.value)} />
          <button disabled={busy || !question.trim() || preview === null}>发送</button>
        </form>
      </>}
    </main>
  </>;
}

createRoot(document.getElementById('root')!).render(<App/>);
