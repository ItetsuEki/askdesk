# AskDesk 本地运行

以下命令从 AskDesk 项目根运行。

## 一个命令启动本地版

准备 Python 3.12+ 和 Node.js 22+。如果项目根已有 .env，直接编辑；如果没有，PowerShell 运行 Copy-Item .env.example .env。不要覆盖已有配置。

在项目根 .env 设置 DEEPSEEK_API_KEY（DeepSeek 生成密钥）、SILICONFLOW_API_KEY（硅基流动检索密钥）、APP_PASSWORD（前台访问口令）和 ADMIN_PASSWORD（后台口令）。模型和服务地址沿用已有配置或 .env.example。口令和密钥不填在浏览器源码中。

在项目根执行：

~~~powershell
python -m src.run_local
~~~

第一次会安装隔离的 Python 依赖和 npm 依赖。脚本构建 React 诊断页，然后启动一个 FastAPI 服务。问答页 http://127.0.0.1:8010/ 沿用旧版样式，首次访问弹出 APP_PASSWORD 口令框。后台在 /admin，检索诊断在 /diagnostics。按 Ctrl+C 停止。也可加 --port 8011 自选端口。

没有 Key 时可以运行 python -m src.run_local --preview。它使用本机资料展示引用，不调用外部模型。真实本地模式使用已有 NumPy 向量索引，仍会调用向量和生成服务。需要 OpenSearch、重排和 PostgreSQL 时才启动下面的 Docker 完整栈。

## 完整栈，真实模型模式

需要 Docker Desktop、已有 .env、对齐的 data/chunks/struct.jsonl / vectors.npy / vector_ids.json 和可用的模型服务。除项目的既有变量外，在本机 .env 里配置：

- ASKDESK_RERANK_URL=https://api.siliconflow.cn/v1/rerank
- ASKDESK_RERANK_MODEL=BAAI/bge-reranker-v2-m3（可省略）
- ASKDESK_RERANK_THRESHOLD=0.35（初始实验值，有待用留出题校准）

真实模式把问题发给向量服务，并把候选资料发给重排服务，把最终选中的片段发给生成模型。确认可以发送这些资料后再提问。可选 Langfuse 使用 LANGFUSE_PUBLIC_KEY、LANGFUSE_SECRET_KEY 和 LANGFUSE_BASE_URL，只记录运行指标，不记录问题和原文。PG 同样只保存诊断指标，原始文档和索引保留在共享 data 目录。Compose 是本机开发配置，数据库和 OpenSearch 不发布公网端口。

在项目根运行下面命令。Docker Compose 会统一启动整套服务：

~~~powershell
docker compose up -d --build
docker compose ps
~~~

打开 http://127.0.0.1:5173/diagnostics，输入管理员口令，然后点「同步搜索索引」。同步使用已有向量，不调用向量接口。若 OpenSearch 还在启动，等服务就绪后再点一次。后台上传或删除文档后，也要同步新一版索引，然后回问答页用访客口令体验。

首次测试用「电池保修多久？」，分别查看引用和截至日期下的出处。诊断中可读取最近 20 条匿名运行指标。若 OpenSearch 容器报 vm.max_map_count 不足，按 OpenSearch 的 Docker 文档调整 Docker Desktop 的 Linux 环境。

服务器替换和回退步骤见[服务器部署说明](server-deployment.md)。以下测试不需要容器：

~~~powershell
python -m pip install -r requirements.txt
python -m pytest tests/test_web.py
Set-Location .\ui
npm.cmd ci
npm.cmd run build
~~~
