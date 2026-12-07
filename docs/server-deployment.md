# AskDesk 服务器部署与回退

以当前实际生效的 AskDesk Nginx 配置为准，已知入口曾是 https://1.15.67.120:8444/。先让新旧服务并行，验收通过后再切换入口。部署配置和命令都从新项目执行。

## 0. GitHub 提交和服务器上传

在 Windows PowerShell 切到新版项目根。检查远端指向 AskDesk，然后按文件范围暂存。旧的 v2 路径出现在删除清单中属于正常情况：

~~~powershell
Set-Location 'E:\AI项目\软件\askdesk'
git remote -v
git status --short --branch
git diff --check
git add -A -- .gitignore .dockerignore .github/workflows AGENTS.md Dockerfile compose.yml docs/local-development.md docs/server-deployment.md requirements.txt src start-askdesk.cmd tests ui web
# 如果以前提交过 v2 或旧发布文件，把这些已跟踪的删除也加入暂存。
$retired = git ls-files --deleted -- v2 docker-compose.yml deploy/server-deploy.sh release.ps1
if ($retired) { git add -u -- $retired }
git diff --cached --name-status
~~~

确认暂存清单没有密钥、环境文件或本地缓存。检查通过后再提交。README.md 有原先的本地改动，请先检查 git diff -- README.md，再决定是否 git add -- README.md。提交并推送：

~~~powershell
git commit -m "feat: integrate AskDesk update into the main project"
if ($LASTEXITCODE -ne 0) { throw '提交失败，先停止。' }
git push origin main
if ($LASTEXITCODE -ne 0) { throw '推送失败，先停止。' }
~~~

继续在 Windows 打包并上传同一提交。只打包列出的源码路径，服务器配置和知识库单独保留：

~~~powershell
$serverAddress = 'ubuntu@1.15.67.120'
$revision = git rev-parse --short=12 HEAD
if ($LASTEXITCODE -ne 0 -or $revision -notmatch '^[0-9a-f]{12}$') { throw '无法确定发布提交。' }
$package = Join-Path ([IO.Path]::GetTempPath()) "askdesk-$revision.tar.gz"
git archive --format=tar.gz --output=$package HEAD .dockerignore Dockerfile compose.yml requirements.txt src web ui
if ($LASTEXITCODE -ne 0) { throw '打包失败。' }
$files = tar -tzf $package
if ($LASTEXITCODE -ne 0 -or ($files -match '(^|/)(\.env(\.[^/]+)?|node_modules|\.local|__pycache__)(/|$)')) { throw '检查发布包失败，已停止上传。' }
ssh $serverAddress 'mkdir -p ~/apps/askdesk-v2/incoming ~/apps/askdesk-v2/releases'
if ($LASTEXITCODE -ne 0) { throw '服务器目录准备失败。' }
scp $package ('{0}:~/apps/askdesk-v2/incoming/' -f $serverAddress)
if ($LASTEXITCODE -ne 0) { throw '发布包上传失败。' }
Write-Output "发布提交：$revision"
~~~

登录 Ubuntu，替换 RELEASE_SHA 为上面输出的 12 位提交号：

~~~bash
revision=RELEASE_SHA
[[ "$revision" =~ ^[0-9a-f]{12}$ ]] &&
mkdir "$HOME/apps/askdesk-v2/releases/$revision" &&
tar -xzf "$HOME/apps/askdesk-v2/incoming/askdesk-$revision.tar.gz" -C "$HOME/apps/askdesk-v2/releases/$revision" &&
cd "$HOME/apps/askdesk-v2/releases/$revision"
~~~

## 1. 配置服务器和知识库副本

将新项目代码传到服务器一个独立版本目录。发布包中排除 .env、.env.*、.git、node_modules、.local 和运行日志。用 Git 提交打包，使用项目根的 compose.yml 启动。

在 Ubuntu 终端设置以下路径。共享知识库先复制一份，避免新后台的上传和删除影响运行中的旧版。

~~~bash
export ASKDESK_ENV_FILE=/home/ubuntu/apps/askdesk/shared/.env
export ASKDESK_DATA_DIRECTORY=/home/ubuntu/apps/askdesk/shared/v2-data
export ASKDESK_UI_PORT=18081
test -f "$ASKDESK_ENV_FILE"
test -f /home/ubuntu/apps/askdesk/shared/data/chunks/struct.jsonl
install -d -m 0750 "$ASKDESK_DATA_DIRECTORY"
# 只在首次启动复制知识库，保留新版后续产生的文档。
if [ -z "$(ls -A "$ASKDESK_DATA_DIRECTORY")" ]; then
    original=/home/ubuntu/apps/askdesk/shared/data
    cp -a "$original/raw" "$original/chunks" "$original/vectors.npy" "$original/vector_ids.json" "$ASKDESK_DATA_DIRECTORY/"
    if [ -f "$original/config.json" ]; then
        cp -a "$original/config.json" "$ASKDESK_DATA_DIRECTORY/"
    fi
fi
~~~

服务器的 shared/.env 里设置真实 DEEPSEEK_API_KEY、SILICONFLOW_API_KEY，以及访客和管理员口令。还需设置 ASKDESK_RERANK_URL=https://api.siliconflow.cn/v1/rerank。配置从服务器本地读取，浏览器只接触访问口令。为 PostgreSQL 在同一份服务器 .env 设置 ASKDESK_DB_PASSWORD，使用密码管理器生成的十六进制密码。下面用 --env-file 让 Compose 读取它。

## 2. 启动新版并测试

在服务器的新版项目根运行：

~~~bash
docker compose --env-file "$ASKDESK_ENV_FILE" config --quiet &&
  docker compose --env-file "$ASKDESK_ENV_FILE" up -d --build
docker compose --env-file "$ASKDESK_ENV_FILE" ps
curl -fsS http://127.0.0.1:18081/healthz
~~~

如果 OpenSearch 启动后退出，先看 search 的容器日志，尤其是 vm.max_map_count。新版仅在服务器本机开放 18081，无需新增公网防火墙端口。

在 Windows PowerShell 另开 SSH 隧道，保持窗口打开：

~~~powershell
ssh -N -L 18081:127.0.0.1:18081 ubuntu@1.15.67.120
~~~

访问 http://127.0.0.1:18081/diagnostics，输入管理员口令并同步索引。再用访客口令测试生成和引用，打开「文档与参数管理」检查后台及知识库数量。同步和查看页面不会向模型发送原文，试问会走配置的模型和重排服务。

## 3. 切换原有 HTTPS 入口

在 Ubuntu 只备份 AskDesk 自己的 Nginx 站点文件。例如实际文件是 /etc/nginx/conf.d/askdesk-https.conf 时：

~~~bash
sudo cp -an /etc/nginx/conf.d/askdesk-https.conf /etc/nginx/conf.d/askdesk-https.conf.v1-backup
sudo nano /etc/nginx/conf.d/askdesk-https.conf
~~~

只将 AskDesk 对应 location 的 proxy_pass 后端改为 http://127.0.0.1:18081。保留 SSL 证书、listen、proxy_set_header 和 proxy_buffering off。保存后执行：

~~~bash
sudo nginx -t && sudo systemctl reload nginx
~~~

在原 HTTPS 地址验证首页、healthz、问答引用和后台登录。验证期间保留旧容器。

## 4. 回退

如果新版遇到问题，在旧容器仍健康时，把 AskDesk 站点的 proxy_pass 改回 http://127.0.0.1:8000，再执行 sudo nginx -t && sudo systemctl reload nginx。新版的数据副本保留待核对。切换后在新版产生的知识库变更不会自动合并到旧版。
