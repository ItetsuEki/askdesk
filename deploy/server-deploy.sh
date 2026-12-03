#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/apps/askdesk
VERSION=${1:-}

log() {
    printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"
}

timestamp_output() {
    local line
    while IFS= read -r line || [[ -n "$line" ]]; do
        log "$line"
    done
}
# 给 mkdir、mv 等命令自行打印的错误也加时间戳。
exec 2> >(timestamp_output >&2)

switch_current() {
    # 先建临时链接，再同目录重命名，避免 current 在切换时短暂消失。
    ln -sfn -- "$1" "$ROOT/.current-$$" && mv -Tf -- "$ROOT/.current-$$" "$ROOT/current"
}

compose_up() {
    (cd "$ROOT/current" && docker compose up -d --build) 2>&1 | timestamp_output
}

if [[ $# -ne 1 || ! "$VERSION" =~ ^[0-9]{8}-[0-9]{4}$ ]]; then
    log '用法：bash server-deploy.sh 20261130-1415'
    exit 1
fi

REL="$ROOT/releases/$VERSION"
ARCHIVE="$ROOT/$VERSION.tar.gz"
if [[ ! -f "$ARCHIVE" ]]; then
    log "找不到 $ARCHIVE，请先用 release.ps1 上传。"
    exit 1
fi

# 同一时间只允许一次切换，避免另一轮发布覆盖本轮的回滚目标。
exec 9>"$ROOT/.deploy.lock"
if ! flock -n 9; then
    log '已有发布正在执行，请等它结束后重试。'
    exit 1
fi
STAGE=
trap 'if [[ -n "$STAGE" ]]; then rm -rf -- "$STAGE"; fi; rm -f -- "$ROOT/.current-$$"' EXIT

if [[ ! -f "$REL/askdesk/docker-compose.yml" ]]; then
    # 在独立目录解压，失败时不会留下被当成完整版本的半成品。
    mkdir -p "$ROOT/releases"
    STAGE=$(mktemp -d "$ROOT/releases/.${VERSION}.XXXXXX")
    log "解压版本 $VERSION"
    tar -xzf "$ARCHIVE" -C "$STAGE" 2>&1 | timestamp_output
    if [[ ! -f "$STAGE/askdesk/docker-compose.yml" ]]; then
        log '压缩包缺少 askdesk/docker-compose.yml，请重新打包。'
        exit 1
    fi
    mkdir -p "$REL"
    mv -T -- "$STAGE/askdesk" "$REL/askdesk"
else
    log "复用已解压的版本 $VERSION"
fi

PREV=$(readlink -f "$ROOT/current" || true)
log "切换到 $VERSION"
if ! switch_current "$REL/askdesk"; then
    log '切换失败，请检查 current 链接及目录权限。'
    exit 1
fi

if compose_up; then
    for ((attempt = 1; attempt <= 30; attempt++)); do
        if curl -fsS --max-time 2 http://localhost:8000/healthz >/dev/null 2>&1; then
            log "DEPLOY OK $VERSION"
            exit 0
        fi
        if ((attempt < 30)); then sleep 2; fi
    done
    log '健康检查连续 30 次失败，下面是容器日志。'
else
    log 'Compose 启动失败，下面是容器日志。'
fi
(cd "$ROOT/current" && docker compose logs --tail 50) 2>&1 | timestamp_output || true

if [[ -n "$PREV" && -f "$PREV/docker-compose.yml" ]]; then
    log "回滚到 $PREV"
    if switch_current "$PREV" && compose_up; then
        log 'ROLLBACK OK'
    else
        log '回滚启动失败，请登录服务器检查 current 和 Compose 日志。'
    fi
else
    log '没有可回滚的上一版本，请检查上面的日志后重新发布。'
fi
exit 1
