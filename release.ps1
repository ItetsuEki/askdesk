param(
    [switch]$SkipCheck,
    [string]$SshUser = 'ubuntu'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false  # 统一由下面的退出码分支处理原生命令失败。
$ip = ([string]$env:ASKDESK_IP).Trim()
if (-not $ip) {
    Write-Host '请先设置服务器地址，例如 $env:ASKDESK_IP = "203.0.113.10"，然后重跑 .\release.ps1。'
    exit 1
}
if ($ip -notmatch '^[A-Za-z0-9][A-Za-z0-9.-]*$' -or $SshUser -notmatch '^[A-Za-z_][A-Za-z0-9_-]*$') {
    Write-Host '请将 ASKDESK_IP 设为 IPv4 地址或主机名，并检查 SSH 用户名。'
    exit 1
}

$project = Get-Item -LiteralPath $PSScriptRoot
$remote = "${SshUser}@${ip}"
$version = Get-Date -Format 'yyyyMMdd-HHmm'
$temp = $null
try {
    if (-not $SkipCheck) {
        # 检查当前工作树，因为压缩包会包含尚未提交的改动。
        $changes = git -C $project.FullName status --porcelain
        if ($LASTEXITCODE -ne 0) { throw '无法检查 Git 状态，请确认 Git 可用并在项目目录重试。' }
        if ($changes) {
            Write-Host '本次将发布下列未提交改动：'
            $changes | ForEach-Object { Write-Host $_ }
            if ((Read-Host '输入 y 确认发布') -ne 'y') { exit 1 }
        }
    }

    # 使用独立临时目录，避免两次打包互相覆盖。
    $tempPath = Join-Path ([System.IO.Path]::GetTempPath()) ('askdesk-release-' + [guid]::NewGuid().ToString('N'))
    $temp = New-Item -ItemType Directory -Path $tempPath
    $archive = Join-Path $temp.FullName "$version.tar.gz"
    $serverScript = Join-Path $project.FullName 'deploy/server-deploy.sh'

    # 保留 askdesk 顶层目录，口令、环境变量备份和运行日志留在本地。
    $exclude = @(
        '.git', '.venv', '.venv-clean', 'out', '__pycache__',
        '.env', '.env.*', 'docs', 'samples', 'AGENTS.md', '.vscode',
        '*/data/logs', '*/data/uploads'
    ) | ForEach-Object { "--exclude=$_" }

    tar -czf $archive @exclude -C $project.Parent.FullName $project.Name
    if ($LASTEXITCODE -ne 0) { throw '打包失败，请检查 tar 是否可用和临时目录是否有足够空间。' }

    # 上传前只检查文件名，发现环境变量文件就停止发布。
    $archiveEntries = tar -tzf $archive
    if ($LASTEXITCODE -ne 0) { throw '无法检查发布包，已停止上传。' }
    if ($archiveEntries -match '(^|/)\.env(\.[^/]+)?(/|$)') {
        throw '发布包包含环境变量文件，已停止上传。'
    }

    ssh $remote 'mkdir -p ~/apps/askdesk'
    if ($LASTEXITCODE -ne 0) { throw '无法连接或创建部署目录，请检查 SSH 登录、网络和服务器目录权限。' }
    scp $archive $serverScript "${remote}:~/apps/askdesk/"
    if ($LASTEXITCODE -ne 0) { throw '上传失败，请检查 SSH 连接和服务器磁盘空间后重试。' }

    # 只有服务端确认回滚成功时才报告已回滚。
    $rolledBack = $false
    ssh $remote "bash ~/apps/askdesk/server-deploy.sh $version" | ForEach-Object {
        Write-Host $_
        if ($_ -match '\] ROLLBACK OK$') { $rolledBack = $true }
    }
    $deployStatus = $LASTEXITCODE
    if ($deployStatus -eq 0) {
        Write-Host "访问地址：http://${ip}:8000"
    } elseif ($rolledBack) {
        Write-Host '已自动回滚到上一版本，请查看上面的日志'
        exit 1
    } else {
        throw '发布失败，未收到回滚成功确认。请查看上面的日志并登录服务器核对 current 和容器状态。'
    }
} catch {
    Write-Host $_.Exception.Message
    exit 1
} finally {
    # 只删除本次创建的压缩包和空目录。
    if ($null -ne $temp) {
        Remove-Item -LiteralPath $archive -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $temp.FullName -ErrorAction SilentlyContinue
    }
}