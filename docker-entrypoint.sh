#!/bin/sh
# 容器入口：单容器内拉起两个服务
#   - api_server.py     : Web 服务，监听 $PORT（云托管注入，默认 5000）【主进程】
#   - crewai_service.py : 多智能体微服务，内部固定端口 5090（后台）
set -e

# 外部 Web 端口（Render 会注入 PORT 环境变量）
PORT="${PORT:-5000}"

# 先设置环境变量（crewai 回连地址），再启动任何服务
export API_SERVER="http://127.0.0.1:${PORT}"
export CREW_SERVICE_URL="http://127.0.0.1:5090"

# 多智能体微服务：仅当 ENABLE_CREWAI=true 时才后台启动（默认关闭，省内存）
# 关闭时「多智能体」标签页会提示不可用，但核心聊天/RAG 仍正常运行。
if [ "${ENABLE_CREWAI:-false}" = "true" ]; then
    python /app/crewai_service.py &
fi

# API Server 作为前台主进程运行（Render 检测此端口作为主端口）
exec python /app/api_server.py
