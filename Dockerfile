# ============================================================
# 智能识别账单小助手 — Docker 镜像（Render Free 512MB 优化版）
#
# 内存优化要点：
#   1. 嵌入方案改为「智谱 embedding-3」云端 API —— 不再加载本地 BGE 模型，
#      因此彻底移除 torch / sentence-transformers / huggingface_hub（省 ~500MB 内存）。
#   2. 不再下载任何本地模型权重，镜像更小、构建更快。
#   3. 移除 ChromaDB（改用纯内存向量库 + 余弦相似度），无 Rust/sqlite 兼容问题。
#   4. 单进程常驻约 150~250MB，远低于 Free 512MB 上限。
#
# 单容器运行：
#   - api_server.py    (Web 服务，监听 $PORT，默认 5000)【主进程】
#   - crewai_service.py(多智能体微服务，仅当 ENABLE_CREWAI=true 时后台启动；默认关闭)
# ============================================================
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    CREWAI_DISABLE_TELEMETRY=true \
    OTEL_SDK_DISABLED=true

WORKDIR /app

# 1) 系统依赖（纯 Python 依赖，无需编译工具链）
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 2) Python 依赖（已移除 torch / sentence-transformers / huggingface_hub）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3) 应用代码
COPY app/ /app/

# 4) 对外端口
EXPOSE 5000

# 5) 默认环境变量
ENV PORT=5000 \
    CREW_SERVICE_URL=http://127.0.0.1:5090 \
    API_SERVER=http://127.0.0.1:5000 \
    ENABLE_CREWAI=false

# 6) 入口脚本
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
