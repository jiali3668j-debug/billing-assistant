# -*- coding: utf-8 -*-
"""
================================================================
 CrewAI 多智能体微服务（独立进程，轻量 venv）
----------------------------------------------------------------
 由 api_server 的 /api/crew_chat 反向代理调用；自身通过 HTTP 复用
 api_server 的 /api/rag 与 /api/tool（RAG 与工具无需在本进程实现）。

 启动：
   C:/Users/yingx/.workbuddy/binaries/python/envs/crewai/Scripts/python.exe crewai_service.py
 默认端口 5090（可用 PORT 环境变量覆盖）。
================================================================
"""
import os
import sys
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crewai_runner  # 顶层导入会加载 CrewAI（仅一次）

CREW_SERVICE_PORT = int(os.environ.get("PORT", 5090))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/crew_chat":
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                data = {}
            q = (data.get("message") or "").strip()
            if not q:
                self._send(400, {"error": "message is required"})
                return
            try:
                out = crewai_runner.run_crew(q)
                self._send(200, out)
            except Exception as e:
                self._send(500, {"error": str(e), "response": "⚠️ 多智能体执行失败：" + str(e), "steps": []})
        else:
            self._send(404, {"error": "not found"})

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/health":
            self._send(200, {"status": "ok", "crew": "ready"})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"[CrewAI Service] 多智能体微服务已启动，监听端口 {CREW_SERVICE_PORT}")
    print(f"[CrewAI Service] 将反向连接 api_server: {crewai_runner.API_SERVER}")
    ThreadingHTTPServer(("0.0.0.0", CREW_SERVICE_PORT), Handler).serve_forever()
