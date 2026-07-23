# -*- coding: utf-8 -*-
"""
============================================================
学小助 · 智能账单识别助手 — Flask API Server
华侨大学 AI 大模型实训 · 第8组 · 陈映杏
============================================================
为前端 HTML 提供 REST API，连接真实 AI 后端。

启动方式：
  python api_server.py

然后打开浏览器访问 http://localhost:5000

前端 HTML 中的 CONFIG.apiUrl 设为 'http://localhost:5000' 即可连接。
============================================================
"""

import os
import sys
import io
import json
import time
import builtins
import importlib.util
import subprocess
import urllib.request
import urllib.error

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from openai import OpenAI

# ============================================================
# 第一部分：加载原始模块（复用 RAG / 路由 / 提示词 / 工具函数）
# ============================================================

def _load_original_module():
    """导入原始脚本模块，复用其中所有组件"""
    original_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "2325101050 陈映杏 智能账单识别助手自动路由.py"
    )
    if not os.path.isfile(original_path):
        original_path = os.path.join(
            os.path.expanduser("~/OneDrive/Desktop/小学期"),
            "2325101050 陈映杏 智能账单识别助手自动路由.py"
        )

    _count = [0]
    def _mock_input(*args, **kwargs):
        _count[0] += 1
        return "0" if _count[0] <= 1 else "exit"

    orig_input = builtins.input
    orig_stdout = sys.stdout
    builtins.input = _mock_input
    sys.stdout = io.StringIO()
    try:
        spec = importlib.util.spec_from_file_location("_original_agent", original_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        builtins.input = orig_input
        sys.stdout = orig_stdout
    return mod


print("正在加载原始模块（RAG / 路由 / 提示词 / 工具）...")
orig = _load_original_module()
print("原始模块加载完成！\n")

# ============================================================
# 第二部分：复用原始模块的组件
# ============================================================

PROMPTS = orig.PROMPTS
Router = orig.Router
KB_INSTRUCTION = orig.KB_INSTRUCTION
search_kb = orig.search_kb
search_kb_scored = orig.search_kb_scored
rewrite_query = orig.rewrite_query
TOOLS = orig.TOOLS
execute_tool = orig.execute_tool
# 优先使用 Render 控制台注入的 ZHIPU_API_KEY；未设置时才回退到原始脚本里的默认值。
# 这样你的智谱 Key 才是真正生效的，避免误用源码里写死的他人 Key。
API_KEY = os.environ.get("ZHIPU_API_KEY") or orig.API_KEY
BASE_URL = os.environ.get("ZHIPU_BASE_URL") or orig.BASE_URL
MODEL = os.environ.get("ZHIPU_MODEL") or orig.MODEL

# 初始化知识库（加载嵌入模型 + Reranker + ChromaDB）
orig._init_kb()

# 初始化路由引擎
router = Router()

# 创建 OpenAI 客户端（使用 Render 注入的 Key / 模型，回退源码默认值）
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
# 让原始模块的 embedding / 查询改写也复用同一个（环境感知的）客户端
orig.client = client

# ============================================================
# 第三部分：Flask App
# ============================================================

app = Flask(__name__)
CORS(app)

# HTML 文件路径
HTML_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "ai-billing-assistant.html")


@app.route("/")
def index():
    """提供前端 HTML 页面"""
    if os.path.isfile(HTML_FILE):
        return send_file(HTML_FILE)
    return "<h1>ai-billing-assistant.html not found</h1>", 404


@app.route("/api/modes")
def get_modes():
    """返回可用模式列表"""
    modes = list(PROMPTS.keys())
    return jsonify({"modes": modes})


@app.route("/api/tools")
def get_tools():
    """返回可用工具列表"""
    return jsonify({
        "tools": [{"name": t["function"]["name"], "description": t["function"]["description"]}
                  for t in TOOLS]
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    处理聊天消息

    请求体:
    {
        "message": "用户输入",
        "mode": "auto | 账单识别 | 消费分析 | ...",
        "autoRoute": true/false
    }

    返回:
    {
        "response": "AI 回复",
        "mode": "实际使用的模式",
        "routeInfo": { "mode": "...", "confidence": 0.9 },
        "ragResults": [{ "text": "...", "score": 0.9 }],
        "toolCalls": [{ "name": "...", "args": {...}, "result": "..." }]
    }
    """
    data = request.get_json()
    user_input = data.get("message", "").strip()
    mode = data.get("mode", "auto")
    auto_route = data.get("autoRoute", True)

    if not user_input:
        return jsonify({"error": "message is required"}), 400

    result = {
        "response": "",
        "mode": mode,
        "routeInfo": None,
        "ragResults": [],
        "toolCalls": [],
    }

    # ---- 1. 自动路由 ----
    if auto_route or mode == "auto":
        detected_mode, confidence, ranked = router.route(user_input)
        result["routeInfo"] = {
            "input": user_input,
            "mode": detected_mode or "账单问答",
            "confidence": confidence,
            "ranked": [(m, round(s, 4)) for m, s in ranked[:5]] if ranked else [],
        }
        mode = detected_mode or "账单问答"
        result["mode"] = mode
        router.last_mode = mode

    # ---- 2. RAG 检索（带真实相关性分数）----
    rag_found = False
    top_score = 0.0
    try:
        rewritten_q = rewrite_query(user_input)
        rag_payload = search_kb_scored(rewritten_q)
        kb_results = [d["text"] for d in rag_payload["docs"]]
        rag_found = rag_payload["found"]
        top_score = rag_payload["top_score"]
        result["ragResults"] = [
            {"text": d["text"], "score": d["score"], "level": d["level"]}
            for d in rag_payload["docs"]
        ]
        result["ragInfo"] = {
            "found": rag_found,
            "topScore": top_score,
            "threshold": rag_payload["threshold"],
            "query": rag_payload["query"],
        }
    except Exception as e:
        result["ragResults"] = []
        result["ragInfo"] = {"found": False, "topScore": 0.0, "threshold": 0.2, "query": ""}
        print(f"[RAG Error] {e}")

    # ---- 3. 构建系统提示词 ----
    system_prompt = PROMPTS.get(mode, PROMPTS.get("账单问答", "")) + KB_INSTRUCTION

    if kb_results and rag_found:
        reference_text = "参考资料：\n" + "\n".join(
            f"  {i+1}. {doc}" for i, doc in enumerate(kb_results)
        )
    elif kb_results and not rag_found:
        # 检索到了文档但相关性低：作为弱参考附在最后，并提示模型谨慎使用
        reference_text = ("（以下为知识库中相关性较低的参考内容，请谨慎甄别，"
                          "必要时基于通用知识回答）\n" +
                          "\n".join(f"  {i+1}. {doc}" for i, doc in enumerate(kb_results)))
    else:
        reference_text = ""
    augmented_input = reference_text + "\n\n用户问题：" + user_input

    # ---- 4. LLM 调用（带工具调用循环）----
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": augmented_input},
    ]

    tool_schemas = [t for t in TOOLS]

    max_rounds = 5  # 最多 5 轮工具调用
    for _ in range(max_rounds):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=tool_schemas,
                temperature=0.7,
                max_tokens=2048,
            )
        except Exception as e:
            result["response"] = f"[服务暂时不可用] {e}"
            return jsonify(result)

        msg = response.choices[0].message

        # 将 assistant 消息加入历史
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in (msg.tool_calls or [])
            ] if msg.tool_calls else None,
        })

        # 如果有工具调用，执行并继续循环
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_name = tc.function.name
                try:
                    tool_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                try:
                    tool_result = execute_tool(tool_name, tool_args)
                except Exception as e:
                    tool_result = f"[工具执行错误] {e}"

                result["toolCalls"].append({
                    "name": tool_name,
                    "args": tool_args,
                    "result": tool_result,
                })

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(tool_result),
                })
        else:
            # 没有工具调用，返回最终回复
            result["response"] = msg.content or ""
            break
    else:
        result["response"] = result["response"] or "（达到最大工具调用轮数）"

    return jsonify(result)


# ============================================================
# 3.5 CrewAI 多智能体接入
#    crewai_runner 运行在独立轻量 venv（.workbuddy/binaries/python/envs/crewai），
#    由本服务以子进程方式调用；RAG 与业务工具复用本服务的 /api/rag 与 /api/tool，
#    因此无需在 crewai venv 中加载 torch/BGE 等重依赖。
# ============================================================
CREW_SERVICE_URL = os.environ.get("CREW_SERVICE_URL", "http://127.0.0.1:5090")


@app.route("/api/rag")
def api_rag():
    """轻量 RAG 检索端点（供 CrewAI 运行器经 HTTP 调用，复用本服务检索能力）"""
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"docs": [], "found": False, "top_score": 0.0,
                        "threshold": 0.2, "query": "", "error": "empty query"})
    try:
        payload = search_kb_scored(q)
        return jsonify({
            "docs": payload["docs"],
            "found": payload["found"],
            "top_score": payload["top_score"],
            "threshold": payload["threshold"],
            "query": payload["query"],
        })
    except Exception as e:
        return jsonify({"docs": [], "found": False, "top_score": 0.0,
                        "threshold": 0.2, "query": q, "error": str(e)})


@app.route("/api/tool", methods=["POST"])
def api_tool():
    """轻量工具执行端点（供 CrewAI 运行器经 HTTP 调用，复用本服务工具函数）"""
    data = request.get_json(silent=True) or {}
    name = data.get("name", "")
    args = data.get("args", {}) or {}
    try:
        result = execute_tool(name, args)
    except Exception as e:
        result = f"[工具执行错误] {e}"
    return jsonify({"result": result})


@app.route("/api/crew_chat", methods=["POST"])
def crew_chat():
    """多智能体（CrewAI）聊天端点：反向代理到独立的 CrewAI 微服务（crewai_service.py）。

    CrewAI 运行在独立的轻量 venv（.workbuddy/binaries/python/envs/crewai），
    以独立进程启动（避免嵌套子进程的沙箱删除限制），本服务仅做反向代理。
    """
    data = request.get_json(silent=True) or {}
    user_input = data.get("message", "").strip()
    if not user_input:
        return jsonify({"error": "message is required"}), 400
    try:
        req = urllib.request.Request(
            CREW_SERVICE_URL + "/crew_chat",
            data=json.dumps({"message": user_input}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=170) as r:
            out = json.loads(r.read().decode("utf-8"))
        out.setdefault("crewAvailable", True)
        out.setdefault("mode", "crewai")
        return jsonify(out)
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read().decode("utf-8"))
        except Exception:
            err = {"error": str(e)}
        err.setdefault("crewAvailable", True)
        return jsonify(err), e.code
    except Exception as e:
        return jsonify({
            "error": str(e),
            "response": "⚠️ 多智能体服务不可用：" + str(e) +
                       "（请确认 crewai_service.py 已启动：python crewai_service.py）",
            "steps": [], "crewAvailable": False}), 503


@app.route("/api/health")
def health():
    """健康检查"""
    return jsonify({"status": "ok", "model": MODEL})


# ============================================================
# 第四部分：启动
# ============================================================

if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  学小助 · 智能账单识别助手 — API Server")
    print("=" * 60)
    print(f"  模型: {MODEL}")
    print(f"  模式: {list(PROMPTS.keys())}")
    print(f"  工具: {[t['function']['name'] for t in TOOLS]}")
    print(f"  知识库: {len(search_kb('test'))} 条文档")
    print(f"  CrewAI 多智能体: 反向代理至微服务 {CREW_SERVICE_URL}（需另启 crewai_service.py）")
    print()
    print("  前端页面: http://localhost:5000")
    print("  API 端点: http://localhost:5000/api/chat")
    print("=" * 60)
    print()

    # debug=False: 公网穿透时不要暴露 Werkzeug 交互式调试器（避免远程代码执行风险）
    # threaded=True: 支持并发请求（公网多用户同时访问）
    # PORT 可通过环境变量覆盖（便于多实例/测试）
    _port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=_port, debug=False, use_reloader=False, threaded=True)
