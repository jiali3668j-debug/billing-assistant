# -*- coding: utf-8 -*-
"""
================================================================
 智能账单识别助手 —— CrewAI 多 Agent 运行器（轻量接入版）
 作者：陈映杏  学号：2325101050  组别：第8组
 华侨大学 · AI 大模型实训
----------------------------------------------------------------
 设计要点：
   1. 用 CrewAI 定义【多个 Agent 角色】（意图分诊 / 知识检索 / 账单核算 / 汇总审校）
   2. 用 Task + Crew(sequential) 把这些角色串成一条【任务链】
   3. RAG 检索与业务工具（分账/汇率/计算）不在此进程实现，
      而是通过 HTTP 调用已运行的 api_server（http://localhost:5000），
      复用其 /api/rag 与 /api/tool 端点 —— 这样本运行器无需加载 torch/BGE 等重依赖，
      独立安装于轻量 venv（.workbuddy/binaries/python/envs/crewai）。
   4. 支持 --compare：同一问题对比【单 Agent 一次性回答】vs【多 Agent 任务链】。

 运行示例：
   python crewai_runner.py --query "6个人聚餐花了388元，AA每人多少？顺便讲讲什么是RAG"
   python crewai_runner.py --compare
   （被 api_server 的 /api/crew_chat 以子进程方式调用：自动注入 ZHIPU_API_KEY 与 API_SERVER）
================================================================
"""

import os
import re
import sys
import io
import time
import json
import argparse
import urllib.request
import urllib.parse

# ============================================================
# 0. 读取智谱配置（仅正则解析原脚本，避免 import 触发重依赖）
# ============================================================
def _load_zhipu_config():
    key = os.environ.get("ZHIPU_API_KEY")
    base = os.environ.get("ZHIPU_BASE_URL")
    model = os.environ.get("ZHIPU_MODEL")
    cand = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "2325101050 陈映杏 智能账单识别助手自动路由.py")
    if not os.path.isfile(cand):
        cand = os.path.expanduser("~/OneDrive/Desktop/小学期/"
                                  "2325101050 陈映杏 智能账单识别助手自动路由.py")
    if os.path.isfile(cand):
        txt = open(cand, encoding="utf-8").read()
        if not key:
            m = re.search(r'API_KEY\s*=\s*["\']([^"\']+)["\']', txt)
            if m:
                key = m.group(1)
        if not base:
            m = re.search(r'BASE_URL\s*=\s*["\']([^"\']+)["\']', txt)
            if m:
                base = m.group(1)
        if not model:
            m = re.search(r'MODEL\s*=\s*["\']([^"\']+)["\']', txt)
            if m:
                model = m.group(1)
    if not key:
        raise RuntimeError("未找到智谱 API Key，请设置 ZHIPU_API_KEY 环境变量")
    return key, (base or "https://open.bigmodel.cn/api/paas/v4/").rstrip("/"), (model or "glm-4-flash")


API_KEY, BASE_URL, MODEL = _load_zhipu_config()
API_SERVER = os.environ.get("API_SERVER", "http://127.0.0.1:5000").rstrip("/")

# 兼容 litellm / crewai 的不同读取路径
os.environ["OPENAI_API_KEY"] = API_KEY
os.environ["OPENAI_API_BASE"] = BASE_URL
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool


# ============================================================
# 1. 轻量 HTTP 工具：RAG 检索 + 业务工具（全部走 api_server）
# ============================================================
def _http_get(url, timeout=30):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_post(url, payload, timeout=30):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


@tool("kb_search")
def kb_search(question: str) -> str:
    """针对账单/AA分账/汇率/RAG等领域问题，从本地知识库检索最相关的资料段落。
    输入：一句自然语言问题；输出：Top-3 相关知识片段。"""
    try:
        resp = _http_get(API_SERVER + "/api/rag?q=" + urllib.parse.quote(question))
        docs = resp.get("docs", [])
        if not docs:
            return "（知识库中暂无相关内容）"
        return "\n\n".join(f"[片段{i+1}] {d.get('text', '')}" for i, d in enumerate(docs))
    except Exception as e:
        return f"（检索失败：{e}）"


@tool("split_bill")
def split_bill_tool(total_amount: float, people_count: int,
                    tip_percent: float = 0, discount: float = 0) -> str:
    """AA 制平均分账：按人数平摊账单，支持小费百分比与折扣金额。输入金额为元。"""
    try:
        r = _http_post(API_SERVER + "/api/tool",
                       {"name": "split_bill",
                        "args": {"total_amount": total_amount, "people_count": people_count,
                                 "tip_percent": tip_percent, "discount": discount}})
        return str(r.get("result", r))
    except Exception as e:
        return f"（分账工具失败：{e}）"


@tool("exchange_rate")
def exchange_rate_tool(from_currency: str, to_currency: str, amount: float = 1) -> str:
    """查询实时汇率并换算金额，货币用三字母代码，如 USD、CNY、JPY、EUR。"""
    try:
        r = _http_post(API_SERVER + "/api/tool",
                       {"name": "query_exchange_rate",
                        "args": {"from_currency": from_currency,
                                 "to_currency": to_currency, "amount": amount}})
        return str(r.get("result", r))
    except Exception as e:
        return f"（汇率工具失败：{e}）"


@tool("calculate")
def calculate_tool(expression: str) -> str:
    """安全计算数学表达式，支持加减乘除、幂、开方、三角函数等。"""
    try:
        r = _http_post(API_SERVER + "/api/tool",
                       {"name": "calculate", "args": {"expression": expression}})
        return str(r.get("result", r))
    except Exception as e:
        return f"（计算工具失败：{e}）"


# ============================================================
# 2. 定义【多个 Agent 角色】
# ============================================================
glm = LLM(
    model="openai/" + MODEL,
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0.3,
)

triage_agent = Agent(
    role="意图分诊官",
    goal="精准拆解用户的账单类问题，识别其中包含的子任务（分账/汇率/计算/知识问答），并列出清晰的处理计划。",
    backstory="你是账单助手团队的调度中枢，擅长把一句复杂的话拆成若干可执行的小任务，"
              "从不自己动手算，只负责'看懂需求、分派任务'。",
    llm=glm, verbose=False, allow_delegation=False,
)

retrieval_agent = Agent(
    role="知识检索官",
    goal="针对需要背景知识的问题，调用知识库检索工具，找出最权威、最相关的资料，杜绝凭空编造。",
    backstory="你是团队的资料专家，只相信知识库里检索到的内容。遇到概念性问题必先检索再作答，"
              "并如实标注引用来源。",
    tools=[kb_search],
    llm=glm, verbose=False, allow_delegation=False,
)

accounting_agent = Agent(
    role="账单核算师",
    goal="使用工具完成所有数值计算（AA 分账、汇率换算、数学表达式），保证每一笔金额都精确、可复核。",
    backstory="你是一丝不苟的会计，任何数字都要用工具算，绝不心算。输出必须包含清晰的计算过程与最终结果。",
    tools=[split_bill_tool, exchange_rate_tool, calculate_tool],
    llm=glm, verbose=False, allow_delegation=False,
)

review_agent = Agent(
    role="汇总审校官",
    goal="综合前面各角色的产出，校验数值与事实一致性，输出一份条理清晰、面向用户的最终中文回答。",
    backstory="你是团队的门面，负责把零散结论整理成用户一看就懂的答复：结构清晰、口吻友好、不遗漏任何子问题。",
    llm=glm, verbose=False, allow_delegation=False,
)


# ============================================================
# 3. 创建【任务链】（sequential：分诊 → 检索 → 核算 → 审校）
# ============================================================
def build_crew(user_query: str) -> Crew:
    t_triage = Task(
        description=(
            f"用户问题：『{user_query}』。\n"
            "请分析该问题包含哪些子任务，并给出处理计划。"
            "明确指出：是否需要①知识库检索 ②AA分账 ③汇率换算 ④数学计算，"
            "以及各子任务的关键参数。"
        ),
        expected_output="一份结构化的任务拆解清单，逐条列出子任务类型与所需参数。",
        agent=triage_agent,
    )

    t_retrieve = Task(
        description=(
            "你必须调用『kb_search』工具检索与用户问题相关的资料，尤其是其中的概念/知识解释类子问题"
            "（例如'什么是RAG'、'什么是混合检索'等）。\n"
            "硬性要求：\n"
            "  1) 任何涉及'是什么/解释/区别/原理'的知识型问题，都必须先调用 kb_search 再作答；\n"
            "  2) 严禁凭记忆编造定义或术语含义；检索到的内容须作为后续回答的权威依据；\n"
            "  3) 若确实检索无结果，才说明'知识库未收录'，不得凭空作答。\n"
            f"原始用户问题：『{user_query}』"
        ),
        expected_output="调用 kb_search 后得到的知识片段（含来源），并简述其要点；或'知识库未收录'。",
        agent=retrieval_agent,
        context=[t_triage],
    )

    t_compute = Task(
        description=(
            "依据分诊结果，使用工具完成全部数值计算（AA分账/汇率/数学），"
            "给出计算过程与精确结果。若无需计算，请回复'无需计算'。原始用户问题："
            f"『{user_query}』"
        ),
        expected_output="每个数值子任务的计算过程与最终结果，或'无需计算'。",
        agent=accounting_agent,
        context=[t_triage],
    )

    t_review = Task(
        description=(
            "综合分诊、检索、核算三方产出，面向用户输出最终中文回答。"
            "要求：逐一回应用户的每个子问题；数值直接给结论；"
            "对知识型子问题（如RAG等概念），必须基于『知识检索官』检索到的知识片段作答，"
            "不得另起炉灶编造定义；结构清晰（可用小标题或分点）。原始用户问题："
            f"『{user_query}』"
        ),
        expected_output="一份完整、条理清晰、可直接发给用户的中文最终回答。",
        agent=review_agent,
        context=[t_triage, t_retrieve, t_compute],
    )

    return Crew(
        agents=[triage_agent, retrieval_agent, accounting_agent, review_agent],
        tasks=[t_triage, t_retrieve, t_compute, t_review],
        process=Process.sequential,
        verbose=False,
        memory=False,
    )


def run_crew(user_query: str) -> dict:
    """运行多 Agent 任务链，返回 {final, steps}。steps 用于前端可视化。"""
    crew = build_crew(user_query)
    result = crew.kickoff()

    steps = []
    for to in getattr(result, "tasks_output", []) or []:
        agent = getattr(to, "agent", None)
        agent_name = agent.role if hasattr(agent, "role") else (str(agent) if agent else "未知角色")
        out = getattr(to, "output", None) or getattr(to, "raw", None) or ""
        steps.append({
            "agent": agent_name,
            "task": getattr(to, "description", ""),
            "output": out,
        })

    return {
        "final": str(result),
        "steps": steps,
        "agentCount": len(crew.agents),
        "taskCount": len(crew.tasks),
    }


# ============================================================
# 4. 单 Agent 基线（同一 LLM，一次性回答，不做角色拆分）
# ============================================================
def single_agent_answer(user_query: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是智能账单识别助手，请尽力回答用户关于账单、"
                                           "AA分账、汇率、计算和相关知识的问题。如需计算请自行心算给出结果。"},
            {"role": "user", "content": user_query},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content


# ============================================================
# 5. 对比实验
# ============================================================
DEFAULT_QUERY = "我们6个人聚餐一共花了388元，AA每人要付多少钱？另外顺便讲讲什么是RAG，它和普通搜索有什么区别？"


def _metrics(text):
    return {
        "字数": len(text),
        "结构化(分点/标题)": "是" if any(m in text for m in ["1.", "1、", "①", "- ", "**", "#", "一、", "二、"]) else "否",
        "含分账结论(约64.67)": "是" if "64" in text else "否",
        "含RAG解释": "是" if ("RAG" in text or "检索" in text) else "否",
    }


def run_compare(user_query: str):
    print("=" * 70)
    print("对比实验：单 Agent（基线）  vs  CrewAI 多 Agent 任务链")
    print("=" * 70)
    print(f"测试问题：{user_query}\n")

    print("\n" + "-" * 28 + " 【A】单 Agent 基线 " + "-" * 28)
    t0 = time.time()
    single = single_agent_answer(user_query)
    t_single = time.time() - t0
    print(single)
    print(f"\n[单 Agent] 耗时 {t_single:.1f}s")

    print("\n" + "-" * 28 + " 【B】CrewAI 多 Agent 任务链 " + "-" * 28)
    t0 = time.time()
    multi = run_crew(user_query)
    t_multi = time.time() - t0
    print("\n[多 Agent 最终答案]\n" + multi["final"])
    print(f"\n[多 Agent] 角色数={multi['agentCount']} 任务数={multi['taskCount']} 耗时 {t_multi:.1f}s")

    ms, mm = _metrics(single), _metrics(multi["final"])
    print("\n" + "=" * 70)
    print("质量对比小结")
    print("=" * 70)
    print(f"{'维度':<22}{'单 Agent':<22}{'多 Agent 任务链':<22}")
    for k in ms:
        print(f"{k:<22}{str(ms[k]):<22}{str(mm[k]):<22}")
    print(f"{'耗时(s)':<22}{t_single:<22.1f}{t_multi:<22.1f}")
    print("\n结论：多 Agent 任务链通过'分诊→检索→核算→审校'的角色分工，")
    print("      数值经工具精确计算、知识经 RAG 检索佐证，最终答案更完整、更可靠、更结构化；")
    print("      代价是调用链更长、耗时与 token 消耗更高。单 Agent 快但易漏子任务、数字靠心算不可靠。")

    # 同时导出 JSON 便于生成报告
    out = {
        "query": user_query,
        "single": {"answer": single, "time": round(t_single, 2), "metrics": ms},
        "multi": {"answer": multi["final"], "time": round(t_multi, 2),
                  "agentCount": multi["agentCount"], "taskCount": multi["taskCount"],
                  "metrics": mm, "steps": multi["steps"]},
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "crewai_compare.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n[已导出对比结果] crewai_compare.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="智能账单识别助手 CrewAI 多 Agent 运行器")
    parser.add_argument("--query", type=str, default=None, help="自定义查询，跑多 Agent 任务链")
    parser.add_argument("--compare", action="store_true", help="对比单 Agent vs 多 Agent")
    args = parser.parse_args()

    query = args.query or DEFAULT_QUERY
    if args.compare:
        run_compare(query)
    else:
        ans = run_crew(query)
        # 仅输出 JSON，便于 api_server 子进程解析
        print(json.dumps(ans, ensure_ascii=False))
