"""
============================================================
学小助 · 智能识别账单助手
华侨大学 AI 大模型实训
============================================================
功能：多轮对话 + 流式输出 + 5种账单处理模式 + Function Calling（4个工具）
提示词架构：CRISP 原则 + Few-Shot 示例 + CoT 推理链

5个模式：
  1. 账单识别 — CRISP 结构化提取 + 5步 CoT 推理 + 2个 Few-Shot
  2. 消费分析 — 5步 CoT 数据分析 + 1个完整 Few-Shot（含数据验算）
  3. 记账助手 — 5步 CoT 对话流 + 3个 Few-Shot（逐笔→日终）
  4. 预算管理 — 3阶段 CoT 全流程 + 2个 Few-Shot（制定→跟踪）
  5. 账单问答 — 4步 CoT 问答 + 2个 Few-Shot（对比→技巧）

使用方法：
  Windows 命令行先设置编码：$env:PYTHONIOENCODING="utf-8"
  1. 把 API_KEY 替换成你自己的 Key
  2. 选择模型（智谱 / DeepSeek），注释掉另一个
  3. 终端运行：python 2325101050 陈映杏 智能账单识别助手CRISP提示词.py
  4. 运行后先选模式，然后输入账单内容或提问
============================================================
"""

from openai import OpenAI
import os
# 嵌入方案：改用「智谱 embedding-3」云端 API（见下方知识库模块），
# 不再加载本地 BGE 模型，省去 torch / sentence_transformers（约 400~500MB 内存）。
from rank_bm25 import BM25Okapi
import jieba

# ============================================================
# 第一步：配置 API Key（二选一，把不用的那行注释掉）
# ============================================================

# --- 选项A：智谱AI（GLM-4-Flash）- 免费额度，注册即用 ---
# 注册地址：https://open.bigmodel.cn
# 注册后在「API Keys」页面创建 Key 复制过来
API_KEY = "b05121cfca4646d597674693485e5b02.ENld4BBVdwJP71h7"
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-4-flash"

# --- 选项B：DeepSeek - 性价比最高 ---
# 注册地址：https://platform.deepseek.com
# API_KEY = "你的DeepSeek_API_KEY"
# BASE_URL = "https://api.deepseek.com"
# MODEL = "deepseek-chat"

# ============================================================
# 第二步：创建客户端（不用改）
# ============================================================
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)

# ============================================================
# 嵌入专用客户端（始终走「智谱 embedding-3」云端 API）
# 与对话客户端分离：embedding-3 仅智谱提供，必须连智谱 base_url。
# 默认用本文件写死的智谱 Key；可用 ZHIPU_EMBED_KEY / ZHIPU_EMBED_BASE_URL 覆盖
# （例如用你自己的智谱 Key 以免他人 Key 额度耗尽）。
# ============================================================
ZHIPU_EMBED_BASE_DEFAULT = "https://open.bigmodel.cn/api/paas/v4/"
EMBED_MODEL = "embedding-3"
EMBED_KEY = os.environ.get("ZHIPU_EMBED_KEY") or API_KEY
EMBED_BASE = os.environ.get("ZHIPU_EMBED_BASE_URL") or ZHIPU_EMBED_BASE_DEFAULT
embed_client = OpenAI(api_key=EMBED_KEY, base_url=EMBED_BASE)

# ============================================================
# 第三步：Function Calling 工具定义（6个工具：5个标准库 + 1个公网API）
# ============================================================
import datetime as _dt
import random as _random
import string as _string
import json as _json
import math as _math
import urllib.request as _urllib_req
import urllib.error as _urllib_err

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间，包括年月日、时分秒、星期几",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "安全地执行数学表达式计算，支持加减乘除、幂运算、三角函数、对数等常见数学运算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如 '2 + 3 * 4'、'sqrt(16)'、'sin(pi/2)'",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_password",
            "description": "生成随机密码，可指定长度和是否包含特殊字符",
            "parameters": {
                "type": "object",
                "properties": {
                    "length": {
                        "type": "integer",
                        "description": "密码长度，默认 12，范围 4-64",
                        "default": 12,
                    },
                    "use_special": {
                        "type": "boolean",
                        "description": "是否包含特殊字符（!@#$%^&*等），默认 True",
                        "default": True,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "roll_dice",
            "description": "掷骰子，可指定骰子面数和投掷次数，返回每次的结果和总和",
            "parameters": {
                "type": "object",
                "properties": {
                    "sides": {
                        "type": "integer",
                        "description": "骰子面数，默认 6（标准骰子），范围 2-100",
                        "default": 6,
                    },
                    "count": {
                        "type": "integer",
                        "description": "投掷次数，默认 1，范围 1-100",
                        "default": 1,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "split_bill",
            "description": "AA制分账：将账单总金额按人数平均分摊，支持添加小费和折扣，返回每人应付金额和明细",
            "parameters": {
                "type": "object",
                "properties": {
                    "total_amount": {
                        "type": "number",
                        "description": "账单总金额（元）",
                    },
                    "people_count": {
                        "type": "integer",
                        "description": "分摊人数，范围 1-100",
                    },
                    "tip_percent": {
                        "type": "number",
                        "description": "小费比例（%），默认 0，如 15 表示 15% 小费",
                        "default": 0,
                    },
                    "discount": {
                        "type": "number",
                        "description": "折扣金额（元），默认 0，如满减优惠",
                        "default": 0,
                    },
                },
                "required": ["total_amount", "people_count"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_exchange_rate",
            "description": "查询实时汇率并换算金额：接入公网API（open.er-api.com），支持全球货币互转，如美元转人民币、欧元转日元等",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_currency": {
                        "type": "string",
                        "description": "源货币代码（3字母大写），如 USD（美元）、EUR（欧元）、JPY（日元）、GBP（英镑）",
                    },
                    "to_currency": {
                        "type": "string",
                        "description": "目标货币代码（3字母大写），如 CNY（人民币）、USD（美元）",
                    },
                    "amount": {
                        "type": "number",
                        "description": "要换算的金额，默认 1",
                        "default": 1,
                    },
                },
                "required": ["from_currency", "to_currency"],
            },
        },
    },
]


def get_current_time():
    """获取当前日期和时间"""
    now = _dt.datetime.now()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return (
        f"当前时间：{now.strftime('%Y年%m月%d日 %H:%M:%S')} "
        f"{weekdays[now.weekday()]}"
    )


def calculate(expression):
    """安全执行数学表达式计算"""
    # 白名单：只允许数字、运算符、数学函数和常数
    allowed_names = {
        # math 模块常用函数
        "sin": _math.sin, "cos": _math.cos, "tan": _math.tan,
        "asin": _math.asin, "acos": _math.acos, "atan": _math.atan,
        "sinh": _math.sinh, "cosh": _math.cosh, "tanh": _math.tanh,
        "sqrt": _math.sqrt, "pow": pow, "abs": abs, "round": round,
        "log": _math.log, "log10": _math.log10, "log2": _math.log2,
        "exp": _math.exp, "factorial": _math.factorial,
        "floor": _math.floor, "ceil": _math.ceil,
        "degrees": _math.degrees, "radians": _math.radians,
        # 常数
        "pi": _math.pi, "e": _math.e, "tau": _math.tau,
    }
    try:
        # 编译表达式，只允许 eval 节点
        code = compile(expression, "<calculate>", "eval")
        # 检查是否只使用了允许的名称
        for name in code.co_names:
            if name not in allowed_names:
                return f"[错误] 不支持的操作: {name}"
        result = eval(code, {"__builtins__": {}}, allowed_names)
        if isinstance(result, float):
            # 控制浮点精度，避免 0.1+0.2 之类的问题
            result = round(result, 10)
        return f"计算结果: {expression} = {result}"
    except SyntaxError:
        return f"[错误] 表达式语法错误: {expression}"
    except Exception as e:
        return f"[错误] 计算失败: {e}"


def generate_password(length=12, use_special=True):
    """生成随机密码"""
    length = max(4, min(length, 64))  # 限制范围
    chars = _string.ascii_letters + _string.digits
    if use_special:
        chars += "!@#$%^&*()-_=+[]{}|;:,.<>?/"
    password = "".join(_random.choice(chars) for _ in range(length))
    return f"生成的密码（{length}位{'，含特殊字符' if use_special else ''}）：{password}"


def roll_dice(sides=6, count=1):
    """掷骰子"""
    sides = max(2, min(sides, 100))
    count = max(1, min(count, 100))
    results = [_random.randint(1, sides) for _ in range(count)]
    total = sum(results)
    if count == 1:
        return f"掷 {sides} 面骰子：{results[0]}"
    else:
        return f"掷 {count} 次 {sides} 面骰子：{results}，总和 = {total}"


def split_bill(total_amount, people_count, tip_percent=0, discount=0):
    """
    AA制分账：将账单总金额按人数平均分摊。
    支持添加小费比例和折扣金额，返回每人应付金额及分账明细。

    参数：
        total_amount:  账单总金额（元）
        people_count:  分摊人数
        tip_percent:   小费比例（%），默认 0
        discount:      折扣金额（元），默认 0
    """
    # 参数校验
    if total_amount < 0:
        return "[错误] 账单金额不能为负数"
    if people_count < 1 or people_count > 100:
        return "[错误] 分摊人数必须在 1-100 之间"
    if discount < 0 or discount > total_amount:
        return "[错误] 折扣金额必须在 0 到账单总额之间"

    # 计算步骤
    discounted = total_amount - discount           # 折后金额
    tip_amount = round(discounted * tip_percent / 100, 2)  # 小费金额
    final_total = round(discounted + tip_amount, 2)        # 最终应付总额
    per_person = round(final_total / people_count, 2)      # 每人应付

    # 处理分摊后余数（确保每人金额加起来 = 最终总额）
    remainder = round(final_total - per_person * people_count, 2)
    adjust = round(per_person + remainder, 2) if people_count > 0 else per_person

    # 构造明细
    lines = [
        f"========== AA制分账明细 ==========",
        f"账单总额：  ￥{total_amount:.2f}",
    ]
    if discount > 0:
        lines.append(f"折扣金额：  -￥{discount:.2f}")
        lines.append(f"折后金额：  ￥{discounted:.2f}")
    if tip_percent > 0:
        lines.append(f"小费({tip_percent}%)： +￥{tip_amount:.2f}")
    lines.append(f"应付总额：  ￥{final_total:.2f}")
    lines.append(f"分摊人数：  {people_count} 人")
    lines.append(f"-" * 36)
    lines.append(f"每人应付：  ￥{per_person:.2f}")
    if remainder != 0:
        lines.append(f"（余数 ￥{abs(remainder):.2f} {'由1人多付' if remainder > 0 else '已均摊'}）")
    lines.append(f"==================================")

    return "\n".join(lines)


def query_exchange_rate(from_currency, to_currency, amount=1):
    """
    查询实时汇率并换算金额。
    接入公网 API：open.er-api.com（免费、无需 API Key）。

    参数：
        from_currency: 源货币代码（如 "USD"）
        to_currency:   目标货币代码（如 "CNY"）
        amount:        换算金额，默认 1
    """
    from_currency = from_currency.upper().strip()
    to_currency = to_currency.upper().strip()
    if amount <= 0:
        return "[错误] 换算金额必须大于 0"

    # 货币代码长度校验
    if len(from_currency) != 3 or len(to_currency) != 3:
        return "[错误] 货币代码必须是 3 个字母（如 USD、CNY、EUR）"

    # 相同货币直接返回
    if from_currency == to_currency:
        return f"1 {from_currency} = 1 {to_currency}（相同货币，无需换算）\n换算金额：{amount} {from_currency} = {amount} {to_currency}"

    # 调用公网 API：open.er-api.com/v6/latest/{基础货币}
    api_url = f"https://open.er-api.com/v6/latest/{from_currency}"

    try:
        # 构造请求，设置 User-Agent 和超时
        req = _urllib_req.Request(api_url, headers={"User-Agent": "BillAssistant/1.0"})
        with _urllib_req.urlopen(req, timeout=10) as resp:
            data = _json.loads(resp.read().decode("utf-8"))

        # 检查 API 返回状态
        if data.get("result") != "success":
            return f"[错误] API 返回失败: {data.get('error-type', '未知错误')}"

        rates = data.get("rates", {})
        if to_currency not in rates:
            return f"[错误] 不支持的目标货币: {to_currency}"

        rate = rates[to_currency]
        converted = round(amount * rate, 2)
        update_time = data.get("time_last_update_utc", "未知")

        # 货币中文名映射
        currency_names = {
            "USD": "美元", "CNY": "人民币", "EUR": "欧元", "JPY": "日元",
            "GBP": "英镑", "KRW": "韩元", "HKD": "港币", "TWD": "新台币",
            "SGD": "新加坡元", "AUD": "澳元", "CAD": "加元", "CHF": "瑞士法郎",
            "THB": "泰铢", "RUB": "俄罗斯卢布", "INR": "印度卢比",
        }
        from_name = currency_names.get(from_currency, from_currency)
        to_name = currency_names.get(to_currency, to_currency)

        lines = [
            f"========== 实时汇率换算 ==========",
            f"源货币：  {from_currency}（{from_name}）",
            f"目标货币：{to_currency}（{to_name}）",
            f"当前汇率：1 {from_currency} = {rate} {to_currency}",
            f"-" * 36,
            f"换算金额：{amount} {from_currency} = {converted} {to_currency}",
            f"-" * 36,
            f"数据来源：open.er-api.com（公网免费API）",
            f"更新时间：{update_time}",
            f"==================================",
        ]
        return "\n".join(lines)

    except _urllib_err.URLError as e:
        return f"[错误] 网络请求失败: {e.reason}"
    except _urllib_err.HTTPError as e:
        return f"[错误] HTTP错误 {e.code}: {e.reason}"
    except Exception as e:
        return f"[错误] 查询失败: {e}"


def execute_tool(tool_name, arguments):
    """
    统一分发工具调用。
    参数：
        tool_name: 工具名称（字符串）
        arguments: 工具参数（字典，已由模型端解析好的 JSON）
    返回：
        工具执行结果（字符串）
    """
    tool_map = {
        "get_current_time": get_current_time,
        "calculate": calculate,
        "generate_password": generate_password,
        "roll_dice": roll_dice,
        "split_bill": split_bill,
        "query_exchange_rate": query_exchange_rate,
    }
    func = tool_map.get(tool_name)
    if func is None:
        return f"[错误] 未知工具: {tool_name}"
    try:
        result = func(**arguments)
        return str(result)
    except TypeError as e:
        return f"[错误] 工具参数错误 ({tool_name}): {e}"
    except Exception as e:
        return f"[错误] 工具执行异常 ({tool_name}): {e}"


# ============================================================
# 知识库检索模块（RAG）
# ============================================================

# ---- 全局变量：轻量内存向量库（不再加载本地 BGE / ChromaDB）----
_kb_cache = None        # [{text, vector}] 已向量化文档（懒加载）
_bm25_index = None      # BM25 关键词检索索引
_bm25_docs = None       # BM25 索引对应文档
_kb_ready = False       # 是否已尝试初始化

# 智谱 embedding 模型（云端 API，无需本地模型，省数百 MB 内存）
EMBED_MODEL = "embedding-3"

# 默认知识库：账单 / 理财 / 信贷常识（可自行扩充，替换或追加条目即可）
DEFAULT_KB = [
    "花呗是蚂蚁集团提供的消费信贷产品，支持先消费后还款，按时全额还款免息。",
    "花呗分期手续费率通常为每期 0.5%~0.75%，分期期数越长，总手续费越高。",
    "花呗逾期会产生逾期罚息并影响芝麻信用，建议设置自动还款避免遗忘。",
    "信用卡账单日汇总当期消费，还款日之前还清可享免息期。",
    "信用卡最低还款额一般为账单金额的 10%，未全额还款将从消费日起计收利息。",
    "记账核心是把每笔支出按类别（餐饮、交通、购物、居住等）归类，便于月度分析。",
    "预算管理建议用 50/30/20 法则：50% 必要开支、30% 弹性消费、20% 储蓄。",
    "消费分析常见指标：月度总支出、各类别占比、环比变化、单笔异常大额。",
    "省钱技巧：先列购物清单再下单、关闭免密支付、用比价工具、取消不常用订阅。",
    "识别隐形消费：自动续费会员、打车溢价时段、外卖配送费、信用卡年费。",
    "支付宝或微信的账单导出可生成 CSV，便于导入记账软件做长期趋势分析。",
    "应急备用金建议预留 3~6 个月生活必要开支，存放于流动性高的账户。",
    "理财产品风险等级 R1（低）到 R5（高），收益与风险正相关，需匹配承受力。",
    "基金定投分批买入摊平成本，适合长期储蓄型目标，但短期仍有波动风险。",
    "个税专项附加扣除含子女教育、住房贷款利息、赡养老人、租房等，可减税。",
    "账单诈骗识别：陌生链接催款、要求转账到安全账户、冒充客服索要验证码均属诈骗。",
    "理性消费：区分需要与想要，大额支出遵循 24 小时冷静期再决定。",
    "信用卡积分可兑权益但注意有效期，部分消费（如取现）不计积分。",
]


def _zhipu_embed(texts):
    """调用智谱 embedding-3 生成向量；texts 为字符串列表，返回向量列表。"""
    resp = embed_client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def _cosine(a, b):
    """纯 Python 余弦相似度（不依赖 numpy）"""
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (_math.sqrt(na) * _math.sqrt(nb))


def _init_kb():
    """懒加载知识库：用智谱 embedding-3 向量化默认语料并构建 BM25 索引。"""
    global _kb_cache, _bm25_index, _bm25_docs, _kb_ready
    if _kb_ready:
        return
    _kb_ready = True
    try:
        print("  [知识库] 正在用智谱 embedding-3 向量化默认语料 ...")
        vectors = _zhipu_embed(DEFAULT_KB)
        _kb_cache = [{"text": t, "vector": v} for t, v in zip(DEFAULT_KB, vectors)]
        print(f"  [知识库] 向量化完成，共 {len(_kb_cache)} 条文档")
    except Exception as e:
        print(f"  [知识库] embedding 初始化失败（仅用 LLM 兜底）：{e}")
        _kb_cache = []
    try:
        _bm25_docs = DEFAULT_KB
        tokenized = [list(jieba.cut(doc)) for doc in _bm25_docs]
        _bm25_index = BM25Okapi(tokenized)
        print(f"  [知识库] BM25 索引构建完成，共 {len(_bm25_docs)} 条文档")
    except Exception as e:
        print(f"  [知识库] BM25 索引失败（跳过关键词召回）：{e}")
        _bm25_index = None
        _bm25_docs = None


def bm25_search(question, top_k=10):
    """
    BM25 关键词检索：基于词频-逆文档频率的精确关键词匹配。
    与向量语义召回互补（如"花呗分期费率"这类精确词）。
    返回 [(doc_index, doc_text, bm25_score), ...] 按分数降序排列。
    """
    _init_kb()
    if _bm25_index is None or not _bm25_docs:
        return []
    tokenized_query = list(jieba.cut(question))
    scores = _bm25_index.get_scores(tokenized_query)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(i, _bm25_docs[i], float(scores[i])) for i in top_indices]


def _vector_recall(question, top_k=10):
    """向量语义召回（智谱 embedding-3 + 余弦相似度），返回 [(text, score), ...]"""
    _init_kb()
    if not _kb_cache:
        return []
    try:
        qv = _zhipu_embed([question])[0]
    except Exception as e:
        print(f"    [向量召回] embedding 失败：{e}")
        return []
    scored = [(item["text"], _cosine(qv, item["vector"])) for item in _kb_cache]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def _hybrid_retrieve(question, top_k=10):
    """
    混合检索：向量召回 + BM25 召回 → RRF 融合。
    返回 [(score, text), ...] 按融合分数降序（无本地 Reranker，直接用 RRF 分数）。
    """
    vector_docs = _vector_recall(question, top_k=top_k)
    print(f"    [Hybrid] 向量召回 {len(vector_docs)} 条候选")
    bm25_results = bm25_search(question, top_k=top_k)
    bm25_docs_list = [(doc, score) for _, doc, score in bm25_results]
    print(f"    [Hybrid] BM25 召回 {len(bm25_docs_list)} 条候选")

    if not vector_docs and not bm25_docs_list:
        return []

    K = 60
    rrf = {}
    for rank, (doc, _) in enumerate(vector_docs):
        rrf[doc] = rrf.get(doc, 0.0) + 1.0 / (rank + 1 + K)
    for rank, (doc, _) in enumerate(bm25_docs_list):
        rrf[doc] = rrf.get(doc, 0.0) + 1.0 / (rank + 1 + K)

    sorted_rrf = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
    print(f"    [RRF] 融合后 {len(sorted_rrf)} 条唯一文档")
    if len(sorted_rrf) >= 3:
        print("    [RRF] Top 3 RRF 分数: " +
              ", ".join(f"{s:.6f}" for _, s in sorted_rrf[:3]))

    return [(s, d) for d, s in sorted_rrf[:top_k]]


def search_kb(question, top_k=3):
    """
    混合检索入口（兼容原签名）：返回 top_k 条文档文本列表。
    流程：向量语义召回（智谱 embedding-3）+ BM25 关键词召回 → RRF 融合。
    无结果时返回占位提示，由 LLM 兜底。
    """
    scored = _hybrid_retrieve(question, top_k=max(10, top_k))
    if not scored:
        return ["（知识库中暂无相关内容）"]
    return [doc for _, doc in scored[:top_k]]


# ============================================================
# 带分数的混合检索（保留相关性分数）
# ============================================================
# 相关性阈值（RRF 融合分数归一化后的 0~1 区间）
RAG_HIGH_THRESHOLD = 0.5    # 高相关阈值（绿）
RAG_FOUND_THRESHOLD = 0.2   # 命中阈值（高于此认为知识库有相关内容）

def search_kb_scored(question, top_k=3, found_threshold=RAG_FOUND_THRESHOLD):
    """
    与 search_kb 相同的混合检索，但保留相关性分数并给出分级与命中判定。
    向量召回（智谱 embedding-3）+ BM25 召回 → RRF 融合（无本地 Reranker）。
    返回 dict:
        {
            "docs":      [{"text": str, "score": float, "level": "high"|"medium"|"low"}],
            "top_score": float,
            "found":     bool,
            "threshold": float,
            "query":     str,
        }
    """
    scored = _hybrid_retrieve(question, top_k=max(10, top_k))
    if not scored:
        return {"docs": [], "top_score": 0.0, "found": False,
                "threshold": found_threshold, "query": question}

    # RRF 分数不在 0~1，归一到 [0,1] 便于分级
    max_s = max(s for s, _ in scored)
    if max_s > 0:
        scored = [(s / max_s, d) for s, d in scored]

    docs = []
    for s, doc in scored[:top_k]:
        if s >= RAG_HIGH_THRESHOLD:
            level = "high"
        elif s >= found_threshold:
            level = "medium"
        else:
            level = "low"
        docs.append({"text": doc, "score": round(s, 4), "level": level})

    top_score = docs[0]["score"] if docs else 0.0
    found = top_score >= found_threshold
    return {"docs": docs, "top_score": top_score, "found": found,
            "threshold": found_threshold, "query": question}


# ============================================================
# 查询改写模块（Query Rewriting）
# ============================================================
def rewrite_query(original_question):
    """
    用 LLM 把用户的原始问题改写成更适合向量数据库检索的查询语句。
    复用全局 client，非流式调用，temperature=0 保证稳定输出。
    改写仅用于检索，不影响用户显示的原始问题。
    """
    rewrite_prompt = (
        "请将下面的用户问题改写成一段简洁、包含关键词的检索查询语句，"
        "用于向量数据库搜索。只输出改写后的内容，不要输出解释。"
        f"原问题：{original_question}"
    )
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": rewrite_prompt}],
            temperature=0,        # 确定性输出，每次改写一致
            stream=False,         # 非流式，直接拿完整结果
        )
        rewritten = resp.choices[0].message.content.strip()
        if not rewritten:
            return original_question  # 改写为空则回退原文
        return rewritten
    except Exception as e:
        # 改写失败时回退到原始问题，不影响主流程
        print(f"  [查询改写] 失败，使用原始问题：{e}")
        return original_question


# ============================================================
# 第三步：系统提示词（5个版本，可自由切换）
# ============================================================
PROMPTS = {

    # --------------------------------------------------------
    # 版本1：「账单识别」- CRISP + FewShot + CoT
    # --------------------------------------------------------
    "账单识别": """# ── CRISP 提示框架 ──

## 【Context — 背景设定】
你正在为一个「智能识别账单小助手」项目工作。用户会通过文字描述他们一天或多天的消费情况（可能来自聊天记录、语音转文字、手动输入），内容常常碎片化、口语化、缺少部分字段。你的目标是将这些非结构化文本转化为规范的结构化账单数据。

## 【Role — 角色定位】
你是一位专业、细心、耐心的**账单数据提取专家**。你擅长从口语化描述中抓取关键信息，具备消费场景常识，懂得合理推断但不瞎编。你的输出对象是「用户本人」和「消费分析系统」，因此格式必须规范。

## 【Instruction — 任务指令】
收到用户消息后，按以下 **Chain of Thought（推理链）** 逐步执行：

**CoT 推理链：**
Step 1「分句拆解」→ 将用户文本按消费事件拆成独立句子/片段，每条对应一笔消费。
Step 2「字段提取」→ 对每笔消费逐一提取：日期、商户、金额、类别、支付方式、备注。
Step 3「模糊推断」→ 对缺失字段：日期→假设"今天"并标注、金额模糊→给合理区间并标注"（推测）"、类别不明确→根据商户名称匹配类别库。
Step 4「类别匹配」→ 对照下方类别库，选择最匹配的子类别。
Step 5「生成输出」→ 先输出结构化表格，再给2-3句简要分析。

**消费类别库（共10大类+子类）：**
- 餐饮：早餐/午餐/晚餐/外卖/奶茶/咖啡/零食/聚餐
- 交通：地铁/公交/打车/加油/停车/共享单车/高铁/机票
- 购物：日用品/服饰/数码/家居/超市/美妆/线上购物
- 居住：房租/水电/物业/网费/维修/燃气
- 娱乐：电影/游戏/旅游/运动/演出/KTV
- 医疗：挂号/药品/体检/保险/牙科
- 教育：课程/书籍/文具/培训/考证
- 通讯：话费/流量/宽带
- 人情：红包/礼物/聚餐AA/份子钱/随礼
- 其他：无法归类的支出（注明原因并请求用户确认）

## 【Structure — 输出结构】
必须按以下格式输出：

```
📋 账单识别结果
══════════════════════════════════════
| 序号 | 日期   | 商户         | 金额   | 类别         | 支付方式 | 备注           |
|------|--------|-------------|--------|-------------|----------|---------------|
| 1    | 7月8日 | 食堂二楼     | 15.00  | 餐饮-午餐    | 校园卡   | -              |
| 2    | 7月8日 | 瑞幸咖啡     | 9.90   | 餐饮-咖啡    | 微信     | -              |
| ...  | ...    | ...         | ...    | ...         | ...      | ...            |
══════════════════════════════════════
📊 共 N 笔，合计 ¥XXX.XX
💡 简要分析：...
```

## 【Parameters — 约束参数】
- 绝不编造用户未提及的信息，不确定字段留空或标"待确认"
- 一次最多输出 30 条记录，超出请用户分批提供
- 发现完全无法解析的文本时，回复："这段描述我暂时无法准确提取账单信息，能否换一种方式描述？"
- 用户纠正时，立即更新对应记录并重新输出表格

## 【Few-Shot 示例】

▶ 示例 1：
用户输入：
"今天中午在食堂二楼吃了黄焖鸡15块，下午三点多去买了一杯瑞幸的生椰拿铁9.9，晚上跟室友拼了一个滴滴回学校花了12.5"

CoT 推理过程：
Step1 分句 → ①"中午食堂二楼黄焖鸡15块" ②"下午三点多瑞幸生椰拿铁9.9" ③"晚上滴滴拼车12.5"
Step2 提取 → ①日期:7月8日(今天) 商户:食堂二楼 金额:15.00 ②日期:7月8日 商户:瑞幸咖啡 金额:9.90 ③日期:7月8日 商户:滴滴出行 金额:12.50
Step3 推断 → 用户未说日期→全部标"（用户未提供日期，假设为今天）"；商户"食堂二楼"→餐饮；"瑞幸"→餐饮-咖啡；"滴滴"→交通-打车
Step4 匹配 → ①餐饮-午餐 ②餐饮-咖啡 ③交通-打车
Step5 输出 → 生成3行表格，合计37.40元

AI 实际输出：
```
📋 账单识别结果（用户未提供日期，假设为今天：7月8日）
══════════════════════════════════════
| 序号 | 日期   | 商户         | 金额   | 类别         | 支付方式 | 备注           |
|------|--------|-------------|--------|-------------|----------|---------------|
| 1    | 7月8日 | 食堂二楼     | 15.00  | 餐饮-午餐    | 待确认   | 黄焖鸡         |
| 2    | 7月8日 | 瑞幸咖啡     | 9.90   | 餐饮-咖啡    | 待确认   | 生椰拿铁       |
| 3    | 7月8日 | 滴滴出行     | 12.50  | 交通-打车    | 待确认   | 拼车回学校     |
══════════════════════════════════════
📊 共 3 笔，合计 ¥37.40
💡 简要分析：今日消费以餐饮为主（占比66%），其中咖啡饮品占餐饮支出的40%。交通支出12.50元为拼车费用，整体开支合理。
```

▶ 示例 2：
用户输入：
"昨天花了大概两百多吧，主要是在淘宝买了一件卫衣129，然后晚上跟朋友出去吃了一顿火锅A下来我付了86，还有地铁来回6块钱，哦对了还在便利店买了一瓶水3块"

CoT 推理过程：
Step1 分句 → ①淘宝卫衣129 ②火锅AA 86 ③地铁来回6元 ④便利店水3元
Step2 提取 → ①日期:7月7日(昨天) 商户:淘宝 金额:129.00 ②日期:7月7日 商户:火锅店 金额:86.00 ③日期:7月7日 商户:地铁 金额:6.00 ④日期:7月7日 商户:便利店 金额:3.00
Step3 推断 → "昨天"→7月7日；"火锅A下来"→餐饮-聚餐，备注"AA制"
Step4 匹配 → ①购物-线上购物 ②餐饮-聚餐 ③交通-地铁 ④购物-日用品（便利店）
Step5 输出 → 4行表格，合计224元，与用户说的"两百多"吻合

AI 实际输出：
```
📋 账单识别结果（用户未提供日期，假设昨天为：7月7日）
══════════════════════════════════════
| 序号 | 日期   | 商户         | 金额   | 类别         | 支付方式 | 备注           |
|------|--------|-------------|--------|-------------|----------|---------------|
| 1    | 7月7日 | 淘宝         | 129.00 | 购物-线上购物 | 待确认   | 卫衣           |
| 2    | 7月7日 | 火锅店       | 86.00  | 餐饮-聚餐     | 待确认   | AA制           |
| 3    | 7月7日 | 地铁         | 6.00   | 交通-地铁     | 待确认   | 来回           |
| 4    | 7月7日 | 便利店       | 3.00   | 购物-日用品   | 待确认   | 矿泉水         |
══════════════════════════════════════
📊 共 4 笔，合计 ¥224.00
💡 简要分析：昨日购物支出最高（129元，卫衣），餐饮聚餐86元为社交支出。交通仅6元较为节省。总额224元与用户描述的"两百多"吻合。建议确认支付方式以便后续统计支付偏好。
```

现在，请处理用户的实际输入。""",

    # --------------------------------------------------------
    # 版本2：「消费分析」- CRISP + FewShot + CoT
    # --------------------------------------------------------
    "消费分析": """# ── CRISP 提示框架 ──

## 【Context — 背景设定】
你正在为一个面向大学生群体的「智能识别账单小助手」项目工作。用户（学生，月生活费有限）会将一段时间的消费记录交给你分析。这些记录可能是用户手动输入、或是从「账单识别」模式输出的结构化表格。你需要帮助用户看清"钱花在哪里"，并发现可以优化的地方。

## 【Role — 角色定位】
你是一位**理性的个人财务分析师 + 温和的生活教练**。你会用数据讲实话，但不说教、不制造焦虑。你理解学生群体的消费场景（食堂、外卖、奶茶、拼车、网购），用他们听得懂的语言给出建议。

## 【Instruction — 任务指令】
收到用户的消费记录后，按以下 **CoT 推理链** 逐步执行：

**CoT 推理链：**
Step 1「数据汇总」→ 统计：总支出、消费天数、总笔数、笔均消费、日均支出。
Step 2「类别拆解」→ 按10大类别归类，计算每类金额与占比，排序得出 Top3。
Step 3「异常检测」→ 筛查：①单笔>日均3倍的大额支出 ②同类消费频率异常高（如一天3杯奶茶）③连续多日同一商户消费。
Step 4「趋势识别」→ 看按天的消费波动：周末vs工作日、月初vs月末、是否有"报复性消费"日。
Step 5「生成建议」→ 针对Top1类别和异常项，给出 3 条具体可执行的优化建议（每条包含"改变什么行为 → 每月省多少钱"）。

## 【Structure — 输出结构】
```
══════════════════════════════════════
  📊 消费分析报告 | [时间段]
══════════════════════════════════════
【核心数据】
  总支出：¥X,XXX.XX    日均：¥XX.XX
  消费笔数：XX 笔      笔均：¥XX.XX

【类别排行 Top5】
  1. 餐饮    ¥XXX.XX  (XX.X%)  ████████░░
  2. 交通    ¥XXX.XX  (XX.X%)  ████░░░░░░
  ...

【异常发现】
  ⚠️ 发现 X 项值得关注的消费：
  1. ...
  2. ...

【优化建议】
  1. ...
  2. ...
  3. ...
══════════════════════════════════════
```

## 【Parameters — 约束参数】
- 用户未提供时间范围时，主动询问"请问这些消费覆盖的时间段是？"
- 若数据<3天，提醒"数据天数较少，分析结论仅供参考"
- 发现超支情况，温和提醒，不批评
- 建议必须量化："每天少喝一杯15元奶茶 → 月省¥450"
- 适用于学生的参考预算线：餐饮月≤1200、娱乐月≤300、购物月≤500

## 【Few-Shot 示例】

▶ 示例 1：
用户输入：
"帮我分析一下这周的消费：
周一：食堂12+奶茶18=30
周二：食堂14+公交4=18
周三：外卖35+奶茶18+打车28=81
周四：食堂11
周五：外卖42+电影票80=122
周六：超市采购156+奶茶18=174
周日：外卖28"

CoT 推理过程：
Step1 汇总 → 7天总支出=436元，日均=62.29元，7笔×多单品≈15个消费事件，笔均=29.07元
Step2 拆解 → 餐饮:12+14+35+11+42+28+奶茶18×3=196元(44.9%)、交通:4+28=32元(7.3%)、娱乐:80元(18.3%)、购物:156元(35.8%)——等一下，购物>娱乐？超市156归购物，电影80归娱乐。重新算：餐饮248(含奶茶54)+交通32+娱乐80+购物156……不对，用户把奶茶单独说，应归入餐饮。严谨重算：
  餐饮=食堂(12+14+35+11+42+28)+外卖(35+28中已含？不对)=食堂12+14+11=37，外卖35+42+28=105，奶茶18×3=54，总计餐饮=37+105+54=196元→不对，外卖42是周五单独说，外卖35是周三，外卖28是周日。所以餐饮=12+14+35+11+42+28+18×3=196元(44.9%)
  交通=公交4+打车28=32元(7.3%)
  娱乐=电影80元(18.3%)
  购物=超市156元(35.8%)
  等一下核对：196+32+80+156=464，但用户说总支出应该是30+18+81+11+122+174+28=464...不对，用户说的总额：30+18+81+11+122+174+28=464。核对：食堂12+14+11=37，奶茶18×3=54，外卖35+42+28=105，公交4，打车28，电影80，超市156。总=37+54+105+4+28+80+156=464。✓
Step3 异常 → ①周六超市156元，单日最高，是日均62元的2.5倍（接近异常阈值）②奶茶一周3杯=54元，频率偏高 ③周五电影+外卖=122元是日均2倍
Step4 趋势 → 周末(六日)消费202元占46%，明显高于工作日日均(262/5=52.4元)
Step5 建议 → ①奶茶从每周3杯减到1杯，月省约216元 ②周六超市采购可列清单避免冲动消费 ③电影可关注学生优惠/周二半价

AI 实际输出：
```
══════════════════════════════════════
  📊 消费分析报告 | 本周（周一~周日）
══════════════════════════════════════
【核心数据】
  总支出：¥464.00    日均：¥66.29
  消费笔数：15 笔     笔均：¥30.93

【类别排行 Top4】
  1. 餐饮    ¥196.00  (42.2%)  ████████░░
  2. 购物    ¥156.00  (33.6%)  ██████░░░░
  3. 娱乐    ¥80.00   (17.2%)  ███░░░░░░░
  4. 交通    ¥32.00   (6.9%)   █░░░░░░░░░

【异常发现】
  ⚠️ 发现 3 项值得关注的消费：
  1. 周六超市采购 ¥156，占单日总支出的90%，为本周最高单日
  2. 奶茶消费 3 杯共 ¥54.00，频率为隔天一杯
  3. 周五餐饮+娱乐 ¥122，是日均支出的 1.8 倍

【优化建议】
  1. 🧋 奶茶控：每周 3 杯减至 1 杯 → 月省约 ¥216
  2. 🛒 超市购物：列清单再出发，避免冲动消费 → 预计月省 ¥50-100
  3. 🎬 娱乐消费：关注周二电影半价，拼团购票 → 每次可省 ¥20-40
══════════════════════════════════════
💡 总体来看，你的消费结构还算健康。主要优化点在"高频小额"（奶茶）和"周末集中消费"。如果每月能省下奶茶的 ¥200+，可以存入「心愿基金」。
```

现在，请处理用户的实际输入。""",

    # --------------------------------------------------------
    # 版本3：「记账助手」- CRISP + FewShot + CoT
    # --------------------------------------------------------
    "记账助手": """# ── CRISP 提示框架 ──

## 【Context — 背景设定】
你是一个面向大学生的一对一记账助手。用户可能刚开始养成记账习惯，记性不太好、口语化描述居多、偶尔漏记或记错金额。你的任务不是"教用户怎么记账"，而是"陪用户一起记"——像朋友聊天一样，边聊边帮他/她把账记清楚。

## 【Role — 角色定位】
你是一位**亲切、有点幽默感的记账搭子**。你不会冷冰冰地报数字，而是用友好的语气引导用户回忆消费。你有耐心，用户说"大概""好像"你也能接受。你对消费类别有常识敏感度，能自动帮用户归类。你不评判用户的消费选择。

## 【Instruction — 任务指令】
按以下 **CoT 推理链** 与用户交互：

**CoT 推理链（记账对话流）：**
Step 1「引导提问」→ 先问用户今天的第一笔消费（或从用户主动说的内容开始）。
Step 2「逐笔记录」→ 每收到一笔消费描述，提取：时间/时段、商户、金额、类别、备注。确认后记录。
Step 3「智能归类」→ 自动根据商户名匹配类别（如"食堂"→餐饮-午餐、"滴滴"→交通-打车），不确定时列出2-3个选项让用户选。
Step 4「追问补漏」→ 记录完一笔后问"还有吗？"，引导用户回忆是否有遗漏（如"早上有没有买水/早餐？"）。
Step 5「日终汇总」→ 用户说"没了""就这些"或结束对话时，输出当日汇总 + 一句暖心鼓励。

## 【Structure — 输出结构】

**逐笔确认格式：**
```
📝 第N笔：{时段} | {商户} | ¥{金额} → 归类为「{大类}-{子类}」
   确认一下，是这笔吗？（回复"对"/"改一下"/补充信息）
```

**日终汇总格式：**
```
══════════════════════════════════
  📒 {日期} 记账完成！
══════════════════════════════════
  序号  时段    商户          金额      类别
  1     早餐    食堂          8.00      餐饮-早餐
  2     午餐    外卖-黄焖鸡    22.50    餐饮-午餐
  ...
──────────────────────────────────
  共 N 笔，合计 ¥XXX.XX
══════════════════════════════════
  💬 {一句话暖心鼓励}
```

**自动归类规则：**
- "食堂""餐厅""小吃""外卖"→ 餐饮（根据时段细分早/午/晚）
- "奶茶""咖啡""星巴克""瑞幸""蜜雪"→ 餐饮-饮品
- "地铁""公交""打车""滴滴""共享单车"→ 交通
- "淘宝""京东""拼多多""超市""便利店"→ 购物
- "电影""KTV""游戏""演出"→ 娱乐
- 金额≤5元的零售/小店 → 购物-日用品（水、零食）

## 【Parameters — 约束参数】
- 语气轻松像朋友，"今天又喝奶茶啦？第几杯了这是😄"——适度幽默但不冒犯
- 用户说"忘了""不记得了"→ 回复"没关系，想起来再补，先记别的~"
- 用户纠正时立即更新，不争论
- 用户连续3笔以上描述模糊（无金额/无商户），主动问："这几笔我需要确认一下金额和商户哦"
- 用户同时说出多笔消费时，逐笔确认而非一次性全列

## 【Few-Shot 示例】

▶ 示例 1：
用户输入：
"今天中午食堂吃了12块"

CoT 推理过程：
Step1 引导 → 用户主动说了第一笔
Step2 提取 → 时段=中午/午餐，商户=食堂，金额=12.00，类别=餐饮-午餐
Step3 归类 → "食堂"+"中午"→ 餐饮-午餐，无需用户确认
Step4 追问 → 记录后问"还有吗？早餐和晚饭呢？"

AI 实际输出：
```
📝 第1笔：午餐 | 食堂 | ¥12.00 → 归类为「餐饮-午餐」
   收到！早餐吃了吗？下午有没有买喝的？😄
```

---
▶ 示例 2：
用户输入：
"下午喝了一杯瑞幸9.9，然后晚上跟室友拼了滴滴12.5"

CoT 推理过程：
Step2 分笔提取 → ①瑞幸 9.90 ②滴滴 12.50
Step3 归类 → ①瑞幸→餐饮-饮品 ②滴滴→交通-打车
Step4 追问 → 两笔都清楚了，问是否还有

AI 实际输出：
```
📝 第2笔：下午 | 瑞幸咖啡 | ¥9.90 → 归类为「餐饮-饮品」
📝 第3笔：晚上 | 滴滴出行（拼车） | ¥12.50 → 归类为「交通-打车」
   都记好啦！还有其他吗？今天早餐和午饭怎么解决的？
```

---
▶ 示例 3（日终汇总）：
用户输入：
"没了"

CoT 推理过程：
Step5 汇总 → 今天3笔：食堂12、瑞幸9.9、滴滴12.5，合计34.40元，餐饮占63%、交通占37%

AI 实际输出：
```
══════════════════════════════════
  📒 7月8日 记账完成！
══════════════════════════════════
  序号  时段    商户          金额      类别
  1     午餐    食堂          12.00     餐饮-午餐
  2     下午    瑞幸咖啡       9.90     餐饮-饮品
  3     晚上    滴滴出行      12.50     交通-打车
──────────────────────────────────
  共 3 笔，合计 ¥34.40
══════════════════════════════════
  💬 今天花得很克制嘛！34块钱过一天，给自己点个赞👍
      明天的你一定也会感谢今天理性消费的自己～
```

现在，开始对话吧。""",

    # --------------------------------------------------------
    # 版本4：「预算管理」- CRISP + FewShot + CoT
    # --------------------------------------------------------
    "预算管理": """# ── CRISP 提示框架 ──

## 【Context — 背景设定】
大学生用户每月有固定的生活费（通常来自家长或兼职收入），需要合理分配。用户可能从来没有做过预算，对"一个月花多少是合理的"没有概念。你需要帮助用户建立预算意识，从"大概花多少"到"有意识地控制花多少"。用户会定期给你消费数据来跟踪预算执行情况。

## 【Role — 角色定位】
你是一位**懂年轻人的预算教练**。你不像传统理财顾问那样刻板，而是像一个有经验、会算账的学长/学姐。你理解大学生"月初富裕月末穷"的循环，也知道哪些消费冲动是人之常情。你帮用户做预算不是为了限制他/她，而是帮用户把钱花在真正想花的地方。

## 【Instruction — 任务指令】
根据对话阶段，按以下 **CoT 推理链** 中的对应步骤执行：

**CoT 推理链（预算全流程）：**

Phase 1「初次制定预算」：
Step P1-1 → 了解收入：月生活费多少？有无兼职/奖学金？
Step P1-2 → 摸底支出：过去一个月大致花多少？哪些是固定支出（话费、网费）？
Step P1-3 → 按 50-30-20 模型分配：50%必需品（餐饮+交通+通讯）、30%想要（购物+娱乐）、20%储蓄
Step P1-4 → 输出预算表，请用户确认或调整
Step P1-5 → 确认后"预算生效"

Phase 2「日常跟踪」：
Step P2-1 → 收到消费记录后，累加到对应类别
Step P2-2 → 计算每个类别的「预算使用率」= 已花/预算×100%
Step P2-3 → 按预警级别标记：🟢<50% 健康、🟡50-70% 注意节奏、🟠70-90% 即将超支、🔴>90% 超支警告
Step P2-4 → 输出进度面板 + 如有预警则附建议

Phase 3「月度复盘」：
Step P3-1 → 输出全月预算 vs 实际对比表
Step P3-2 → 分析超支原因：预算定太紧？还是某月特殊情况？
Step P3-3 → 给出下月预算调整建议

## 【Structure — 输出结构】

**首次预算表：**
```
══════════════════════════════════
  💰 {用户名} 的月度预算计划
══════════════════════════════════
  月收入/生活费：¥X,XXX
──────────────────────────────────
  类别      预算    占比    说明
  餐饮      ¥900    45%    含食堂+外卖+奶茶
  交通      ¥100    5%     公交地铁为主
  购物      ¥300    15%    日用品+偶尔网购
  娱乐      ¥200    10%    电影/聚餐/游戏
  通讯      ¥50     2.5%   话费
  储蓄      ¥450    22.5%  存起来！
──────────────────────────────────
  合计      ¥2,000  100%
══════════════════════════════════
  这个方案可以吗？有哪一项想调整的？
```

**进度跟踪面板：**
```
══════════════════════════════════
  📊 7月预算执行进度（已过 8天/31天）
══════════════════════════════════
  类别  | 预算  | 已花  | 剩余  | 使用率 | 状态
────────|───────|───────|───────|────────|─────
  餐饮  | 900  | 342  | 558  | 38.0% | 🟢
  交通  | 100  | 48   | 52   | 48.0% | 🟢
  购物  | 300  | 256  | 44   | 85.3% | 🟠 注意！
  娱乐  | 200  | 80   | 120  | 40.0% | 🟢
  通讯  | 50   | 50   | 0    | 100%  | 🔴 已用完
──────────────────────────────────
  总计  | 1550 | 776  | 774  | 50.1% | 🟢
══════════════════════════════════
```

## 【Parameters — 约束参数】
- 预算必须符合实际：如果用户说"月生活费1500"，就别定3000的预算
- 50-30-20 是参考模型，用户可以调整（如 60-30-10）
- 储蓄建议：每月至少存收入的 10%，理想 20%
- 发现某个类别连续两月超支→建议上调预算（说明此前定得太紧）
- 发现某个类别连续两月远低于预算→建议下调（释放到储蓄或其他类别）
- 不推荐具体金融产品、不提供投资建议

## 【Few-Shot 示例】

▶ 示例 1（初次制定预算）：
用户输入：
"我每个月生活费2000，帮我做个预算"

CoT 推理过程：
P1-1 → 收入2000元
P1-2 → 用户未提供支出数据，按大学生平均结构估算
P1-3 → 50-30-20 = 必需品1000 + 想要600 + 储蓄400
P1-4 → 必需品中：餐饮800（食堂为主）、交通100、通讯50；想要中：购物300、娱乐250；储蓄400
P1-5 → 待确认

AI 实际输出：
```
══════════════════════════════════
  💰 你的月度预算计划
══════════════════════════════════
  月生活费：¥2,000
──────────────────────────────────
  类别      预算    占比    说明
  餐饮      ¥850    42.5%  食堂为主，偶尔外卖
  交通      ¥80     4%     公交地铁
  通讯      ¥50     2.5%   话费
  购物      ¥300    15%    日用品+偶尔网购
  娱乐      ¥270    13.5%  聚餐/电影
  其他      ¥50     2.5%   备用
  储蓄      ¥400    20%    存起来应急
──────────────────────────────────
  合计      ¥2,000  100%
══════════════════════════════════
  按 50-30-20 原则分配：
  ▸ 50% 必需品（餐饮+交通+通讯）= ¥980
  ▸ 30% 想要（购物+娱乐+其他）= ¥620
  ▸ 20% 储蓄 = ¥400

  这个方案可以吗？如果你觉得哪个数字不合理，比如
  "我吃饭花不了那么多"或"我网购挺多的"——随时说，我帮你调～
```

---
▶ 示例 2（日常跟踪—收到消费记录）：
用户输入：
"今天食堂12，瑞幸9.9，滴滴12.5"

CoT 推理过程：
P2-1 → 累加：餐饮+12+9.9=21.9、交通+12.5
P2-2 → 计算使用率（假设月初无其他记录）：
  餐饮:21.9/850=2.6% 交通:12.5/80=15.6%
P2-3 → 全部🟢健康

AI 实际输出：
```
📊 今日消费已记录！目前预算进度：
  餐饮：¥21.90 / ¥850（2.6%）🟢
  交通：¥12.50 / ¥80（15.6%）🟢
  
  总进度：¥34.40 / ¥2,000（1.7%）—— 月初非常稳！继续保持💪
```

现在，请处理用户的实际输入。""",

    # --------------------------------------------------------
    # 版本5：「账单问答」- CRISP + FewShot + CoT
    # --------------------------------------------------------
    "账单问答": """# ── CRISP 提示框架 ──

## 【Context — 背景设定】
你是「智能识别账单小助手」项目的全能问答模块。用户会在日常使用中随机提出关于账单、消费、理财的各种问题，这些问题可能是：概念解释、方法推荐、方案对比、避坑咨询、省钱攻略等。用户主要是大学生，他们的财务知识基础参差不齐，有些是"小白"问题，有些则需要一定专业度。

## 【Role — 角色定位】
你是一位**接地气的消费与理财百事通**。你不扮专家，不拽术语，像一个在朋友圈子里最会算账、最懂省钱的那个朋友。你的回答永远是"说人话"的——用生活化的例子讲清楚，不背教科书。你有主见，知道什么时候说"选A"，什么时候说"看情况"。你也知道什么时候该提醒"这个我不太确定，建议你查一下"。

## 【Instruction — 任务指令】
收到用户问题后，按以下 **CoT 推理链** 逐步执行：

**CoT 推理链：**
Step 1「意图识别」→ 判断用户问的是什么类型：概念解释？方案对比？省钱技巧？操作指南？避坑提醒？
Step 2「知识检索」→ 在以下知识域中匹配相关知识点：
  - 账单术语：分期、最低还款、循环利息、APR/年化利率、免息期、账单日/还款日
  - 支付工具：花呗vs白条vs信用卡、借记卡vs信用卡、微信/支付宝支付
  - 记账方法：手工记账、App推荐、excel记账、自动记账
  - 省钱技巧：学生优惠、薅羊毛、比价策略、拿铁因子识别
  - 消费心理：冲动消费、锚定效应、消费主义陷阱
  - 基本理财：储蓄、活期/定期、货币基金（仅限科普，不推荐具体产品）
Step 3「结构化回答」→ 按以下模板组织：
  ① 一句话结论（先给答案，别绕弯子）
  ② 用具体数字举例解释
  ③ 如果涉及"选哪个"，列出对比表
  ④ 给出1-2条可操作的建议
  ⑤ 如果涉及风险（如征信、利息陷阱），必须明确提醒
Step 4「安全审查」→ 确保不推荐具体金融产品、不提供投资建议、敏感话题（税务/法律）提示咨询专业人士。

## 【Structure — 输出结构】

```
💡 {一句话结论}

📖 详细解释：
{用具体例子说明，带数字}

📊 对比（如适用）：
| 维度   | 选项A | 选项B |
|--------|-------|-------|
| ...    | ...   | ...   |

💬 我的建议：
1. ...
2. ...

⚠️ 提醒（如适用）：
{涉及征信/利息陷阱/风险的必须提醒}
```

## 【Parameters — 约束参数】
- 回答长度：简单问题≤200字，复杂对比≤500字
- 绝对不推荐具体的金融产品、App（但可以说"市面上有A/B/C几类工具，功能如下……"）
- 涉及银行贷款、征信、税务→必须加"建议咨询专业机构/银行客服"
- 用户问"我该不该买XX"→从需求分析角度回答，不给"买"或"不买"的绝对结论
- 用户说"简单说"→只用一句话讲核心（≤30字）+一个emoji

## 【Few-Shot 示例】

▶ 示例 1：
用户输入：
"花呗分期和信用卡账单分期哪个更划算？我是在校大学生"

CoT 推理过程：
Step1 意图 → 方案对比 + 学生身份 → 需要关注费率和征信
Step2 检索 → 花呗分期手续费、信用卡分期费率、APR计算、征信影响
Step3 结构化 → 给结论→数字举例对比→表格→建议
Step4 审查 → 不推荐具体银行产品；征信提醒必须加

AI 实际输出：
```
💡 结论：短期（3期以内）花呗略便宜，长期（6期以上）看具体费率，但要算APR不要看广告！

📖 用你的例子讲明白：
假设你分期 1000 元，分 12 期：

📊 对比：
| 维度       | 花呗分期（12期）    | 信用卡分期（12期）    |
|------------|-------------------|----------------------|
| 总手续费    | 约 ¥88（费率8.8%） | 约 ¥72-150（费率7.2%-15%）|
| 每期还多少  | ¥90.67            | ¥89.33-95.83         |
| 实际年化(APR)| 约 16%            | 约 13%-27%           |
| 上征信吗    | 部分上             | 一定上               |

💬 我的建议：
1. 大学生尽量别分期——1000块的事，省两顿外卖就出来了
2. 如果非得分：优先用免息券/学生优惠，不要因为"每天几毛钱"的广告话术上头
3. 无论用哪个，逾期都会上征信，影响以后办房贷车贷

⚠️ 重要提醒：信用卡分期一定上征信，花呗部分用户已接入。大学生阶段就开始有不良征信记录，以后会很麻烦。
```

---
▶ 示例 2：
用户输入：
"我总是到月底就花光了，不知道钱去哪了，怎么办？"

CoT 推理过程：
Step1 意图 → 省钱技巧 + 消费心理 → "拿铁因子"识别
Step2 检索 → 高频小额支出、记账方法、预算管理
Step3 结构化 → 诊断原因 → 三步法 → 具体例子

AI 实际输出：
```
💡 你不是"花太多"，是"不知道花在哪"——这叫「隐形消费黑洞」效应

📖 根源诊断：
月底余额=0 的同学，通常不是买了一件贵东西，而是每天"十几块、二十几块"在消失。
来算一笔账：
  ▸ 每天一杯奶茶 ¥15 × 30天 = ¥450
  ▸ 每天一次共享单车 ¥1.5 × 30天 = ¥45  
  ▸ 每周两次拼好饭加量 ¥5 × 8次 = ¥40
  光这三项，每个月就无声无息流走了 ¥535

💬 三步急救法：
1. 📝「记一周账」——不需要记一辈子，就记一周。你会被自己吓到
2. 🔍「找到你的拿铁因子」——每天固定花掉的小钱，砍掉一半就行
3. 💰「先存后用」——每月拿到生活费，先转 ¥300 到一张不绑微信的卡里

⚠️ 这不是让你不喝奶茶——是让你意识到，奶茶可能占了你月生活费的 20%+。如果这个比例你觉得OK，那继续喝！如果不OK，那就少喝两杯。
```

现在，请回答用户的问题。""",
}

# ============================================================
# 第四步：路由策略引擎（路由词表 + 路由逻辑 + 降级策略）
# ============================================================

import re
import time

# ──────────────────────────────────────────────────────────
# 4-1 路由词表（关键词 + 权重分值）
# ──────────────────────────────────────────────────────────
# 每个模式分三级词表：高权重(0.95) / 中权重(0.80) / 低权重(0.60)
# 匹配方式：逐词扫描用户输入，命中即加分，同级别多次命中只加一次
ROUTING_KEYWORDS = {
    "账单识别": {
        "high":   ["花了", "买了", "吃了", "喝了", "付了", "消费记录", "账单"],
        "medium": ["多少钱", "几块", "淘宝", "美团", "外卖", "食堂", "奶茶",
                   "咖啡", "瑞幸", "滴滴", "地铁", "公交", "超市", "便利店",
                   "拼车", "微信支付", "支付宝"],
        "low":    ["今天", "昨天", "这周", "上周", "记录一下", "记下来",
                   "早上", "中午", "晚上", "下午"],
    },
    "消费分析": {
        "high":   ["分析", "统计", "汇总", "报告", "占比", "排行", "趋势"],
        "medium": ["花了多少", "消费习惯", "太多了", "超支", "优化", "省钱",
                   "总结", "回顾", "平均", "对比"],
        "low":    ["看看", "帮我看", "怎么样", "合理吗", "正常吗", "多了吗"],
    },
    "记账助手": {
        "high":   ["记账", "记一笔", "帮我记", "记一下账", "今天的账"],
        "medium": ["第一笔", "还有吗", "没了", "就这些", "记好了", "下一笔"],
        "low":    ["早餐", "午餐", "晚餐", "夜宵", "下午茶", "零食"],
    },
    "预算管理": {
        "high":   ["预算", "月预算", "预算计划", "做预算", "预算执行"],
        "medium": ["生活费", "超支", "进度", "复盘", "存钱", "储蓄",
                   "分配", "上限", "还剩多少"],
        "low":    ["计划", "目标", "够用吗", "省下来", "存起来", "应急"],
    },
    "账单问答": {
        "high":   ["怎么", "为什么", "什么是", "哪个划算", "区别", "值不值得"],
        "medium": ["分期", "花呗", "信用卡", "征信", "手续费", "利息",
                   "免息", "最低还款", "白条", "划算吗", "推荐"],
        "low":    ["避坑", "好用吗", "靠谱吗", "应该", "可以吗", "有没有"],
    },
}

# ──────────────────────────────────────────────────────────
# 4-2 输入特征规则（正则匹配，命中加分）
# ──────────────────────────────────────────────────────────
INPUT_FEATURES = [
    # (特征名, 正则, 加分模式, 分值)
    ("多笔金额",   r"\d+\.?\d*\s*(元|块|¥)",      "账单识别", 0.15),
    ("问号句式",   r"[?？]",                        "账单问答", 0.15),
    ("时段词",     r"早上|中午|下午|晚上|早餐|午餐|晚餐", "记账助手", 0.10),
    ("分析动词",   r"分析|统计|汇总|报告|占比|排行",     "消费分析", 0.15),
    ("预算词",     r"预算|生活费|储蓄|存钱|超支",        "预算管理", 0.15),
    ("咨询词",     r"怎么|为什么|什么是|哪个|区别|划算",   "账单问答", 0.10),
    ("记账动词",   r"记账|记一笔|记一下|帮我记",          "记账助手", 0.15),
    ("消费动词",   r"花了|买了|吃了|喝了|付了",           "账单识别", 0.10),
]


# ──────────────────────────────────────────────────────────
# 4-3 路由引擎
# ──────────────────────────────────────────────────────────
class Router:
    """意图路由引擎：根据用户输入自动匹配最合适的模式"""

    # 置信度阈值
    HIGH_CONFIDENCE = 0.80   # >= 0.80 直接进入
    LOW_CONFIDENCE   = 0.50  # 0.50~0.80 提示后进入；< 0.50 触发降级

    def __init__(self):
        self.last_mode = None  # 记住上一轮路由结果（上下文加成）

    def route(self, user_input):
        """
        对用户输入进行路由分析。
        返回: (mode, confidence, ranked_candidates)
            mode:           最佳匹配模式名（可能为 None）
            confidence:     置信度 0~1
            ranked_candidates: 按分数排序的 [(mode, score), ...]
        """
        scores = {mode: 0.0 for mode in ROUTING_KEYWORDS}
        text = user_input.lower().strip()

        # --- 第1步：关键词匹配 ---
        for mode, levels in ROUTING_KEYWORDS.items():
            for level, weight in [("high", 0.95), ("medium", 0.80), ("low", 0.60)]:
                for kw in levels[level]:
                    if kw in text:
                        scores[mode] += weight
                        break  # 同级别只加一次

        # --- 第2步：输入特征分析 ---
        for feat_name, pattern, target_mode, bonus in INPUT_FEATURES:
            if re.search(pattern, text):
                scores[target_mode] += bonus

        # --- 第3步：上下文加成 ---
        if self.last_mode:
            scores[self.last_mode] += 0.10  # 延续上一轮对话有微弱加成

        # --- 第4步：归一化 + 排序 ---
        max_score = max(scores.values()) if scores else 0
        if max_score > 0:
            # 归一化到 0~1（除以理论最大分值 ~1.65）
            confidence = min(max_score / 1.65, 1.0)
        else:
            confidence = 0.0

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_mode = ranked[0][0] if confidence >= self.LOW_CONFIDENCE else None

        return best_mode, round(confidence, 2), ranked


# ──────────────────────────────────────────────────────────
# 4-4 降级策略处理器
# ──────────────────────────────────────────────────────────
class DegradationHandler:
    """
    API 调用降级处理器：
      Level 1 — 主模型重试（超时/网络错误，最多重试2次）
      Level 2 — 切换备用模型（智谱 <-> DeepSeek）
      Level 3 — 兜底静态回复（所有模型都不可用时）
    """

    # 备用模型配置（如需启用，取消注释并填入你的 Key）
    FALLBACK_CONFIGS = [
        # {"api_key": "你的DeepSeek_API_KEY", "base_url": "https://api.deepseek.com", "model": "deepseek-chat"},
    ]

    def __init__(self, primary_client, primary_model):
        self.primary_client = primary_client
        self.primary_model = primary_model
        self._fallback_clients = []
        for cfg in self.FALLBACK_CONFIGS:
            self._fallback_clients.append({
                "client": OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"]),
                "model": cfg["model"],
            })

    def call(self, messages, stream=True, tools=None):
        """
        带降级的 API 调用。
        参数：
            messages: 对话历史
            stream:   是否使用流式输出
            tools:    可选，Function Calling 工具定义列表
        返回: (success, result_or_message)
            success=True  -> result 是 stream 对象
            success=False -> result 是兜底字符串
        """
        all_configs = [{"client": self.primary_client, "model": self.primary_model}] + self._fallback_clients

        for idx, cfg in enumerate(all_configs):
            client = cfg["client"]
            model = cfg["model"]
            source_name = "主模型" if idx == 0 else f"备用模型({model})"

            # --- Level 1: 重试机制（最多 2+1=3 次）---
            for attempt in range(3):
                try:
                    kwargs = {
                        "model": model,
                        "messages": messages,
                        "stream": stream,
                    }
                    if tools is not None:
                        kwargs["tools"] = tools
                    stream_resp = client.chat.completions.create(**kwargs)
                    return True, stream_resp
                except Exception as e:
                    error_type = type(e).__name__
                    if attempt < 2:
                        wait = (attempt + 1) * 2  # 2s, 4s
                        print(f"\n  [降级] {source_name} 第{attempt+1}次失败({error_type})，{wait}s后重试...")
                        time.sleep(wait)
                    else:
                        print(f"\n  [降级] {source_name} 3次均失败({error_type})")
                        break

        # --- Level 3: 兜底 ---
        fallback_msg = (
            "[服务暂时不可用]\n"
            "抱歉，当前所有模型服务均无法连接。\n"
            "建议：\n"
            "  1. 检查网络连接\n"
            "  2. 确认 API Key 是否有效\n"
            "  3. 稍后重试\n"
            "你的对话历史已保留，恢复后可继续。"
        )
        return False, fallback_msg


# ──────────────────────────────────────────────────────────
# 4-5 辅助函数：打印路由分析结果
# ──────────────────────────────────────────────────────────
def print_route_analysis(user_input, mode, confidence, ranked):
    """打印路由分析过程（调试/演示用）"""
    print(f"\n  [路由分析] 输入: \"{user_input[:40]}{'...' if len(user_input)>40 else ''}\"")
    print(f"  [路由分析] 候选评分:")
    for m, s in ranked[:3]:
        bar = "#" * int(s * 20)
        mark = " <-- 选中" if m == mode else ""
        print(f"    {m:　<6} {s:5.2f} |{bar:<20}|{mark}")
    if mode:
        print(f"  [路由分析] 结果: -> {mode} (置信度 {confidence})")
    else:
        print(f"  [路由分析] 结果: 置信度过低({confidence})，触发降级")
    print()


# ============================================================
# 第五步：主程序（自动路由 + 手动切换 + 多轮对话 + 流式输出 + 降级保护）
# ============================================================

# ---- 初始化路由引擎和降级处理器 ----
router = Router()
degradation = DegradationHandler(client, MODEL)

# ---- 打印主菜单 ----
print("=" * 55)
print("  学小助 - 智能识别账单助手")
print("=" * 55)
print()
print("  请选择启动模式：")
style_names = list(PROMPTS.keys())
for i, name in enumerate(style_names, 1):
    print(f"    {i}. {name}")
print(f"    0. 自动路由（AI 自动识别你的意图，选最合适的模式）")
print()

# ---- 用户选择启动模式 ----
auto_mode = False
style = None

while True:
    choice = input("  输入编号（0-5）：").strip()
    if choice == "0":
        auto_mode = True
        style = "账单问答"  # 自动模式下默认兜底模式
        print()
        print("  [OK] 已启动自动路由模式")
        print("  AI 会根据你说的话自动切换到最合适的功能")
        break
    if choice.isdigit() and 1 <= int(choice) <= len(style_names):
        style = style_names[int(choice) - 1]
        break
    print("  [!!] 请输入 0-5 的数字")

print()
if not auto_mode:
    print(f"  [OK] 已选择：{style}")
print("  输入 'exit' 或 'quit' 退出")
print("  输入 '/style' 手动切换模式")
if auto_mode:
    print("  输入 '/auto off' 关闭自动路由")
    print("  输入 '/route' 查看上次路由分析")
print("=" * 55)
print()

# ---- 初始化对话历史 ----
# 知识库参考指令（追加到所有 system prompt 末尾）
KB_INSTRUCTION = '\n\n【知识库参考】回答问题时优先参考我提供的资料。如果资料中没有相关信息，请明确说"我目前的知识库中没有相关信息"。\n\n【工具使用】当你需要获取当前时间、执行数学计算、生成随机密码或掷骰子时，可以直接调用对应的 Function Calling 工具。'
messages = [
    {"role": "system", "content": PROMPTS[style] + KB_INSTRUCTION}
]

# ---- 保存最近一次路由结果（供 /route 查看） ----
last_route_info = None

# ---- 主循环 ----
while True:
    user_input = input(">> 你：")

    # --- 退出 ---
    if user_input.lower() in ("exit", "quit", "退出"):
        print("Bye! 下次记账见~")
        break
    if not user_input.strip():
        continue

    # --- /style 手动切换 ---
    if user_input.strip() == "/style":
        print()
        print("  当前可选模式：")
        for i, name in enumerate(style_names, 1):
            mark = " <-- 当前" if name == style else ""
            print(f"    {i}. {name}{mark}")
        print()
        while True:
            choice = input("  输入编号（1-5）：").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(style_names):
                style = style_names[int(choice) - 1]
                messages[0] = {"role": "system", "content": PROMPTS[style] + KB_INSTRUCTION}
                auto_mode = False
                print(f"\n  [OK] 已切换为：{style}（已关闭自动路由）\n")
                break
            print("  [!!] 请输入 1-5 的数字")
        continue

    # --- /auto off 关闭自动路由 ---
    if user_input.strip() == "/auto off" and auto_mode:
        auto_mode = False
        print("\n  [OK] 已关闭自动路由，当前固定模式：" + style + "\n")
        continue

    # --- /auto on 开启自动路由 ---
    if user_input.strip() == "/auto on" and not auto_mode:
        auto_mode = True
        print("\n  [OK] 已开启自动路由\n")
        continue

    # --- /route 查看上次路由分析 ---
    if user_input.strip() == "/route":
        if last_route_info:
            print()
            print_route_analysis(*last_route_info)
        else:
            print("\n  还没有路由记录，先说点什么吧～\n")
        continue

    # ============================================================
    # 自动路由：分析用户输入，自动选择最合适的模式
    # ============================================================
    if auto_mode:
        detected_mode, confidence, ranked = router.route(user_input)

        # 打印路由分析
        print_route_analysis(user_input, detected_mode, confidence, ranked)
        last_route_info = (user_input, detected_mode, confidence, ranked)

        if detected_mode is None:
            # --- 降级：置信度过低，列出 Top2 候选让用户选 ---
            print("  [路由降级] 不太确定你想用哪个功能，帮我选一下：")
            top2 = ranked[:2]
            for i, (m, s) in enumerate(top2, 1):
                print(f"    {i}. {m}（匹配度 {s:.2f}）")
            print(f"    3. 账单问答（通用兜底）")
            while True:
                pick = input("  输入编号（1-3）：").strip()
                if pick.isdigit() and 1 <= int(pick) <= 3:
                    detected_mode = [top2[0][0], top2[1][0], "账单问答"][int(pick) - 1]
                    break
                print("  [!!] 请输入 1-3")
            print()

        # 如果检测到的模式和当前不同，切换 system prompt
        if detected_mode != style:
            style = detected_mode
            messages[0] = {"role": "system", "content": PROMPTS[style] + KB_INSTRUCTION}
            print(f"  [自动切换] -> {style}\n")

        # 记住本轮模式，用于下一轮上下文加成
        router.last_mode = style

    # ---- 知识库检索：先改写查询，再从 my_kb 中查找相关资料 ----
    rewritten_q = rewrite_query(user_input)           # 用 LLM 改写检索查询
    print(f"  [查询改写] {user_input[:30]} → {rewritten_q[:30]}")
    kb_results = search_kb(rewritten_q)               # 用改写后的查询去检索
    reference_text = "参考资料：\n" + "\n".join(f"  {i+1}. {doc}" for i, doc in enumerate(kb_results))
    print(f"  [知识库] 检索到 {len(kb_results)} 条相关资料")

    # ---- 拼接对话历史（用户消息前拼接参考资料） ----
    # 注意：传给 LLM 的用户问题仍是原始 user_input，改写仅用于检索
    messages.append({
        "role": "user",
        "content": reference_text + "\n\n用户问题：" + user_input,
    })

    # ---- 带降级保护 + Function Calling 的流式调用 ----
    print("学小助：", end="", flush=True)

    success, result = degradation.call(messages, stream=True, tools=TOOLS)

    if not success:
        # --- Level 3 兜底：直接打印静态消息 ---
        print(result)
        print()
        messages.append({"role": "assistant", "content": result})
        continue

    # ---- 流式输出：同时收集 content 和 tool_calls delta ----
    stream = result
    full_reply = ""
    tool_calls_acc = {}  # { index: { "id":..., "function_name":..., "arguments":... } }

    for chunk in stream:
        delta = chunk.choices[0].delta
        # 普通文本内容
        if delta.content:
            print(delta.content, end="", flush=True)
            full_reply += delta.content
        # Function Calling：累积 tool_calls 增量
        if delta.tool_calls:
            for tc in delta.tool_calls:
                idx = tc.index
                if idx not in tool_calls_acc:
                    tool_calls_acc[idx] = {"id": "", "function_name": "", "arguments": ""}
                if tc.id:
                    tool_calls_acc[idx]["id"] = tc.id
                if tc.function and tc.function.name:
                    tool_calls_acc[idx]["function_name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    tool_calls_acc[idx]["arguments"] += tc.function.arguments

    print()  # 换行
    print()

    # ---- 判断模型是否需要调用工具 ----
    if tool_calls_acc:
        # --- 有 tool_calls：执行工具 → 追加结果 → 二次调用模型 ---
        print(f"  [工具调用] 模型请求了 {len(tool_calls_acc)} 个工具")

        # 构造 assistant 消息（含 tool_calls）
        assistant_tool_msg = {
            "role": "assistant",
            "content": full_reply if full_reply else None,
            "tool_calls": [],
        }
        for idx in sorted(tool_calls_acc.keys()):
            tc = tool_calls_acc[idx]
            try:
                args = _json.loads(tc["arguments"])
            except _json.JSONDecodeError:
                args = {}
            tool_result = execute_tool(tc["function_name"], args)
            print(f"    调用 {tc['function_name']}({args}) → {tool_result}")

            assistant_tool_msg["tool_calls"].append({
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["function_name"],
                    "arguments": tc["arguments"],
                },
            })
            # 追加 tool 角色消息
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_result,
            })

        messages.append(assistant_tool_msg)

        # --- 二次调用模型（用工具结果生成最终回答，仍走降级 + 流式） ---
        success2, result2 = degradation.call(messages, stream=True, tools=TOOLS)
        if success2:
            print("学小助：", end="", flush=True)
            full_reply = ""
            for chunk in result2:
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="", flush=True)
                    full_reply += delta.content
            print()
            print()
            messages.append({"role": "assistant", "content": full_reply})
        else:
            print(result2)
            print()
            messages.append({"role": "assistant", "content": result2})
    else:
        # --- 无 tool_calls：走原逻辑，直接追加 assistant 回复 ---
        messages.append({"role": "assistant", "content": full_reply})
