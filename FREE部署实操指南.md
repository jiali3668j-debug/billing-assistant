# 账单小助手 · Render Free 部署实操指南（最终版）

> **目标**：用 Render **Free（免费、无需信用卡）** 部署，得到一个**前端 + 后端真实连通**的 AI 应用。
> **本指南只有一条路，没有选项。按顺序做完即可。**

> **⚠️ 本版最新优化（解决一直 FAILED 的真正原因）**：之前部署失败**不是文件太大**，而是 Render Free 只有 512MB 内存。原方案的**致命冗余**是：启动时加载了本地 `BGE` 嵌入模型（`sentence_transformers` + `torch`，约 400~500MB 内存）——但 ChromaDB 向量库早已被禁用、知识库又是空的，所以这个巨大的模型**被加载却从没被用过**，直接把内存撑爆（OOM）。
> 本版的核心改动：**嵌入方案换成「智谱 embedding-3」云端 API**（你本来就在用智谱 GLM-4，同一个 Key 即可，零本地模型、零 torch）。这样 `api_server` 单进程常驻约 **150~250MB**，稳稳落在 512MB 内。
> 具体砍掉的冗余：
> 1. **移除本地 BGE 嵌入模型 / torch / sentence-transformers / huggingface_hub / chromadb**（省 ~500MB 内存，这是主要的 OOM 元凶）
> 2. **移除 CrewAI 依赖**（从 requirements 删除；多智能体代码保留但默认不装不跑，因 Free 装不下其运行时）
> 3. **保留你原本的混合检索流程**：向量语义召回 + BM25 关键词召回 + RRF 融合，只是向量现在来自智谱 embedding-3

---

## 前置条件（你已完成 ✅）

- [x] GitHub 账号已注册
- [x] Render 账号已注册（GitHub 登录即可）
- [x] GitHub 仓库 `jiali3668j-debug/billing-assistant` 已建好，且包含 `app/` 文件夹

---

## 第 1 步：下载 Free 优化版部署包

文件位置：
```
C:\Users\JIA LI\WorkBuddy\2026-07-23-10-29-37\billing-assistant-free.zip
```

解压到任意空文件夹，比如 `C:\Users\JIA LI\billing-free`

解压后确认有这些内容：
```
billing-free/
├── Dockerfile          ← Free 优化版（无 torch / 无本地模型 / 无 chromadb）
├── requirements.txt    ← 已移除 torch / sentence-transformers / chromadb / crewai
├── render.yaml         ← plan: free
├── docker-entrypoint.sh← crewai 默认关闭
├── .dockerignore
└── app/
    ├── api_server.py
    ├── crewai_service.py   ← 多智能体代码保留，但默认不安装不启动
    ├── crewai_runner.py
    ├── ai-billing-assistant.html   ← 前端页面
    └── 2325101050 陈映杏 智能账单识别助手自动路由.py  ← 嵌入改用智谱 embedding-3（云端 API）
```

### 和之前版本的关键区别

| | 之前的版本 | 这个 Free 版 |
|---|---|---|
| 嵌入模型 | 本地 BGE（sentence_transformers + torch，~400~500MB） | **智谱 embedding-3 云端 API（0 本地内存）** |
| torch / sentence-transformers | 安装并加载 | **完全移除** |
| ChromaDB | 禁用（空库） | **彻底移除（纯内存向量库）** |
| CrewAI 多智能体 | 装但不启动 | **从依赖移除（代码保留，默认不跑）** |
| 单进程常驻内存 | 远超 512MB → OOM | **约 150~250MB，稳稳 Free 内** |
| Render 计划 | starter ($7/月) | **free（免费）** |

---

## 第 2 步：用 Git 把文件推到 GitHub（必须用 git，不能用网页上传）

### 2a. 打开 Git Bash

在 Windows 开始菜单搜索 **Git Bash**，打开它。

### 2b. 逐行粘贴以下命令（每次粘贴一行，等它跑完再贴下一行）

```bash
cd "C:/Users/JIA LI/billing-free"
```

```bash
git init
```

```bash
git add .
```

```bash
git commit -m "billing assistant free deploy"
```

```bash
git branch -M main
```

```bash
git remote add origin https://github.com/jiali3668j-debug/billing-assistant.git
```

```bash
git push -u origin main --force
```

> ⚠️ 最后一条用了 `--force`，会**覆盖**你 GitHub 仓库里现有的所有文件。这是故意的——你要用新版本替换旧版本。

### 2c. 如果弹出登录框

输入你的 GitHub 用户名和密码（或 Personal Access Token）。如果没有 Token：
1. 打开 https://github.com/settings/tokens → Generate new token (classic)
2. 勾选 `repo` 权限 → 生成
3. 复制 Token 粘贴到密码框

### 2d. 验证推送成功

打开浏览器访问：
```
https://github.com/jiali3668j-debug/billing-assistant
```

你应该能看到：
- 根目录有 `Dockerfile`、`requirements.txt`、`render.yaml`
- 有一个 **`app/` 文件夹**，点进去能看到 `api_server.py` 等
- 最新的 commit 信息是 `billing assistant free deploy`

✅ 看到这些 → 进入第 3 步。

---

## 第 3 步：在 Render 创建服务

### 3a. 打开 Render 控制台

访问 https://dashboard.render.com

### 3b. 如果已有旧的 billing-assistant 服务

先删掉旧的（避免冲突）：
1. 点进旧服务 → Settings（底部）→ Delete Service
2. 确认删除

### 3c. 新建 Blueprint 服务

1. 点击 **New +** → 选择 **Blueprint**
2. 点击 **Connect a repository**
3. 选择 `jiali3668j-debug / billing-assistant`
4. 点 **Connect**

Render 会**自动读取** `render.yaml` 里的配置，你应该看到：
- Runtime: **Docker**
- Plan: **Free** （自动从 render.yaml 读取）
- Health Check Path: `/api/health`

### 3d. 配置环境变量（最关键！）

在 Environment Variables 区域：

| KEY | VALUE | 说明 |
|---|---|---|
| `ZHIPU_API_KEY` | `你的智谱 / DeepSeek Key` | **必填！** 聊天模型用。填智谱 Key 用 glm-4-flash；填 DeepSeek Key 需再设下面两行 |
| `ZHIPU_BASE_URL` | `https://api.deepseek.com` | 仅当上面填的是 DeepSeek Key 才需要 |
| `ZHIPU_MODEL` | `deepseek-chat` | 仅当上面填的是 DeepSeek Key 才需要 |
| `ZHIPU_EMBED_KEY` | `你的智谱 API Key` | **可选**。嵌入（embedding-3）默认用代码内置的智谱 Key；想用自己的智谱 Key 就填这行 |

> **关于嵌入（embedding-3）的关键说明**：
> - 知识库检索的向量化走的是「智谱 embedding-3」**云端 API**，和聊天模型是**两套独立客户端**。
> - 嵌入客户端默认复用代码里**内置的智谱 Key**，所以——
>   - 即使聊天填的是 **DeepSeek Key**，知识库向量化也**不会失败**（嵌入走内置智谱 Key）。
>   - 想用自己的智谱额度，设 `ZHIPU_EMBED_KEY` 即可覆盖内置 Key。
> - 万一嵌入真的失败（网络/Key 问题），RAG 会自动降级为「仅 LLM 兜底」，聊天主流程不受影响。

### 3e. 点击 Create

点 **Create** 或 **Deploy** 按钮。

---

## 第 4 步：等待构建完成

构建过程大约需要 **3–8 分钟**（不再下载任何本地模型，依赖也大幅减少）。

在 Render 控制台你会看到：
1. **Build in progress** — 正在构建 Docker 镜像
2. 中间会显示日志（安装依赖等，无需下载 BGE 模型）
3. 构建完成后自动启动服务

### 可能看到的日志信息（正常）

```
[知识库] 正在用智谱 embedding-3 向量化默认语料 ...
[知识库] 向量化完成，共 18 条文档
[知识库] BM25 索引构建完成，共 18 条文档
```

看到这几行说明 embedding-3 调用成功、RAG 已可用。
如果 embedding 那行报网络/Key 错误也没关系——会自动降级为「仅 LLM」，聊天照常工作。

---

## 第 5 步：验证部署成功

### 5a. 检查服务状态

Render 页面状态应该变成绿色 ✓，显示 **Live**。

你的应用地址是：
```
https://billing-assistant-xxxx.onrender.com
```
（具体地址以 Render 分配的为准）

### 5b. 验证后端连通

打开浏览器访问：
```
https://billing-assistant-xxxx.onrender.com/api/health
```

应该返回类似：
```json
{"status":"ok","mode":"real",...}
```

看到 `status: ok` → ✅ 后端已连通。

### 5c. 打开前端页面

直接访问根地址：
```
https://billing-assistant-xxxx.onrender.com
```

这就是你的 AI 账单助手前端页面。

### 5d. 测试聊天功能

在前端页面的聊天框输入一个问题测试，比如：
- "6个人聚餐花了388元，AA每人多少？"
- "什么是RAG？"
- "帮我识别这张账单"

如果返回的是**真实的 AI 生成的回答**（不是固定套话）→ ✅ **前后端全部连通！**

---

## 第 6 步：如果遇到问题

### 问题 1：构建失败（红色 Failed）

点击失败的 deploy 日志，截图发给我。常见原因：
- `COPY app/ /app/` 找不到 app/ → GitHub 里没有 app/ 文件夹（说明 git push 没成功）

### 问题 2：构建成功但服务崩溃（反复重启）

打开 Logs 标签查看错误信息。如果看到 `Killed` 或 `OOM`（内存不足）：
- 本版已彻底移除 torch / 本地模型 / chromadb，正常情况下不会超 512MB
- 若仍 OOM，最可能是 `ENABLE_CREWAI` 被误设为 `true`（会拉起重型进程）。确认环境变量 `ENABLE_CREWAI=false`
- 另一可能是 `ZHIPU_API_KEY` 缺失导致启动时反复重试——确保已正确填写智谱 Key

### 问题 3：/api/health 返回但聊天没反应

检查环境变量：
- `ZHIPU_API_KEY` 是否填写正确？
- 如果用 DeepSeek，是否同时填了 `ZHIPU_BASE_URL` 和 `ZHIPU_MODEL`？

### 问题 4：Free 版休眠

正常现象！Free 版 **15 分钟没人访问会自动休眠**，下次打开需要等 **30–60 秒冷启动**。
- 演示前自己先打开一次预热
- 这是 Free 的限制，不是 bug

---

## 最终成果确认清单

- [ ] GitHub 仓库显示最新 commit `billing assistant free deploy`
- [ ] Render 服务状态为 **Live**（绿色 ✓）
- [ ] `/api/health` 返回 `{"status":"ok"}`
- [ ] 前端页面能打开并显示聊天界面
- [ ] 聊天输入问题后返回**真实 AI 回答**

全部打勾 → 🎉 **恭喜！你的账单 AI 助手已经上线了！**
