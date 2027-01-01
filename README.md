# 通用智能体（平时作业 40%）· Qwen 手写主循环

禁用 LangChain / Dify 等任何框架，直接调用通义千问（DashScope OpenAI 兼容接口）构建 Agent 主循环。

## 快速开始

```bash
# 1. 安装依赖（本机已装好，可跳过）
pip install -r requirements.txt

# 2. 复制配置并填入阿里云百炼 API Key（可选；不填则进入演示模式）
cp .env.example .env
# 编辑 .env 设置 DASHSCOPE_API_KEY=sk-xxx

# 3. 启动 Web 服务
python run.py
# 浏览器打开 http://127.0.0.1:8000

# 4. 四大能力端到端自测（无需 Key）
python demo_test.py
```

## Streamlit 双应用（可直接部署）

```bash
streamlit run app_general.py  --server.port 8501 --server.headless true
streamlit run app_robotics.py --server.port 8502 --server.headless true
```

- `app_general.py`：通用智能体；`app_robotics.py`：RAG-6DPose 复现评测助手。两者复用同一套 `core/` 内核，不改动登录、HSTS、图片鉴权等既有功能。
- 语音开关相互独立：`ALLOW_ASR`（通用）/ `ALLOW_ROBOTICS_ASR`（科研助手），默认启用（留空即为 `1`），设为 `0` 可作运维级紧急熔断。
- 两页面底部聊天输入栏集成「附件 / 麦克风 / 发送」（Streamlit 原生 16kHz 录音）：录音结束或上传音频文件后自动经 `app_voice.py` 校验并调用 `qwen-audio-3.1-asr-flash`，转写文本与手动输入走完全相同的智能体主循环；失败时明确报错且不提交。
- 科研助手评测结果统一带 `sample_demo` / `data_label` 标注，为示例数据全量推理的功能演示，不是真实 T-LESS 复现或 BOP 评测结果。
- **Streamlit Cloud Secrets**：两个应用在导入 `config.py` 前把 Secrets 白名单键注入 `os.environ`（键名见 `.env.example`），只需在 Cloud → App settings → Secrets 填写 `DASHSCOPE_API_KEY` 即可进入真实模式；应用代码与日志均不输出密钥值。语音默认启用，公开访问时请留意百炼语音额度与账单；如需临时停用，可在 Secrets 将 `ALLOW_ASR` / `ALLOW_ROBOTICS_ASR` 设为 `0`。
- 图表显示：从最终答复与工具调用轨迹共同提取图片文件名（经 `core/guard.py` 白名单校验），修复真实模式下模型不复述 URL 导致图表不显示的问题；`matplotlib` 绘图加锁并使用唯一文件名防并发覆盖。

> **双模式说明**：未配置 `DASHSCOPE_API_KEY` 时为「离线演示模式」，走完全相同的手写主循环与 Function Calling 协议，由本地规则驱动，便于离线验证能力链路；填入 Key 后自动切换为通义千问真实推理（联网搜索、图像理解、ASR 转写）。主模型 `qwen3.8-flash`，语音识别 `qwen-audio-3.1-asr-flash`（需 `ALLOW_ASR=1`）。上下文检索**仅 Grep 关键词匹配 + 上下文压缩**，不调用 Embedding、不实现向量 RAG。

## 架构与代码对应

| 模块 | 文件 | 作用 |
|---|---|---|
| 手写主循环 | `core/loop.py` | `while` 循环、tool_calls 分发、多轮回填、终止判断 |
| Qwen 客户端 | `core/qwen_client.py` | 直连 DashScope HTTP：`chat/completions`（含 `enable_search`）、图像理解复用主脑 `qwen3.8-flash`、`qwen-audio-3.1-asr-flash`（需 `ALLOW_ASR=1`）；含费用白名单守卫与欠费/限流自动降级 |
| 工具注册表 | `core/tool_registry.py` | 手写 JSON Schema + 本地函数异步分发 |
| 上下文工程 | `core/context.py` | Grep 关键词检索 + 上下文压缩（不调用 Embedding / 无向量 RAG） |
| 子智能体调度 | `core/subagent.py` | 任务拆解 + 独立上下文 + `asyncio.gather` 并发 + 汇总 |
| 内置工具 | `tools/builtin.py` | Python 沙箱、数值/符号计算、联网搜索 |
| 多模态工具 | `tools/multimodal.py` | 图像/语音/办公文件解析、matplotlib 图表生成 |
| Web 服务 | `apps/server.py` + `apps/index.html` | 聊天、附件上传、「🎤 直接说话」（浏览器 `getUserMedia` 实时录音→16kHz WAV→`/api/asr`）与「上传音频文件」双入口、`<audio>` 回放、识别文字回填对话框可继续提问、工具轨迹、图表展示 |

## 四大能力验证用例

- 多模态：`画一张正弦曲线图`；上传图片/语音/PDF/Word/Excel/PPT
- 工具调用：`计算 1 到 100 的和`、`运行 python 代码输出斐波那契数列`、`搜索最新模型`
- 子智能体：`并发拆解一个 6D 位姿估计调研任务`
- 上下文工程：`检索知识库中关于上下文压缩的资料`；长对话自动触发压缩

## 知识库

- `knowledge/general/demo_kb.txt`：通用智能体示例文档
- `knowledge/robotics/RAG-6DPose_论文翻译.txt`、`knowledge/robotics/复现进展.txt`：已脱敏（不含汇报人姓名），供期末科研智能体 Grep 检索

## 费用白名单（安全约定）

真实调用仅允许 `qwen3.8-flash`（主脑 + 图像理解）与已授权的 `qwen-audio-3.1-asr-flash`（`ALLOW_ASR=1`）；
其余模型一律由 `_assert_allowed()` 拒绝，检索默认纯 Grep（`ALLOW_EMBED=0`）。未经授权绝不会发起额外模型调用。

---

# 期末科研智能体（60%）· RAG-6DPose 复现评测助手

**一套内核、可插拔课题适配层**：`core/` 一行未改，只替换 System Prompt、工具集、知识库根目录。

```bash
python run_robotics.py
# 浏览器打开 http://127.0.0.1:8001
```

| 文件 | 作用 |
|---|---|
| `apps/robotics_agent.py` | 课题适配层：System Prompt + `build_robotics_registry` + 离线课题意图路由 |
| `apps/robotics_server.py` + `apps/robotics.html` | Web 服务与界面（三项评测快捷卡、一键并发评测） |
| `tools/robotics.py` | 7 个专用 Function Call |

**对应 PPT 第 7 页三项未完成评测的专用工具**：

| 工具 | 作用 |
|---|---|
| `parse_gt_and_pred` | 解析 `scene_gt.json` 与推理输出，按 (scene, obj, 实例) 对齐真值与 `poses[0]`/`poses[1]` |
| `pose_error_stats` | ① 平移误差(mm)/旋转误差(°) 均值/中位数/分位数 + 分布图 |
| `compare_poses` | ② 初始 `poses[0]` vs 精修 `poses[1]` 误差分布与改善率 + 箱线图 |
| `bop_evaluate` | ③ ADD/ADD-S、误差阈值召回率、平均召回率 AR + SurfEmb 基线对照 + 柱状图 |
| `paper_rag` | Grep 检索论文翻译与复现进展 PPT（零额外费用） |
| `codegen_eval` | 生成对接 `bop_toolkit` 的 T-LESS 正式评测脚本 |
| `generate_sample_data` | 生成 BOP 结构样例数据（seed=42），无真实结果时自动演示 |

**接入你的真实结果**：把 `scene_gt.json` 与推理输出 json 放到 `data/tless/`，或在工具参数 `gt_path`/`pred_path` 传绝对路径。结果会标注 `data_source: real_data` 或 `sample_demo`，杜绝把样例冒充实测。

**一键并发评测**：`POST /api/eval/pipeline` 用 `asyncio.gather` 并发跑三项评测并汇总；或在界面点「⚡ 一键并发三项评测」。
