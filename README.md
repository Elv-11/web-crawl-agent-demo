# web-crawl-agent-demo

面向单一专题（如某起热点事件）的**数据采集 → 质量过滤 → 事件表 → 事件关系图谱 → 单页 Demo** 流水线。

输入一句专题描述或一组关键词 + UTC 时间窗，系统会：

1. 从新闻（澎湃 / Google News / Guardian）和社交平台（Bluesky / 微博 / 澎湃评论）增量采集并落库到 SQLite；
2. 用规则给内容打质量分，只丢掉垃圾（空、纯链接、复读、机器人模板、完全离题等），原始数据一行不改；
3. 用 LLM map-reduce 从全语料抽取「事件表」，并支持多轮自主扩展搜索词；
4. 用「规则 + LLM」判定事件之间的关系（传导 / 递进 / 并行 / 对撞），每条边都附原文佐证句；
5. 进一步聚合出议题、实体、社媒情感与立场，生成可离线打开的事件图谱页和议题时间线页。

> 说明：仓库中内置的专题预设（`jensen` / `huawei`）仅用于方法演示与联调，不构成对任何真实人物或事件的陈述或结论。
> 采集与 LLM 调用都是可选的：没有配置模型时，采集、质检、标注导出等确定性部分仍可运行。

---

## 核心特点

- **原始数据与解释层分离**：SQLite 只存原始新闻 / 帖子 / 互动；事件表、图谱、议题、情感都是分析产物，可重算。
- **只丢垃圾的过滤**：`rules-v2` 只判「有没有下游价值」，保留观点和情绪；分数写入 `quality_scores`，按版本号区分，读取时生效。
- **证据可追溯**：图谱节点和边的佐证句必须逐字出现在原文里；LLM 挑的句子若在原文中找不到会被丢弃。
- **无佐证不建边**：两个事件必须在同一篇文档中共现且有支撑句，才会进入关系判定。
- **方向由证据决定**：判不出方向就建无向边，不按时间先后硬排。
- **LLM 只做语义判断**：所有数量、时间、原文来自数据库，不由模型生成。
- **可续跑**：事件抽取有文档级缓存，多轮扩展按阶段保存状态；评测支持确定性回放。

---

## 架构与数据流

```text
                        ┌──────────────────────────────┐
 关键词 / 专题描述 ───▶ │ ingest / expand（采集）       │
                        └──────────────┬───────────────┘
                                       ▼
                        ┌──────────────────────────────┐
                        │ storage（SQLite 7 张表）      │
                        └──────────────┬───────────────┘
                                       ▼
                        ┌──────────────────────────────┐
                        │ quality（rules-v2 垃圾过滤）  │
                        └──────────────┬───────────────┘
                                       ▼
                        ┌──────────────────────────────┐
                        │ events（LLM 事件表）          │
                        └──────────────┬───────────────┘
                                       ▼
        ┌──────────────┬───────────────┼───────────────┬──────────────┐
        ▼              ▼               ▼               ▼              ▼
  chain（图谱）   topics（议题）  entities（实体） sentiment（情感） sufficiency（够不够）
        └──────────────┴───────────────┬───────────────┴──────────────┘
                                       ▼
                        ┌──────────────────────────────┐
                        │ demo.py / page.py（单页HTML） │
                        └──────────────────────────────┘
```

另有一条独立的 A/B/C 采集评测支线：`benchmark.py` + `benchmark_io.py` + `benchmark_eval.py`。

---

## 目录结构

```text
crawl_demo/
├── storage.py           数据底座：CorpusStore，7 表 + 去重 + 迁移
├── ingest.py            批量增量采集入口（新闻 + 澎湃评论 + 社媒主帖）
├── news_search_mcp.py   新闻搜索 MCP（澎湃全文 / Google News 摘要 / Guardian 全文）
├── social_mcp.py        社交采集 MCP（Bluesky / 微博 / 澎湃评论）
├── weibo_search.py      微博历史窗口切分、网页与 AJAX 检索
├── interactions.py      互动采集：挑帖 + 自适应翻页 + 停止判据 + 报告
├── expand.py            全自动多轮查询扩展（plan → collect → score → discover → merge → gate）
├── backfill.py          回补微博长文、Bluesky 引用/卡片文本
├── quality.py           质量过滤 rules-v2 → quality_scores
├── events.py            LLM map-reduce 事件表（含扩展库事件并表）
├── transmission.py      图谱输出数据结构（Pydantic）
├── chain.py             事件关系图谱：规则 + LLM 判四类关系
├── topics.py            议题层：事件聚合 + 分级 + 议题演化主干链
├── entities.py          实体抽取（人物 / 机构 / 政策文件 / 产品技术）
├── sentiment.py         社媒情感 + 立场（分层抽样 + LLM）
├── sufficiency.py       随机子集实验（饱和 / Chao2 / top-K / 链稳定性）+ SVG
├── labeling.py          质量过滤人工标注：分层样本导出 + 误杀/漏网率计算
├── coverage.py          旧覆盖指标（部分保留：每日 CV 等描述性指标）
├── demo.py              组装 demo 数据（JSON）
├── page.py              渲染单页 HTML（内联 SVG/JS，无外部请求）
├── issue_case.py         议题传导链、事件时间线和主帖增长标注
├── issue_case.html       议题页模板（不含采集数据）
├── issue_review.py       案例可选的立场复核与桥接帖判读
├── benchmark.py         A/B/C 三臂采集实验编排
├── benchmark_io.py      请求预算 Ledger 与请求记账
├── benchmark_eval.py    参照构建、盲审、覆盖/准确性打分与回放
├── harness.py           早期 Agent 调度骨架（未接线）
├── evidence.py          早期 claim 分类 / 证据模型（仅 EvidenceQuote 在用）
├── clustering.py        早期转载聚类（已由 storage 取代）
├── report.py           早期 TopicReport 组装（已废弃）
└── topic.py            早期契约模型（部分废弃）
tests/                   单元测试（unittest）
```

---

## 模块与主要接口

### 采集层

| 模块 | 职责 | 主要接口 / 命令 |
|---|---|---|
| `storage.py` | SQLite 存储、去重、转载标记、迁移 | `CorpusStore`：`upsert_news` / `upsert_social_posts` / `upsert_interactions` / `upsert_quality_scores` / `log_run` / `stats` / `export_jsonl` |
| `news_search_mcp.py` | 新闻搜索（MCP 工具） | `collect_topic_news(task_id, queries, start, end, max_articles, sources, allowed_domains, fetch_full_text)` |
| `social_mcp.py` | 社媒与互动采集（MCP 工具） | `collect_social_posts` / `collect_post_interactions` / `build_social_timeline` |
| `ingest.py` | 一次采集的完整落库 | `ingest_topic(...)`；CLI：`python -m crawl_demo.ingest --preset jensen` |
| `interactions.py` | 按质量/热度挑帖，自适应翻页采互动 | CLI：`python -m crawl_demo.interactions --platform bluesky` |
| `expand.py` | 多轮自主扩展 | `Expander`；CLI：`python -m crawl_demo.expand --topic ... --description ... --start ... --end ...` |
| `backfill.py` | 补全长文 / 引用文本 | CLI：`python -m crawl_demo.backfill --platform bluesky` |

### 分析层

| 模块 | 职责 | 主要接口 / 命令 |
|---|---|---|
| `quality.py` | 垃圾过滤 + 相关度打分 | `score_topic` / `TopicMatcher` / `dropped_ids`；CLI：`python -m crawl_demo.quality` |
| `events.py` | 事件表 map-reduce | `extract` / `canonicalize` / `build_catalog` / `merge_expanded_catalog`；CLI：`python -m crawl_demo.events` |
| `transmission.py` | 图谱数据结构 | `TransmissionChain` / `TransmissionNode` / `TransmissionEdge` / `TimelineBucket` / `ChainCoverage` |
| `chain.py` | 事件关系图谱 | `build_chain` / `build_nodes` / `candidate_pairs` / `rule_relation` / `llm_relations` / `merge_edges`；CLI：`python -m crawl_demo.chain` |
| `topics.py` | 议题聚合与分级 | `propose` / `assign` / `split` / `build` / `topic_edges` / `topic_flow`；CLI：`python -m crawl_demo.topics` |
| `entities.py` | 实体抽取与别名合并 | `extract` / `merge` / `remap` / `build`；CLI：`python -m crawl_demo.entities`（`--merge-only` 离线重算） |
| `sentiment.py` | 社媒情感 + 立场 | `sample` / `label` / `aggregate` / `run`；CLI：`python -m crawl_demo.sentiment` |
| `sufficiency.py` | 采集充分性实验 | `rarefaction` / `chao2` / `topk_stability` / `chain_stability`；CLI：`python -m crawl_demo.sufficiency` |
| `labeling.py` | 质量过滤人工评测 | CLI：`python -m crawl_demo.labeling export` / `score` |
| `coverage.py` | 旧覆盖指标 | `coverage_report`；CLI：`python -m crawl_demo.coverage` |

### 展示与评测层

| 模块 | 职责 | 主要接口 / 命令 |
|---|---|---|
| `demo.py` | 汇总事件 / 图谱 / 议题 / 实体 / 情感 / 热度 | `build(...)`；CLI：`python -m crawl_demo.demo` |
| `page.py` | 渲染单页 HTML | `render(data)`；CLI：`python -m crawl_demo.page` |
| `benchmark.py` | A/B/C 三组采集实验 | CLI：`budget-template` / `collect` / `evaluate` / `replay` |
| `benchmark_io.py` | 预算账本与请求记录 | `Ledger` / `client` / `observe` / `record_llm` |
| `benchmark_eval.py` | 参照、盲审、覆盖与准确性 | `evaluate` / `replay` / `summarize_scores` |

### 遗留 / 未接线

- `harness.py`：早期调度骨架（`ToolRegistry` / `AgentLoop` / `Budget`），模型决策循环未实现。
- `evidence.py`：早期证据抽取，目前只有 `EvidenceQuote` 被图谱结构复用。
- `clustering.py`、`report.py`、`topic.py`：早期单次专题方案的残留，可忽略。

---

## 数据模型（SQLite）

数据库默认位于 `data/corpus.db`（已在 `.gitignore` 中，不随仓库分发）。

| 表 | 作用 | 唯一键 / 说明 |
|---|---|---|
| `crawl_runs` | 采集审计（也是澎湃评论「是否抓过」的判重依据） | 自增 id |
| `news_articles` | 新闻（标题、正文、来源、时间、互动数、转载标记） | `article_url_norm` |
| `social_posts` | 社媒主帖（含 `full_text` 长文、`embed_text` 引用/卡片内容） | `UNIQUE(platform, post_id)` |
| `interactions` | 评论 / 引用转发 / 转发者 | `UNIQUE(platform, interaction_type, interaction_id)` |
| `quality_scores` | 质量分 `info_score` / `rel_score` / `label` / `reasons` | `UNIQUE(target_table, target_id, scorer_version)` |
| `event_mentions` | 事件抽取缓存（文档 → 原始事件名） | 增量抽取用 |
| `event_docs_done` | 已完成事件抽取的文档 | `PRIMARY KEY(topic, extractor_version, doc_ref)` |

关键字段说明：

- `news_articles.content_scope`：`full_text`（澎湃 / Guardian）或 `snippet`（Google News 等）；只有全文源和社媒能出佐证句。
- `news_articles.comment_count`：澎湃的互动总数（点赞 + 评论 + 分享），仅用于排序。
- `news_articles.reprint_of`：同正文不同 URL 的转载行，保留并指向原文。
- `social_posts.round_no` / `matched_query`：第几轮、由哪个搜索词采到。
- `interactions.depth`：`1` 直接评论，`2` 楼中楼回复。

---

## 快速开始

需要 Python 3.11+，推荐使用 [uv](https://github.com/astral-sh/uv)。

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -e .
```

依赖：`mcp`、`httpx`、`python-dotenv`、`pydantic`。

### 配置

复制环境变量模板并填写：

```bash
cp .env.example .env
cp .env.social.example .env.social
```

`.env` 主要变量：

| 变量 | 说明 |
|---|---|
| `LLM_BASE_URL` | OpenAI 兼容的 Chat Completions 地址，如 `https://api.openai.com/v1` |
| `LLM_API_KEY` | LLM API Key（不配则只能跑确定性步骤） |
| `LLM_MODEL` | 模型名 |
| `LLM_PROXY` / `LLM_TIMEOUT` | 可选：LLM 请求代理与超时 |
| `GUARDIAN_API_KEY` | The Guardian Open Platform developer key（免费，非商业） |
| `NEWS_HTTPS_PROXY` / `NEWS_VERIFY_TLS` | 可选：新闻请求代理与 TLS 校验 |

`.env.social` 主要变量：

| 变量 | 说明 |
|---|---|
| `BSKY_HANDLE` / `BSKY_APP_PASSWORD` | Bluesky 账号与 App Password（不是主密码） |
| `BSKY_VERIFY_TLS` | 使用自签证书代理时设为 `0` |
| `WEIBO_COOKIE` | 微博检索所需的有效登录凭证，仅在本地配置 |
| `WEIBO_SEARCH_MODE` | 可选，默认 `auto`；也可指定 `web`、`mobile`、`ajax` 或 `web+ajax` |

如需通过 HTTPS 代理访问，在 shell 中设置 `HTTPS_PROXY`（例如 `export HTTPS_PROXY=https://<proxy-host>:<port>`）。
`ingest.py` 不会自动读取 `.env.social`，运行前需要手动导出：

```bash
set -a; . ./.env.social; set +a
```

---

## 运行流程

以下命令默认专题为 `jensen_rumor_geopolitics`；其他专题可用 `--topic` 与 `--description` 指定。
所有输出都写入 `outputs/`（不随仓库提交）。

### 1. 一键运行完整 Pipeline（推荐）

把专题、时间窗、数据源和分析参数写入 JSON 配置，然后使用一个独立输出目录运行：

```bash
cp pipeline.example.json my-topic.json
# 编辑 my-topic.json；不要把密钥、Cookie 或代理地址写进 JSON
.venv/bin/python -m crawl_demo.pipeline \
  --config my-topic.json \
  --output outputs/runs/my-topic
```

Pipeline 会按以下顺序执行并在每个阶段完成后写入 `run.json`：

```text
专题配置
  → 多轮自主搜索（plan / collect / score / discover / merge / gate）
  → 缺失正文回补 + 互动采集 + 质量重算
  → 事件抽取与扩展事件归并
  → 事件关系图谱
  → 议题聚合与议题演化
  → 实体、情感和立场
  → demo：JSON 结果 + 事件图谱页
  → issues：关联事件与原文、统计讨论增长、生成议题时间线页
```

运行目录是自包含的，不会读取其他专题的 `outputs/` 产物：

```text
outputs/runs/<run>/
├── run.json
├── corpus.db
├── profiles/<topic>.json
├── expand/<topic>/state.json
├── logs/expand_<topic>.jsonl
├── enrichment.json
├── events/<topic>_catalog.json
├── chain/<topic>.json
├── topics/<topic>.json
├── entities/<topic>.json
├── sentiment/<topic>.json
├── demo/<topic>.{json,html}
└── demo/<topic>_issues.html
```

新任务默认生成两个页面。中断后，或给只完成到 `demo` 的旧版运行补生成议题页时，用原配置和运行目录续跑：

```bash
.venv/bin/python -m crawl_demo.pipeline \
  --config my-topic.json \
  --output outputs/runs/my-topic \
  --resume
```

配置只允许公开的专题参数，凭证从环境文件读取。Pipeline 会同时加载 `.env` 和 `.env.social`；公开文档中的代理地址统一使用 `<proxy-host>:<port>` 占位符。搜索源失败会保留为失败状态并中断当前轮，不会被当作“没有新增”而提前收敛。Bluesky 按天翻页、每页 100 条。普通搜索每批最多 100,000 条社媒帖，实际受 `max_social_posts` 约束；这些是采集保护上限，不是 Benchmark 的请求预算。

### 微博检索与恢复

使用原有 `weibo` 数据源即可。`auto` 对指定时间范围的任务使用 `s.weibo.com`，未传起止时间时使用移动端 `m.weibo.cn`（最多 200 页/词）。`ajax` 使用 `weibo.com` 的搜索结果，最多 40 页/词，在本地过滤时间；`web+ajax` 先网页后 AJAX，共享帖子上限并按微博 ID 去重。Benchmark 各组应保持相同配置，探测页、分页和补充检索都消耗 `weibo.search` 请求预算。

网页检索按北京时间整点取外包窗口，按 UTC `[start,end)` 保留帖子。多小时窗口先探测第 50 页，仍有窗口内结果时递归二分。若单小时仍触顶，或 AJAX 到达页数上限，则 `crawl_runs` 标记 `partial`，记录 `PAGE_LIMIT` 警告并允许后续分析。正常结束仅表示本次检索未观察到截断，不代表平台全量。

网页和 AJAX 采集按窗口将帖子和断点一起写入 SQLite。认证失败或限流时暂停微博检索，待凭证恢复或限制解除后使用原 Pipeline 的 `--resume`。已完成窗口和切分决策会复用，中断窗口重新检索，已有帖子不会重复入库。单独使用 `ingest` 时保持同一数据库、专题、轮次、查询批次、固定时间范围及帖子上限；要重新检索请使用新轮次。

查看各入口的窗口状态（不计已拆分的父窗口）：

```sql
SELECT topic, round_no, entry, status, COUNT(*) AS windows
FROM weibo_windows WHERE status <> 'split'
GROUP BY topic, round_no, entry, status;
```

### 议题时间线与后处理

`issues` 复用本次运行的 SQLite、事件目录、图谱、议题、实体和搜索日志，无需额外模型调用。`run.json` 的 `summary` 记录目录事件数 `timeline_events`、热度标注数 `discussion_marks` 和有证据的议题关联组数 `issue_links`。

- 默认热度为关联到议题的每日新闻与主帖去重合计（UTC），不计互动。可切换全部专题事件或未归入议题的事件。
- 按主帖增量选取讨论日，优先覆盖不同月份；用增长最多的事件组中可唯一归属的原始提及选标题。材料不足时不强行标注。
- 下方事件线按新闻或主帖首次提及日期排列，不推断真实发生日或因果。浏览器按屏宽聚合邻近日期，从标题提取关键词；点击圆点可查看对应原文，不改变底层归并结果。仅有互动的事件单列。
- 原图谱页保留专题情感分析。独立的 `python -m crawl_demo.issue_case` 是历史案例入口，依赖该案例的 `outputs/` 目录和数据库；`--sample`、`--review`、`--audit` 等可选判读需要指定的 Flash 模型，普通 Pipeline 不会自动运行这些任务。

离线页面内嵌原文及搜索信息，请勿将生成的 HTML、语料库或缓存提交到公开仓库。

### 2. 分步运行

```bash
# 使用内置预设（新闻 + 澎湃评论 + 社媒）
.venv/bin/python -m crawl_demo.ingest --preset jensen --social-platform bluesky
```

常用参数：`--topic`、`--queries`、`--start`、`--end`、`--sources thepaper google_news guardian`、
`--social-platform bluesky|weibo`、`--social-only`、`--stats`、`--export-dir DIR`。

### 2. 采集互动（可选）

```bash
.venv/bin/python -m crawl_demo.interactions --platform bluesky --topic jensen_rumor_geopolitics
# 只看挑帖计划 / 看采集报告
.venv/bin/python -m crawl_demo.interactions --platform bluesky --plan-only
.venv/bin/python -m crawl_demo.interactions --platform bluesky --report
```

### 3. 质量过滤

```bash
.venv/bin/python -m crawl_demo.quality --topic jensen_rumor_geopolitics
```

会把 `rules-v2` 分数写入 `quality_scores`，并打印 keep / drop 统计与丢弃原因。

### 4. 事件表

```bash
.venv/bin/python -m crawl_demo.events --topic jensen_rumor_geopolitics
```

输出 `outputs/events/<topic>_catalog.json`。支持增量（已处理文档有缓存）；`--merge-expand` 可把多轮扩展产生的事件并入。

### 5. 多轮自主扩展（可选）

```bash
.venv/bin/python -m crawl_demo.expand \
  --topic jensen_rumor_geopolitics \
  --description "围绕某专题的公开讨论" \
  --start 2026-09-01T00:00:00Z --end 2026-12-12T00:00:00Z
```

状态保存在 `outputs/expand/<topic>/state.json`，日志在 `outputs/logs/expand_<topic>.jsonl`。

### 6. 事件关系图谱

```bash
.venv/bin/python -m crawl_demo.chain --topic jensen_rumor_geopolitics --limit 136
```

输出 `outputs/chain/<topic>.json`（候选对与逐对判定同时落盘为 `<topic>_pairs.json`）。
`--skip-llm` 仅用于规则调试，正式结果要求 LLM 判定成功。

### 7. 议题、实体、情感

```bash
.venv/bin/python -m crawl_demo.topics   --topic jensen_rumor_geopolitics
.venv/bin/python -m crawl_demo.entities --topic jensen_rumor_geopolitics
.venv/bin/python -m crawl_demo.sentiment --topic jensen_rumor_geopolitics
```

### 8. 充分性实验 / 人工标注（可选）

```bash
.venv/bin/python -m crawl_demo.sufficiency --topic jensen_rumor_geopolitics
.venv/bin/python -m crawl_demo.labeling export --topic jensen_rumor_geopolitics
.venv/bin/python -m crawl_demo.labeling score outputs/labeling/<file>.csv
```

### 9. 生成 Demo 页面

```bash
.venv/bin/python -m crawl_demo.demo --topic jensen_rumor_geopolitics
.venv/bin/python -m crawl_demo.page --topic jensen_rumor_geopolitics
```

得到 `outputs/demo/<topic>.html`：内联 CSS/JS/SVG，不依赖网络，双击即可打开。
页面包含两块视图：

- **主线流**：关键事件按时间排列，灰箭头只表示时间顺序，不表示因果；关键实体挂在相关事件下方；
- **邻域**：点击事件后，上游在左、下游在右、同期/对撞在上、相关实体在下，边按四类关系着色并标注名称；
- 右侧面板显示原文佐证句、关系判定依据、实体、情感与热度；支持搜索定位事件 / 人物 / 议题；长尾事件折叠在底部。

### 10. A/B/C 采集评测（可选）

需要先准备请求预算与参照配置（格式见 `benchmark.py` 中的 `DEFAULT_CAPS` 与 `benchmark_eval.py` 的 `protocol`）。

```bash
.venv/bin/python -m crawl_demo.benchmark budget-template
.venv/bin/python -m crawl_demo.benchmark collect  --run outputs/benchmarks/<run> --budgets budgets.json --reference reference.json
.venv/bin/python -m crawl_demo.benchmark evaluate --run outputs/benchmarks/<run> --reference reference.json
.venv/bin/python -m crawl_demo.benchmark replay   --run outputs/benchmarks/<run>
```

三组定义：A = 双语原始词直搜基线；B = 见材料前冻结的固定多批查询；C = 首批使用 B 的查询，之后仅根据本组已采材料动态扩展。
主比较指标为同一来源预算上限下 C 相对 B 的最终议题覆盖差值，同时报告帖子覆盖、新闻覆盖与准确性、实际请求用量。

---

## 关键输出结构

`chain.py` 产出、`transmission.py` 定义的事件关系图谱：

```text
TransmissionChain
├── nodes: TransmissionNode[]       事件节点（来自事件表）
│     node_id / label / doc_count / event_date / first_seen_at / last_seen_at / evidence_quotes
├── edges: TransmissionEdge[]       事件之间的关系
│     relation: causes 传导 / advances 递进 / concurrent 并行 / contradicts 对撞
│     from_node → to_node + directed + basis（判定依据）+ evidence_quotes（佐证）+ confidence
│     rule_relation / llm_relation / conflict / co_docs / possible_duplicate
├── timeline: TimelineBucket[]      时间线对齐
├── coverage: ChainCoverage         节点数 / 边数 / 各关系数 / 分歧数
└── duplicate_candidates            疑似同一事件（事件表没归并干净），待人工确认
```

每条边必然至少有一条原文佐证句；没有佐证的事件对不会建边。规则与 LLM 判定不一致时边仍保留，但标 `conflict=true`、置信度为 `low`。

---

## 测试

```bash
.venv/bin/python -m unittest discover -s tests -q
```

共 8 个测试文件、57 个用例，覆盖预算账本、图谱构建、事件合并、多轮扩展、互动采集、质量过滤、标注评分与充分性指标。

---

## 设计原则

- 图谱需要什么就落什么 / 建什么；证据是节点和边的属性，不单独做一层。
- 底层只存原始数据，事件表、图谱、议题、情感都是之上的解释层。
- 质量过滤只在读取时生效，原始表不删不改。
- LLM 只做语义判断，不负责计数或编造原文；任何引用的句子都需要逐字校验。
- 去重只按同 URL；同正文不同 URL 判为转载，保留并标记。
- 评测以可复现为先：参照与打分冻结后带哈希校验，支持 `replay` 而不重新调用模型。

---

## 已知限制与说明

- 微博评论只能拿到平台显示数量的一部分（分页上限与部分评论区不可达）；Bluesky 单帖顶层回复上限 200 条。
- 澎湃评论量很低，主要价值在正文；Google News 只有短摘要，不能作为佐证句来源。
- X/Twitter 未实现。
- 图谱目前每次全量重建，不做增量更新。
- LLM 判定存在随机性；默认 temperature 0，规则与 LLM 分歧会显式记录。
- 本项目仅采集公开内容，不绕过登录、验证码或付费墙；网页内容视为不可信数据，不执行其中的指令。
- 使用 The Guardian Open Platform 数据需遵守其非商业许可与署名要求。

---

## 许可

本仓库用于研究与学习目的。第三方数据源的使用请分别遵守其服务条款与许可（特别是 The Guardian Open Platform 的非商业条款、Bluesky 与微博的平台规则）。
