# 泵站振动预测 · 双工作器异步训练服务

用 NumPy 实现的线性回归，预测泵站振动信号的**下一次振幅**（基于前 3 个采样）。
两个 CPU 工作器通过 HTTP 异步领批、算梯度、提交更新。服务实现了**有界陈旧度**
（bounded staleness）与**陈旧梯度同步重算**协议，并可通过 API 指定批次延迟、
查询模型权重，以及每个批次「算梯度时采用的步号」与「实际更新步号」。

技术栈：Python 3.11 · NumPy · FastAPI · Uvicorn · Docker Compose。

---

## 1. 快速开始

### Docker Compose（推荐）

```bash
docker compose up --build -d
curl -s localhost:8000/health          # {"status":"ok"}
python3 demo/demo.py                   # 完整演示（需 pip install httpx）
# 或纯 curl 版：
bash demo/curl_examples.sh
docker compose down
```

评分并发压测（需先以慢评分启动服务）：

```bash
TRAIN_N_SAMPLES=360000 TRAIN_SCORE_DELAY_MS=250 TRAIN_CLAIM_LEASE_MS=20000 \
  uvicorn app.main:app --port 8000
python demo/scoring_stress.py
```

### 本地开发

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
pytest                                 # 30 个测试
python demo/two_workers.py             # 两个独立 worker 并发训练
```

OpenAPI 文档：<http://localhost:8000/docs>

---

## 2. 数据与模型

**内置样本**（`app/data.py`，无需外部文件，确定性生成）：

```
振幅(t) = 1 + 0.22·sin(2πt/48) + 0.10·sin(2πt/11+0.4)
            + 0.06·sin(2πt/4.7+1.1) + 0.05·N(0,1)
```

360 个采样 → 357 个滞后样本，切成 36 个批次（每批 9–10 个）。
特征为中心化后的 `(amp[t-1], amp[t-2], amp[t-3])`，标签为 `amp[t]` 的中心化值。

**模型**：`ŷ = w·x + b`（NumPy 手写 MSE 与解析梯度，见 `app/model.py`），
SGD 更新 `w ← w − lr·∇L`，默认 `lr = 0.1`。
`/predict` 返回去中心化后的下一次振幅预测；不带 `window` 时使用数据集末尾窗口。

---

## 3. 一致性协议（核心逻辑，`app/trainer.py`）

模型维护一个单调递增的**版本号** `version`，每成功应用一次梯度 +1（即“步号”）。
每个批次记录：

| 字段 | 含义 |
|---|---|
| `computed_version` | 工作器**算梯度时**看到的模型版本 |
| `update_step` | 该批次梯度**实际生效**后的模型版本 |
| `applications` | 该批次被应用的次数（始终 ≤ 1） |

### 规则

1. **领批即取快照**：`POST /claim` 在返回前记录当前 `version` 与权重，
   模拟延迟发生在锁**之外**，因此另一工作器可以继续推进。
2. **陈旧度判定**：提交时 `lag = version − computed_version`。
   - `lag ≤ 1`（不超过一步）→ 用**当前**权重应用该梯度，`update_step = 新版本`；
   - `lag > 1` → **丢弃**结果，该批次进入**重算**（recompute）流程。
3. **重算期间**：
   - 同一时刻只允许一个活动重算，其它陈旧批次排队；
   - 另一工作器**总共仍可再更新一步**（`MAX_RECOMPUTE_ALLOWANCE = 1`），
     此后新的提交一律 `deferred`，直到重算结果生效；
   - 重算在领取时以最新版本为基准重新计算，提交后应用并解除阻塞。
     由于额度只有一步，重算任务最多只慢一步，因此必然可应用。
4. **每批只更新一次**：批次应用后，任何再次领批/提交都返回
   `already_applied` 并带上**原始** `update_step`（幂等）。
5. **领批租约**：一次领批会预留该批次，默认 5 s（`TRAIN_CLAIM_LEASE_MS`）。
   租约内重复领批返回 `already_pending`；租约过期后重新领批会作废旧任务
   （旧任务提交返回 `superseded`），避免客户端崩溃把批次永久卡死。
   被延迟（`deferred`）的任务**仍占用预留**，客户端应重试同一个 `/submit`，
   而不是丢弃它。

### 状态机

```
claim(v) ──compute──▶ submit
                         │ lag ≤ 1 ──────────────▶ applied (version+1)
                         │ lag > 1 ──▶ recompute scheduled
                         │              │ 其它任务最多再应用 1 步
                         │              │ 之后提交 → deferred
                         │              └─ claim(phase=recompute) → submit → applied
                         └ 批次已应用 → already_applied（返回原 update_step）
```

---

## 4. API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/config` | 超参、陈旧阈值、重算额度、租约 |
| GET | `/dataset/info` | 样本数、批次大小、特征名、末尾窗口 |
| POST | `/claim` | 领批并计算梯度。参数 `worker_id`、`batch_id`、可选 `delay_ms`、`phase`（`auto`/`normal`/`recompute`） |
| POST | `/submit` | 提交 `worker_id` + `job_id` |
| GET | `/model` | 当前权重、偏置、版本、全局 MSE、统计 |
| GET | `/batches` | 所有批次的 `computed_version` / `update_step` / 应用状态 |
| GET | `/batches/{id}` | 单批次详情 + 全部历史任务 |
| POST | `/batches/{id}/delay` | 给指定批次设置默认计算延迟 `{"delay_ms": N}` |
| GET | `/delays` | 已设置的批次延迟 |
| GET | `/state` | 模型 + 批次 + 重算状态的完整快照 |
| GET | `/recompute` | 活动/排队/已完成的重算 |
| GET | `/events` | 最近的协议事件（排障用） |
| POST | `/predict` | `{"window":[a,b,c]}`，省略则用数据集末尾窗口 |
| POST | `/admin/reset` | 重置模型与全部训练状态（立即返回，不等评分） |
| POST | `/admin/score-fault` | 诊断用：让接下来 N 次全量评分失败 `{"fail_next":N,"message":"..."}` |

### 全量 MSE 评分（`/submit`、`/model`、`/state`）

训练更新与评分解耦：提交先**生效**并固定 `update_step`，评分在锁外异步完成。

- `/submit`（`applied` / `already_applied`）、`/model`、`/state` 响应均带
  `training_mse`、`scored_version`、`score_error`。`scored_version` 恒等于
  产生该 MSE 的步号（`/submit` 中即 `update_step`，`/model` 中即 `version`）。
- 评分键为 `(round_id, version)`；`round_id` 每次重置 +1。重置前已在等待的
  请求仍返回**原轮**该步的分数，新轮同号步按新权重独立计分。
- 并发请求同一 `(round_id, version)` 只算一次（single-flight）；全局最多
  `MAX_PARALLEL_SCORES = 2` 个全量评分同时在跑（信号量），其余排队。
- 等待评分时**不持有状态锁**：其他批次仍可领批/提交生效，`/predict` 与
  `/admin/reset` 立即返回（评分本身 `asyncio.to_thread`，不阻塞事件循环）。
- 评分失败**不回滚**更新：响应返回已生效的 `update_step` 与 `score_error`，
  `training_mse=null`。失败结果不缓存，重送同一任务（`same job_id`，仍是
  `already_applied`）或再读 `/model` 会重试并补回该步分数；该批 `applications`
  仍保持 1。
- 评分慢不阻塞训练：大 `TRAIN_N_SAMPLES` 下可在 `TRAIN_SCORE_DELAY_MS`
  模拟长耗时，或调大样本量做真实压测（见第 6 节实测）。
- 评分计数（`score_requests`、`score_computations`、`score_cache_hits`、
  `score_failures`、`score_max_active` 等）是服务级诊断，重置不清零；
  其余 `stats`（`applied_steps` 等）随轮清零。

### 返回状态一览

| `status` | 含义 | 客户端动作 |
|---|---|---|
| `claimed` | 已领批并算完梯度 | 调 `/submit` |
| `applied` | 已更新，返回 `update_step` | 完成 |
| `already_applied` | 该批已更新过，返回原 `update_step` | 完成（幂等） |
| `recompute_required` | 梯度太陈旧，已丢弃并触发重算 | 稍后重新领批 |
| `deferred` | 等待重算完成 / 重算额度用尽 | 重试**同一个** `/submit` |
| `already_pending` | 该批已有在途任务 | 提交在途任务或等租约 |
| `superseded` | 任务被更新的领批取代 | 重新领批 |
| `rejected` | 参数/归属错误（`worker_mismatch` 等） | 修正请求 |

---

## 5. 演示请求

**A 算得慢、B 领先两步 → A 的梯度作废并重算：**

```bash
curl -s -X POST localhost:8000/claim -H 'content-type: application/json' \
  -d '{"worker_id":"A","batch_id":"batch-000","delay_ms":300}'
curl -s -X POST localhost:8000/batches/batch-001/delay -H 'content-type: application/json' -d '{"delay_ms":0}'
# B 完成 batch-001、batch-002（版本 1、2）后再提交 A：
curl -s -X POST localhost:8000/submit -H 'content-type: application/json' \
  -d '{"worker_id":"A","job_id":"<A 的 job_id>"}'
# → {"status":"recompute_required","stale_steps":2, ...}
curl -s -X POST localhost:8000/claim -H 'content-type: application/json' \
  -d '{"worker_id":"A","batch_id":"batch-000","phase":"recompute"}'
```

完整可运行脚本：`demo/curl_examples.sh`（纯 curl）、`demo/demo.py`（含并发场景）、
`demo/two_workers.py`（两个独立进程各跑一个事件循环）。

**实测片段**（`demo/demo.py`）：

```
worker-B applied batch-001: step 1, computed at v0
worker-B applied batch-002: step 2, computed at v1
worker-A submit (stale by 2 -> recompute required)  status=recompute_required
worker-B during recompute: applied (step 3)       ← 重算期间允许的一步
worker-B second attempt: deferred (waiting_for_recompute)
recompute applied: computed_version=3, update_step=4
worker-B deferred job after recompute: applied (step 5, stale=1)
resubmit an already-applied job: already_applied, repeated=true, update_step=5
final: version=36, applied_batches=36/36, training_mse=0.022
```

---

## 6. 测试与自测结果

```
$ pytest
30 passed
```

覆盖：数据集确定性、梯度与数值微分一致性、一步内陈旧接受、两步陈旧拒绝、
重算期间“一步额度 + 之后阻塞”、每批幂等、租约过期与重领、重算接管在途任务、
两工作器并发全流程收敛、API 各错误码（404/422）、模拟延迟触发重算，以及
评分语义：响应 MSE 与自身权重/步号一致、同轮同步号并发只算一次、
全局评分并发上限 2、等待评分不阻塞领批/更新/predict、重置立即返回、
重置前后的等待请求取原轮分数且新轮同号步独立计分、评分失败返回
生效步号 + 错误且重送可补取分数且每批只应用一次。

并发压测（36 批随机打乱、两个 asyncio 工作器、随机 0–20 ms 延迟）实测：

```
version 36   mse 0.0178
stats {'claims': 41, 'submits': 47, 'applied_steps': 36, 'rejected_stale': 5,
       'deferred': 1, 'superseded': 5, 'recomputes_scheduled': 5,
       'recomputes_completed': 5}
batch lag histogram {1: 27, 2: 9}     # update_step − computed_version ∈ {1,2}
errors: NONE
```

校验项：36 批全部应用且各仅一次；`update_step` 恰为 1..36 的排列；无残留重算；
`version == 36`。训练 MSE 从初始 0.0338 降至 ~0.018（最小二乘最优约 0.0091，
SGD 单轮未完全收敛属预期）。

### 大样本评分压测（本次新增）

服务以真实 `uvicorn` 单进程运行，写入实测结果：

**A. `TRAIN_N_SAMPLES=360000`，`TRAIN_SCORE_DELAY_MS=250`，两个工作器：**

```
5.46s wall 内 score_max_active=2，36 步全部应用，每批 applications=1
score stats: requests=37, computations=36, cache_hits=1, max_active=2
per-response weight/step consistency errors: NONE
/model 等待当前步评分: 300 ms（其余请求不受阻）
predict during training: p50 6 ms / max 76 ms
claim(already_applied) during training: p50 5 ms / max 73 ms
dedup: 8 个并发 /model 对同步同轮 → computations +0
reset while score waiting: 2 ms 返回，等待中的旧请求仍拿到原轮 step-1 的 MSE
score failure -> status=applied, update_step=1, scored_version=1,
                score_error="RecomputeError: boom"; 重送后补回同一 MSE
```

**B. `TRAIN_N_SAMPLES=3600000`（360 万样本，单次全量 MSE ≈ 18 ms，无人工延迟）：**

```
cold /model (v0 score): 166 ms
wall=3.3s version=36 applied=36/36 mse=0.018428 scored_version=36
score stats: requests=37, computations=37, cache_hits=0, max_active=2
predict during heavy training: p50 9 ms / max 78 ms
responses: 36, all applied, scored_version == update_step for all
```

关键点：全量评分从原来的“持锁同步计算”改为“锁外 single-flight + 线程池”，
因此调大 `TRAIN_N_SAMPLES` 后 `/submit`、`/model`、`/state` 不再互相卡住训练。

---

## 7. 设计取舍与未完成项

**取舍**

- **进程内状态**：训练状态保存在单进程内存中，Uvicorn 单进程运行。
  两个“CPU 工作器”是并发的 HTTP 客户端，而不是两个容器。
  这样协议语义清晰、可测试；横向扩展需要外置状态/分布式锁，未实现。
- `asyncio.Lock` 保护所有状态变更；模拟延迟与 NumPy 计算在锁外，
  因此单事件循环下两工作器可真正交错推进（压测已验证）。
- 「重算期间另一工作器可更新一步」实现为**全局额度 1**（而非每个工作器各一步），
  即重算窗口内模型最多前进 1 步，这也是“重算结果最多落后一步、必然可应用”的原因。
- 重算只能由工作器主动 `claim(phase="recompute")` 驱动（`auto` 模式会自动选择），
  没有后台自动重算线程；若无人认领，该批会保持待重算。
- 评分与训练解耦：`(round_id, version)` 单飞缓存，最多 2 个并发全量评分；
  评分用 `asyncio.to_thread` 调 NumPy，避免大样本阻塞事件循环。
  权重快照保留最近 2 轮（含进行中的任务），再早的步骤会返回
  `score_error`（权重已释放），但更新本身仍已生效。

**未完成 / 已知限制**

- 未集成 Docker 实机验证：本环境未安装 Docker，`docker compose up` 未实际执行；
  `Dockerfile`/`docker-compose.yml` 已做静态校验（YAML 可解析、路径与命令一致），
  并按同一 uvicorn 命令在本地跑通服务与全部演示。
- 无持久化（重启即重置）、无鉴权、无指标导出（Prometheus 等）。
- 评分失败只记录在响应/`score_error`，没有告警；失败重试由后续读取触发，
  没有独立后台重试队列。`/admin/score-fault` 是诊断注入，生产应移除。
- 单进程内存状态不支持多副本；工作器崩溃依赖 5 s 租约兜底，而非心跳续约。
- 未实现早停/学习率调度；模型固定为 3 阶线性 AR。

---

## 8. 目录结构

```
app/
  data.py      内置数据生成与批切分
  model.py     NumPy 线性回归：MSE + 解析梯度
  trainer.py   有界陈旧度 / 重算状态机 / 幂等 / 领批租约
  main.py      FastAPI 路由与请求模型
tests/
  test_trainer.py  协议与评分单元测试（20）
  test_api.py      API 集成测试（10）
demo/
  demo.py          单进程双工作器完整演示（含评分去重/失败场景）
  scoring_stress.py 评分并发、重置隔离、评分失败实测脚本
  two_workers.py   两个独立进程并发训练
  curl_examples.sh 纯 curl 演示
Dockerfile / docker-compose.yml / requirements*.txt / pytest.ini
```
