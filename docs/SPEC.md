# brine_flux 契约与接口规范

## 1. 卤水采样字段 (`BrineReading`)

| 字段 | 类型 | 说明 | 边界约定 |
|---|---|---|---|
| `reading_key` | `str` | 膜壳采样唯一键 | 空字符串归类为无效空槽 |
| `housing_id` | `str` | 纳滤膜壳标识（如 `NF-H01`） | 必填分片标识 |
| `captured_at` | `int` | 采样 Unix 秒级时间戳 | 须位于 `[start_epoch, end_epoch]` |
| `mg_li_ratio` | `float \| None` | 原液镁锂质量比 | `<= -88888.0` / `NaN` / `None` 为缺失哨兵 |
| `transmembrane_bar` | `float \| None` | 跨膜运行压差 (bar) | 同上 |
| `conductivity_ms` | `float \| None` | 卤水电导率 (mS/cm) | `>= 185.0` 视为高矿化度长尾原液 |
| `brine_temp_c` | `float \| None` | 卤水温度 (°C) | 同上 |
| `permeate_lmh` | `float \| None` | 产水通量 (L/m²·h) | 物理合法区间 `[2.0, 92.0]` |
| `empty_slot` | `bool` | 填充空槽标记 | `True` 时零权重掩码过滤 |

## 2. SQLite WAL 表定义 (`pond_state`)

- `membrane_policy_versions`：存储 `policy_rev`、中心偏移/缩放参数 JSON、步长、L2 惩罚、梯度裁剪阈值及激活状态。
- `pond_model_checkpoints`：存储 `ckpt_id`、`rev_seq`（唯一单调递增乐观锁序号）、`policy_rev`、`theta_json`、`offset_lmh`、`valid_count`、`cycle_id`、`prev_ckpt_id`、`is_retracted`。
- `replay_receipts`：以 `cycle_id` 为主键保存幂等回执与摘要，重复提交直接返回既有检查点。
- `fouled_housing_quarantine`：记录被 `fouling_fence` 隔离的膜壳、故障原因码与残差 Z 分数。
- `retraction_audit_log`：记录策略版本变更、提交、并发冲突、迟到撤回回滚与全隔离拒绝提交（`CYCLE_COMMIT_REJECTED`）事件。

## 3. 核心一致性要求

1. **五态重排等价**：单条（`chunk_size=1`）、微批（`chunk_size=3`）、整批（`chunk_size=N`）、膜壳与记录乱序、填充空槽五种路径所得模型参数、偏置及特征/目标二阶矩误差 `< 1e-12`。
2. **大偏移与极端尺度稳健**：`1e9 + delta` 偏移下有理数中心化保持零相消；`1e120` / `1e-120` 极端量纲在精确有理数比值下不溢出或下溢；零方差特征自动置零。
3. **版本隔离、幂等与乐观锁**：切换 `policy_rev` 立即重置累积缓冲；重复 `cycle_id` 幂等返回；过期 `expected_rev_seq` 抛出并发冲突并回滚事务。
4. **通量更新与对账同源（策略 + 读数双锁定）**：聚合入口 `aggregate_cycle` 与对账入口 `verify_cycle` 共用同一条规范管道（`run_canonical_pipeline`：时间窗闸门 → 空槽掩码 → 规范排序 → 有理数缩放 → 充分统计量归约 → 结垢裁决）。两条路径解析同一个 `policy_rev`（均支持显式钉版，缺省取活跃版本），并对同一批规范化读数计算同一个 `readings_fingerprint`；对账响应回传 `audit_fingerprint_matches_feed` 与 `update_reconciliation_match` 作为同源证据。指纹绑定 `policy_rev`，策略切换后即使原始读数相同也会产生不同指纹。
5. **全隔离拒绝提交并保留旧快照**：当结垢裁决 `approved_for_commit=False`（全部膜壳被隔离，或周期内无存活有效读数）时，不写检查点、不写幂等回执、`rev_seq` 不推进，账本头保持上一个检查点；隔离膜壳行与 `CYCLE_COMMIT_REJECTED` 审计事件（含拒绝原因码与读数指纹）在同一事务落库。聚合响应以 `committed=false`、`rejected=true`、`reject_reason` 标识，`checkpoint` 字段回填当前账本头。
6. **高盐样本系统裁定与依据留痕**：`HousingVerdict` 对每个膜壳给出 `status`、`is_high_salinity_tail` 与 `decision_basis`（鲁棒中位数/σ、Z 分数、隔离/降权阈值、峰值电导率与高盐门槛 `185.0 mS/cm`、通量物理包络、样本数）。电导率越线但残差仍在鲁棒包络内的高矿化度工况裁定为 `HIGH_SALINITY_KEPT`（全权重保留，避免漏掉有效工况）；若同时突破物理通量包络或鲁棒 Z 阈值，则裁定为隔离并使用 `high_salinity_tail_confirmed_fouled_*` 原因码（避免带偏通量），两类判定均可由 `decision_basis` 复核。

## 4. HTTP 端点清单

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 返回活跃 `policy_rev`、当前 `rev_seq` 与服务状态 |
| `GET /routes` | 列出所有 HTTP 路由 |
| `POST /brine/v1/aggregate` | 提交卤水微批采样执行有理数归约、结垢裁决与检查点提交 |
| `POST /brine/v1/verify` | 执行五态重排等价验证与批前批后通量对账；可传 `policy_rev` 钉版，返回同源指纹与更新/对账一致性标志 |
| `GET /brine/v1/state` | 查询最新模型检查点、隔离膜壳列表与审计日志 |
| `POST /brine/v1/retract` | 注册新膜组策略版本，或按 `cycle_id` 撤回已提交批次 |
