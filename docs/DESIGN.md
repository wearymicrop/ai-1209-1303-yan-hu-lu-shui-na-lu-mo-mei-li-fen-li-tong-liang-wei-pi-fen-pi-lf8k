# brine_flux 架构设计

## 1. 工程场景与目标

在高镁锂比盐湖提锂纳滤工艺中，多个卤水池与并联纳滤膜壳（`NF-H01` 至 `NF-H04`）连续产生跨膜压差、镁锂比、电导率与温度采样。面对不同微批切分尺寸、跨膜壳分片乱序到达与空槽填充记录，`brine_flux` 采用纯 Python 3.11 标准库与精确有理数充分统计量聚合，保证产水通量回归模型的参数更新在五种执行形态下严格等价。

## 2. 模块职责与无环依赖

```
pond_state (M6)
  └─> saline_feed (M1)
        └─> ion_ratio (M2)
              └─> membrane_fold (M3)
                    └─> flux_stepper (M4)
                          └─> fouling_fence (M5)
                                └─> permeate_check (M7)
```

- `pond_state`：基于 SQLite WAL 与显式 `BEGIN IMMEDIATE` 事务管理膜组策略版本、检查点快照、幂等提交回执、结垢隔离膜壳清单与撤回审计日志。
- `saline_feed`：负责卤水采样微批接入、空槽填充掩码、未来时间戳阻断与迟到记录隔离，并按 `(housing_id, captured_at, reading_key)` 规范排序切块。
- `ion_ratio`：按 `pond_state` 中的 `policy_rev` 执行有理数精确中心化与缩放，隔离 `-88888.0`/`NaN` 缺失哨兵、防零方差除零并稳健处理 `1e120`/`1e-120` 极端量级。
- `membrane_fold`：基于精确有理数 `Fraction` 累加跨膜壳充分统计量（样本数、特征一阶/二阶中心矩、梯度有理和与残差平方和），仅在输出边界量化为双精度浮点，彻底消除顺序与批大小漂移。
- `flux_stepper`：管理与 `policy_rev` 绑定的有理数微批梯度缓冲，版本升级时清空旧代次累积态，执行梯度范数裁剪与 L2 惩罚权重步进。
- `fouling_fence`：隔离结垢或物理越界膜壳分片，同时识别并保留高矿化度长尾卤水工况（`conductivity_ms >= 185.0`），避免误判高盐原液为故障。每条裁决携带 `decision_basis` 量化依据；高盐且越界者以 `high_salinity_tail_confirmed_fouled_*` 原因码隔离，全部膜壳被隔离时 `approved_for_commit=False` 并给出 `reject_reason`。
- `permeate_check`：执行产水通量批前批后残差对账、五态等价对拍（单条/微批/整批/乱序/填充）、大偏移与并发冲突重放以及线性复杂度基准测试；支持直接复用聚合侧的规范化 `SalineFeedBatch`（`audit_canonical_feed` / `check_cycle_balance_feed`），使对账与通量更新锁定同一版策略与同一批读数。

## 3. 版本状态传播机制

每次聚合周期由 `pond_state` 提供当前激活的 `policy_rev` 与修订序号 `rev_seq`。`saline_feed`、`ion_ratio` 与 `membrane_fold` 逐层绑定并校验 `policy_rev`；`flux_stepper` 在策略升级时触发缓冲清空并记录切换事件；`fouling_fence` 产出的隔离膜壳记录随新模型参数原子写入 SQLite WAL 账本。

### 3.1 聚合入口的策略/读数双锁定

`BrineFluxCoordinator.run_canonical_pipeline` 是通量更新（`aggregate_cycle`）与对账（`verify_cycle`）共用的唯一规范管道：

1. `_resolve_policy` 统一解析 `policy_rev`（显式钉版优先，否则取活跃版本），并同步步进器代次；
2. `SalineFeedIngestor` 产出的 `SalineFeedBatch` 携带策略绑定的 `fingerprint` 与原始时间窗；
3. 对账侧 `audit_canonical_feed` 的五个模式只对同一批已规范化读数重新切块/重排，因此五态等价证明与通量更新天然同批同源；
4. 对账响应回传 `readings_fingerprint`、`audit_fingerprint_matches_feed` 与 `update_reconciliation_match`，可在 API 层直接核验"同一版策略、同一批读数"。

### 3.2 全隔离时的账本语义

`fouling_fence` 判定 `approved_for_commit=False` 时，聚合入口不创建检查点与回执、不推进 `rev_seq`，仅通过 `record_rejected_cycle` 在单事务内写入隔离行与 `CYCLE_COMMIT_REJECTED` 审计记录，账本头保持旧快照；重复提交被隔离周期会被重新裁决并再次拒绝，旧快照始终不被覆盖。

## 4. 二期演进边界

- **多级串联纳滤膜段拓扑**：`membrane_fold` 的 `HousingRationalFold` 支持按任意子集做精确可交换合并，二期可扩展为一级粗滤与二级精滤联合聚合。
- **反冲洗后自动解禁机制**：`pond_state` 的 `fouled_housing_quarantine` 表预留了周期编号与原因码，二期可接入在线化学清洗状态机自动解除隔离。
- **镁锂选择性双目标回归**：`flux_stepper` 参数向量与检查点表结构均按列表序列化，后续可平滑拓展为产水通量与镁截留率联合预测。
