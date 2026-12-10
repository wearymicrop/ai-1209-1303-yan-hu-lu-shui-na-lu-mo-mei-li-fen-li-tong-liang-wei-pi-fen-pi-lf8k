> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# brine_flux — 盐湖卤水纳滤膜镁锂分离通量微批分片聚合与重排等价

纯 Python 3.11 标准库实现的盐湖纳滤膜通量回归微批聚合引擎，依托精确有理数 `Fraction` 充分统计量归约、策略版本代次隔离与 SQLite WAL 幂等事务，保障多膜壳分片重排与不同微批规模下的数值严格等价。

## 快速开始（本机 Python 3.11 直跑）

无需第三方包，直接使用本机 Python 3.11 执行全量单元测试与 CLI 诊断：

```bash
# 1. 运行全量单元测试（1 秒内完成）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. 运行演示周期、性能基准与故障重放验证
PYTHONPATH=src python3 -m brine_flux.cli demo
PYTHONPATH=src python3 -m brine_flux.cli bench --items 2000 --batches 10
PYTHONPATH=src python3 -m brine_flux.cli fault-replay

# 3. 启动本地标准库 HTTP API 服务
PYTHONPATH=src python3 -m brine_flux.cli serve --host 127.0.0.1 --port 8000
```

## 业务子包（严格 DAG）

1. `pond_state`：SQLite WAL 膜组策略版本、检查点快照、幂等重放回执与迟到撤回回滚。
2. `saline_feed`：多膜壳采样微批接入、空槽填充掩码、未来/迟到时间窗隔离与规范排序。
3. `ion_ratio`：镁锂比/跨膜压差/电导率/温度有理数版本化缩放、大偏移稳定中心化与缺失哨兵隔离。
4. `membrane_fold`：精确有理数 `Fraction` 充分统计量跨膜壳归约与输出边界量化。
5. `flux_stepper`：纳滤通量模型微批权重更新、梯度范数裁剪与策略版本缓冲隔离。
6. `fouling_fence`：结垢异常膜壳分片降权隔离与高矿化度长尾卤水保留。
7. `permeate_check`：产水通量数值一致性对账、五态等价对拍与 O(N) 吞吐基准。

## HTTP 服务接口

- `GET /healthz`：健康检查与当前活跃膜组策略版本。
- `GET /routes`：查看全部可用端点。
- `POST /brine/v1/aggregate`：提交采样周期并执行端到端聚合与原子落库。
- `POST /brine/v1/verify`：运行五态重排等价验证与通量残差对账。
- `GET /brine/v1/state`：查询检查点、隔离膜壳与审计记录。
- `POST /brine/v1/retract`：发布新膜组策略版本或撤回指定 `cycle_id`。

## 可选容器部署

如需通过单容器运行 HTTP 服务（宿主机端口 `18512`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18512/healthz
docker compose down --remove-orphans
```
