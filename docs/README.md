# 文档索引 — 系统 v2.2

> 真相源优先：代码与 `configs/` > 本目录「现行」文档 > 历史调研/计划稿

## 现行（请以此为准）

| 文档 | 内容 |
|------|------|
| [系统架构与 Pipeline](./系统架构与Pipeline.md) | **架构真相源**：注册 / ReID / 动作（含 jump_shot）/ 进球 |
| [直播 RTSP 与 WebSocket](./直播RTSP与WebSocket.md) | **v2.2.0**：四路直播推理、同步/标定/注册、WS JSON |
| [注册加速与压测](./注册加速与压测.md) | **2.2.0+enroll.1**：注册提速、本地视频注册、`bench_enroll.py` 压测 |
| [实时推理审查](./实时推理审查.md) | **2.2.0+enroll.1.live.1**：直播推理问题清单、修复状态、新配置项与兼容性说明 |
| [实时推理观测与精度评估](./实时推理观测与精度评估.md) | **2.2.0+enroll.1.live.2**：`[cv-metrics]`/`[cv-event]` 锚点、action_id、精度评估（回放对真值）、性能开关 |
| [身份识别跨课次全局 ID](./身份识别跨课次全局ID.md) | **v2.1**：人脸全局 `stu_global_XX` + 当堂衣着 gallery |
| [身份验证 v2.1.0](./身份验证_v2.1.0.md) | v2/v3 身份自洽 + 动作评测快照 |
| [v2 测试集动作真值](./v2测试集动作真值.md) | group0–6 真值标签（效果验证基准） |
| [v2 验证报告](./v2验证报告.md) | 批跑结果 vs 真值对照与迭代记录 |
| [输出格式设计](./输出格式设计.md) | SessionOutput schema |
| [球场标定指南](./球场标定指南.md) | cam_01–03 控制点标注与求解 |
| [环境配置 GPU](./环境配置GPU.md) | conda / 模型 / 验证 |
| [课后复核](./课后复核.md) | 每堂课的人物绑定学号 + 动作类型与提示语判定页面（`review.py`） |

## 历史（勿当现行方案）

| 文档 | 说明 |
|------|------|
| [调研报告（三维骨架与 ReID）](./调研报告_三维骨架提取与ReID.md) | 早期选型；生产已改为规则切分 |
| [系统架构与 pipeline.plan](./系统架构与pipeline.plan.md) | 早期实施计划；已被 Pipeline.md 取代 |

## 常用命令

```bash
./scripts/setup_gpu_env.sh && conda activate basketball_classroom
python scripts/download_models.py

# v2：group0 注册 → group1 罚篮（推荐）
PYTHONPATH=. python scripts/run_v2_testset.py --groups 0,1 --mode realtime
PYTHONPATH=. python scripts/run_v2_testset.py --groups all --mode full

# v1 四机位批处理（保留）
PYTHONPATH=. python scripts/run_v1_testset.py --groups all --mode full

# 标定 / 对齐 / dashboard
PYTHONPATH=. python scripts/calibrate_court.py solve \
  --ann data/calibration/annotations.json --out data/calibration/v2_4cam_zoned
PYTHONPATH=. python scripts/sync_cameras.py --session <uuid> --student stu_00
PYTHONPATH=. python scripts/build_group_dashboard.py --all-v1

# 单测
PYTHONPATH=. python tests/test_pipeline.py
PYTHONPATH=. python tests/test_v2.py
PYTHONPATH=. python tests/test_live_ws.py

# 直播（独立进程，不改离线批处理）
PYTHONPATH=. python scripts/run_live_ws.py setup --session live_demo
PYTHONPATH=. python scripts/run_live_ws.py run --session live_demo
```
