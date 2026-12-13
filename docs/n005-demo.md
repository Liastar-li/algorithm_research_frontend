# N005 Stage 2 工程演示

工程链路通过，保护效果未达标。独立测试覆盖 20 位说话人的 40 段语音。加入防御损失后平均克隆相似度降低 0.0231，保护音色相似度降低 0.0248。按论文的 0.30、0.40、0.50 三个阈值，DSR 均为 0/40。

## 本次演示权重

- Stage 1 使用 4,500 步 BN 校准的 `step4500_bn.pt`，SHA-256 为 `353e54c63c1338fa023e36c946cdb3919dc0d5332b984a54193537d774937b51`。
- Stage 2 使用 B 最终复跑包中的 `stage2_from_scratch_de/seed_42_de_5/stage2_last.pt`，即种子 42、λ_de=5 的 500 步生成器，SHA-256 为 `6f37433a88866122bc9fdda6405c43f9230bbf7ab66d9f8e6da0b8d05b1153f5`。B 在 `eb7d174` 记录的平台验收使用 220 步生成器。
- 网页的四路试听和样例报告来自本次运行。原音为项目已有的 VCTK 短句。默认 α=0.10，克隆相似度由 0.8719 降至 0.8622，保护音色相似度为 0.8524。统计验收使用独立 40 段测试。

## 启动和检查

在已配置模型依赖及上游权重的 Python 环境中，从仓库根目录启动服务。若数据位于仓库外，先设置 `VPP_DATA_ROOT`。依赖和上游权重参考 [B 的运行手册](notes/member_b_runbook.md)。

```powershell
./scripts/start_n005_demo.ps1 -Stage1Checkpoint 'path/to/step4500_bn.pt' -Stage2Checkpoint 'path/to/seed_42_de_5/stage2_last.pt'
```

另开终端运行 `npm ci` 和 `npm run dev -- --port 5173`。打开 [N005 演示页](http://127.0.0.1:5173/#/methods/group_n005_voiceprint_protection)，点击「用样例试一试」和「开始处理」，用默认参数获得三路输出及 JSON。原音可在上传区播放。启动后 `/healthz` 的 `protect_mode` 应为 `stage2`，首次成功请求后 `model_loaded` 应为 `true`。现场可用页面顶部的静态四路对照和报告作为备用。

真实服务自检可用 `python algorithms/voiceprint_protection/scripts/test_platform_e2e.py`。前端可运行 `npm test`、`npm run check:method` 和 `npm run build`。
