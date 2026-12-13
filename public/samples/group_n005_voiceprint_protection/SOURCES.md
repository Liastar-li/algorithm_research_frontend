# 样例说明 · group_n005_voiceprint_protection

## 文件

| 文件 | 说明 |
|---|---|
| `input.wav` | 原始语音（VCTK 测试集说话人 p228） |
| `stage2_protected.wav` | 4,500 步底座与 500 步生成器输出的保护音，α=0.10 |
| `stage2_clone_zero.wav` | 零扰动克隆，同一 Stage 2 推理链，α=0 |
| `stage2_clone_perturbed.wav` | 加扰动克隆，同一 Stage 2 推理链，α=0.10 |
| `stage2_report.json` | 同次服务请求返回的上游 GE2E 评分 |
| `output*.wav` | 早期随机扰动链路样例 |

终版样例的配置及验收结果见 [N005 Stage 2 工程演示](../../../docs/n005-demo.md)。

## 参数

```json
{ "alpha": 0.1, "attack_mode": "clone", "report": true }
```

生成命令：

```bash
conda activate vpp
python algorithms/voiceprint_protection/scripts/make_sample.py
```

> ⚠️ **L1 阶段**：扰动 δ 是**随机高斯方向**（Stage 2 的生成器 G 还没训练），
> 所以 `output_clone_protected.wav` 与 `output_clone_baseline.wav` 的差别
> 还**不够大**（当前 Sim_clone ≈ 0.90，论文是 0.13）。
> 等 Stage 2 训练完成后需要**重新生成**这组样例。

## 样例来源与许可

- **数据集**：CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning
  Toolkit（version 0.92），The Centre for Speech Technology Research (CSTR), Edinburgh
- **DOI（权威标识）**：<https://doi.org/10.7488/ds/2645>
  → <https://datashare.ed.ac.uk/handle/10283/3443>
- **许可**：CC BY 4.0（见数据自带的 `VCTK.txt`：“licensed under the Creative Commons
  License: Attribution 4.0 International”）
  → **对外展示本样例时必须保留上述署名**。
- **引用格式**：
  Veaux, C., Yamagishi, J., & MacDonald, K. (2017). *CSTR VCTK Corpus: English
  Multi-speaker Corpus for CSTR Voice Cloning Toolkit* (version 0.92). The Centre
  for Speech Technology Research (CSTR), Edinburgh.
  <https://doi.org/10.7488/ds/2645>
- **处理过程**：原始 48 kHz FLAC → 重采样到 16 kHz / 单声道 / 16-bit PCM；
  保护后音频由本项目的推理链实际生成。

## 具体条目

- 来源：VCTK 测试集（说话人 p228）
- 原始文件：`audio16k/p228/p228_001_mic1.wav`
- 说话人：`p228`（测试集，未参与训练）
