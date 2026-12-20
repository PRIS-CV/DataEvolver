# 研究先验、数据集与项目沿革

[首页](../../README_zh.md) · [文档目录](../../README_zh.md#文档导航) · [English](../en/research.md)

本页整理 Stage0 研究先验工具、历史数据集说明和早期流程图。这些历史材料不代表当前 Harness 基础版本完成了新的运行验收。

除明确要求切换目录的步骤外，命令示例均从仓库根目录执行。

## 可复现 Research Prior 工作流

Stage0 为证据收集和数据集规划创建研究会话。Agent 使用选定的搜索工具查找来源并记录证据。
`init` 只创建会话，不自动联网搜索，也不启动数据生产 Campaign。

### 单论文复现模式

```bash
dataevolver-stage0-web-research init \
  --query "paper title or dataset construction method" \
  --output-dir .dataevolver/local/research/single \
  --dataset-mode single-paper
```

记录论文的数据构建方法、官方资源、评测标准和证据缺口，区分原始资源与自行生成的替代数据。

### 多论文通用模式

```bash
dataevolver-stage0-web-research init \
  --query "shared dataset requirements across related papers" \
  --output-dir .dataevolver/local/research/universal \
  --dataset-mode universal
```

使用 `add-evidence` 记录来源，`finalize` 导出研究先验和报告，`validate` 检查先验。
这些准备接口位于 [stage0_web_research.py](../../src/dataevolver/tools/stage0_web_research.py)。
形成的数据需求仍需绑定注册算子、模型和工具，再通过 `compile-plan` 及 Campaign 接口执行。

## DataEvolver-Rotate

原项目材料记录的旋转条件图像编辑数据集。下表属于该历史数据版本，不是当前 Harness 新导出的结果。

| 指标 | 数值 |
|------|------|
| 物体数量 | 50 |
| 旋转角度 | 8 (0&deg;, 45&deg;, 90&deg;, 135&deg;, 180&deg;, 225&deg;, 270&deg;, 315&deg;) |
| 训练对数量 | 350 (正面 → 7 个目标视角) |
| 训练 / 验证 / 测试 | 245 / 49 / 56 对 (物体隔离，seed=42) |
| 模态 | RGB、mask、depth、normal |

### 构建方法

每个物体以唯一的 **canonical yaw-0&deg; best state** 为基准。
旋转物体时，场景、相机、光照和材质保持固定。

### 加载数据集

```python
import json
from pathlib import Path
from PIL import Image

root = Path("path/to/dataset_split")
rows = []
with (root / "pairs" / "train_pairs.jsonl").open("r") as f:
    for line in f:
        rows.append(json.loads(line))

row = rows[0]
source = Image.open(root / row["source_image"]).convert("RGB")
target = Image.open(root / row["target_image"]).convert("RGB")
instruction = row["instruction"]  # 例如："将物体顺时针旋转 45 度"
```

## 项目沿革与展示

[项目网站](https://pris-cv.github.io/DataEvolver/)保留了渲染示例、工作流材料和修复轨迹。
[DataEvolver 技术报告](https://arxiv.org/abs/2605.01789)记录了项目的早期版本。

**历史展示：早期 VLM 渲染/审查流程。** 保留旧 README 插图，用于介绍项目来源。
当前 Harness 架构见[流水线概览](../../README_zh.md#流水线概览)。

![早期 DataEvolver 工作流：物体生成、重建、渲染和 VLM 审查](../../apps/project-page/frontend/images/readme/showcase.png)

<details>
<summary>早期物体入场景路线</summary>

下面的物体入场景示意图展示早期 HYWorld / Hunyuan3D 路线及其预期数据输出。
当前 Blender/UE5 接口以原生工作流指南为准。

![早期物体入场景路线：场景重建与物体插入](../../apps/project-page/frontend/images/readme/3D-build.png)

</details>

### 修复轨迹与对比范围

[项目网站](https://pris-cv.github.io/DataEvolver/)展示工程路线、工作流示意和渲染画廊。
[修复轨迹页](https://pris-cv.github.io/DataEvolver/traces/?lang=zh)保留接地与瓶子计数的历史案例，
包括退化和未解决结果。单独的 Qwen/FLUX 对比使用不同生成器；这些材料不能证明连续改进过程或新增训练收益。

### VLM 审查闭环（Stage 5）

早期场景流程用 VLM 反馈选择预算内的渲染修复，保留的
[Stage 5 图](../../apps/project-page/frontend/images/readme/stage5.svg)和
[流水线图](../../apps/project-page/frontend/images/readme/pipeline_show.svg)描述该历史流程。
当前基础版本将审查作为可选模型步骤，修复需要注册动作、评测规则和预算，不额外引入一套 Controller。

## 引用

下方条目引用的是 **arXiv 上的 DataEvolver 技术报告**。

```bibtex
@misc{zhang2026dataevolverletdatabuild,
  title={DataEvolver: Let Your Data Build and Improve Itself via Goal-Driven Loop Agents},
  author={Qisong Zhang and Wenzhuo Wu and Zhuangzhuang Jia and Yunhao Yang and Huayu Zhang and Xianghao Zang and Zhixiang He and Zhongjiang He and Kongming Liang and Zhanyu Ma},
  year={2026},
  eprint={2605.01789},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2605.01789},
}
```

## 荣誉展示

- **AIDataSci 2026，KDD 2026 Workshop：** 当前
  [官方录用列表](https://usail-hkust.github.io/aidatasci/accepted-papers.html)
  将 DataEvolver 列为 **Poster Presentation**，据此更正旧 README 的 Oral 标注。
- **2026 智源大会 Agent for Science 大赛：** 获海报展示证书，见下图。这些记录属于早期项目。

<p align="center">
  <img src="../../apps/project-page/frontend/images/readme/baai_agent4s_poster_certificate.jpg" alt="DataEvolver 智源大会海报展示证书" width="720"/>
</p>
