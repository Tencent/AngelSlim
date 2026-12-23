# Copyright of Dataset

The copyright of this dataset belongs to the original creators or platforms of [sharegpt_gpt4](https://huggingface.co/datasets/shibing624/sharegpt_gpt4). It is provided solely for academic research purposes and non-commercial use. If there are any copyright infringements, please contact us for removal.

（数据版权归原数据集[sharegpt_gpt4](https://huggingface.co/datasets/shibing624/sharegpt_gpt4)创作者或平台所有，仅供学术研究使用，非商业用途，如有侵权，请联系我们进行删除。）

# Evaluation Datasets

The repository includes 353 samples from six datasets. Apex 2025 must be imported locally.

（仓库提供六套数据集共 353 条评测样本。Apex 2025 需在本地导入。）

- [ARC-Challenge](arc_challenge/): The first 80 science questions from the validation split.
  （科学选择题，验证集前 80 题。）
- [MMLU-Pro](mmlu_pro/): All 70 validation questions across 14 subjects.
  （多学科选择题，验证集共 70 题，涵盖 14 个学科。）
- [MathArena Apex 2025](apex_2025/README.md): 12 math problems for non-commercial use only.
  （数学竞赛题，共 12 题，仅限非商业用途。）
- [Pencil Puzzle Bench](pencil/): 30 unsolved puzzles from `golden_30`.
  （逻辑谜题，提供 30 个初始棋盘，不含解题步骤。）
- [OpenAI MRCR](mrcr/README.md): Three conversations with 2, 4 and 8 needles, respectively.
  （多轮长上下文检索，2、4、8 针各一个样例。）
- [AA-LCR v1.1](aa_lcr/README.md): 100 questions for multi-document reasoning. Source documents are not included.
  （多文档推理，共 100 题，原文档需另行准备。）
- [CritPt](critpt/): 70 physics problems with code templates, for evaluation only.
  （物理测试题，共 70 题，附代码模板，不可用于训练。）

The notice above applies only to ShareGPT. See [NOTICE.md](NOTICE.md) for dataset sources and licenses, and [Evaluation](../evaluation/README.md) for usage.

（上方版权声明仅适用于 ShareGPT。以上评测数据集的来源与许可见 [NOTICE.md](NOTICE.md)，使用方法见[评测说明](../evaluation/README.md)。）
