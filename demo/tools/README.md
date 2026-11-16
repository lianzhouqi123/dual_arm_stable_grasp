# 批量后处理工具

`postprocess_all_experiments.py` 保留原三类实验批量后处理功能，已从 `demo/` 根层移入本目录。位置指标统一为载荷 COM，接触 wrench、抓持映射和测量时序保持各实验原约定；输出全部数值图、表和报告。当前四张论文图使用 `demo/paper/plot_four_paper_figures.py`。

在仓库根目录使用 `mujoco_warp_rl` 环境：

```bash
# 默认读取当前三套 rounded 25 s 归档，新建带时间标记的输出目录
python -B demo/tools/postprocess_all_experiments.py

python -B demo/tools/postprocess_all_experiments.py \
  --ablation-data results/ablation_25s_new \
  --comparison-data results/comparison_25s_new \
  --generalization-data results/generalization_25s_new \
  --output results/all_experiment_reports_new
```

输出目录必须是新的空目录，包含 `ablation/`、`comparison/`、`generalization/`、论文表 II–IV 的 `tables/`（CSV/MD/LaTeX/完整精度 JSON）、`COM_CORRECTIONS.md`、`COM_CORRECTION_VERIFICATION.json` 和 `PAPER_MANIFEST.json`。批量论文表要求完整的 8000 点正式窗口；缺失数据时使用单实验入口诊断，不把缺失统计补成零。

原始实验包只读，物理积分步数为零。各实验独立用法见相应 README；额外统一 Observer 测量相位及 wrench 运输的流程见 [补充说明](../../analysis/README_composite_evaluation.md)，其内力口径与本次位置修正独立。
