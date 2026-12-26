# 第 9 组：LightGCL 在 ReChorus 上的复现

本项目对应推荐系统理论课大作业，复现 ICLR 2023 LightGCL，并在 ReChorus 的 Amazon Grocery 和 MovieLens-1M 数据集上对比框架自带的 BPRMF、LightGCN。**所有正式结果来自真实训练；pilot 为接口预检，不计入报告。**

## 来源与复现边界

- ReChorus：https://github.com/THUwangcy/ReChorus ，基准提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`。
- LightGCL 作者实现：https://github.com/HKUDS/LightGCL ，核对提交 `5590453ad86782f58017e58d0b698d7f32175be3`。
- 论文：https://arxiv.org/abs/2302.08191 。本文复现作者当前代码的目标函数：BPR、层间求和、未归一化点积、正样本得分截断和全节点对比分母；原论文部分公式与此不同。
- 使用 ReChorus 2.0 的 Reader / GeneralModel / Dataset / BaseRunner，不是另起独立训练框架。随附课程框架论文为 2022 年版本，版本差异在报告说明。
- 数据和评测协议与 LightGCL 原论文不同，因此本项目是算法迁移复现，不声称重新得到论文表格的数值。

## 安装与执行

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/audit_data.py
python scripts/test_lightgcl.py
python scripts/test_entrypoint.py
python scripts/run_suite.py
python scripts/evaluate_full.py
python scripts/summarize.py
python scripts/render_equations.py
python scripts/build_report.py
python scripts/verify_results.py
python scripts/package_submission.py
```

使用 CPU 即可；检测到可用 CUDA 时自动使用 GPU。全部数据不抽样、不缩小。完整套件需要一定运行时间，已完成的实验会自动跳过。GPU 运行可能存在小幅浮点误差，不承诺逐位复现。

单项命令（从项目根目录运行）：

```powershell
python scripts/run_experiments.py --model LightGCL --dataset Grocery_and_Gourmet_Food --seed 2026 --epochs 30
python scripts/run_experiments.py --model LightGCN --dataset MovieLens_1M --seed 2026 --epochs 30
python scripts/run_experiments.py --model LightGCL --cl_weight 0 --tag no_cl
```

模型也可从原框架入口发现：

```powershell
cd ReChorus
python src/main.py --model_name LightGCL --path data --dataset Grocery_and_Gourmet_Food --num_workers 0 --emb_size 64 --n_layers 2 --svd_rank 5 --cl_weight 0.2 --temperature 0.2 --l2 0 --reg_weight 1e-7 --batch_size 4096 --epoch 30 --main_metric NDCG@20 --save_final_results 0
```

`scripts/run_experiments.py` 用 RecordedRunner 继承 BaseRunner，仅增加 JSON 日志和 no_grad 评测，不改动训练、采样、排序和验证集选模逻辑。这样也避免原入口导入全部无关模型的额外依赖。

## 数据与实验协议

Grocery 直接使用框架自带 TSV 文件。MovieLens-1M 从 GroupLens 下载，按照课程所附 2022 年 ReChorus 论文，将所有评分视作隐式交互；按用户时间排序，最后一条用于测试、倒数第二条用于验证。时间相同以 item_id 决定稳定顺序。ID 从 1 开始，0 为占位。MovieLens 验证/测试各采样 99 个不重复且从未交互的负例，种子为 2026/2027。训练负例只排除训练交互，不访问验证/测试标签。

注意：框架预置 Grocery 候选列表存在重复负例；本项目保留原文件以保证三种算法条件一致，审计记录见 `results/data_audit.json`。因此“100 个候选槽位”不等于“100 个不同物品”，结果不能与全量排序混比。

正式设置：64 维、图层数 2、Adam、学习率 0.001、batch=4096、最多 30 轮、验证 NDCG@20 选模、早停耐心 8、随机种子 2026。LightGCL rank=5、温度 0.2、对比权重 0.2、正则 1e-7、dropout=0；两基线 optimizer weight_decay=1e-6。三种算法沿用各自目标和初始化，未宣称全面调优。Grocery 附加去对比、对比权重 0.05、rank=1/10 实验。

`seconds` 为墙钟记录。运行中出现过持续时间异常的轮次，而且部分实验并发执行，因此这些时间不适合作为受控性能基准，报告不据此比较模型速度。所有评分只由模型权重、数据及排序结果决定。

可选：另开终端运行 `python scripts/run_ablations.py`，与主套件同时执行。实验目录中的 `.runlock` 防止两个进程同时写入同一配置；异常终止后，应先确认没有对应训练进程再移除遗留锁文件。不要在训练运行期间手动删除锁。

## 文件说明

- `ReChorus/src/models/general/LightGCL.py`：新增算法。
- `ReChorus/src/models/general/LightGCN.py`：CPU 兼容与等价稀疏计算优化，保留原算法。
- `ReChorus/src/utils/sparse_graph.py`：缓存转置矩阵的精确反向传播，无可训练图参数。
- `scripts/test_lightgcl.py`：稠密/分解传播等价、损失与梯度、候选打乱、缓存失效、指标与 gradcheck。
- `results/*/config.json`、`train.log`、`history.json`、`metrics.json`：配置、逐轮记录和选定模型结果。
- `results/*/best.pt`、`test_ranks.npz`：本地最优模型与逐用户排名；权重不建议提交到 Git。
- `results/data_manifest.json`：数据统计与 SHA256。
- `report/`：可编辑报告、图表及最终 PDF。

## 复现说明

代码包从头训练。课程提交包还包含权重与逐用户排名，解压后可直接执行 `python scripts/verify_results.py` 复核指标。已完成的训练会自动跳过。如需重新训练，请在独立副本中运行单项命令并添加 `--overwrite`。

MovieLens-1M 由 prepare_data.py 从 GroupLens 下载，使用前请阅读随附 README.GroupLens.txt。离线时可将官方下载的 ml-1m.zip 放在 references 目录。作者一致性测试为可选项，需将上文指定版本的作者仓库检出到 reference-LightGCL 后运行 `python scripts/test_author_equivalence.py`。

## 第 9 组分工

成员一（50%）负责论文研读、模型推导、LightGCL 接口实现、损失与梯度验证，并撰写原理和实现部分。成员二（50%）负责数据预处理与审计、基线和消融实验、全量排序复核，并撰写实验分析和制作图表。两人共同复核代码、结果与报告。
