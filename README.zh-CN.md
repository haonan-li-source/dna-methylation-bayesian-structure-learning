[English](README.md) | [简体中文](README.zh-CN.md)

# DNA 甲基化贝叶斯结构学习

本研究考察当基因组窗口向后移动一个 CpG 位点时，由三个相邻 CpG 位点推断得到的局部依赖结构是否仍保持稳定。这个问题决定了局部模型反映的是可重复的结构信息，还是仅由某一个任意窗口边界造成的结果。我在 Pearson Antony 教授指导下设计并实现了分析流程，包括三节点 DAG 穷举评分、相邻窗口结构比较和甲基化状态转移建模。

![项目展示封面：DNA 甲基化、贝叶斯网络与随机动力学](figures/project-presentation-cover.jpg)

## 主要结果

| 指标 | 结果 |
|---|---:|
| ENCODE 数据集 | 121 |
| 输入 CpG 三元组 | 650,152 |
| 通过变异性检查的三元组 | 634,824（97.64%） |
| 每个三元组比较的 DAG | 25 |
| 结构评分组合 | 约 1,587 万 |
| 可比较的相邻窗口对 | 461,271 |
| BDeu 成对加权一致率 | 89.35% |
| BIC / AIC 成对加权一致率 | 87.65% / 85.26% |
| BDeu 数据集等权平均 | 87.60% |

![不同评分方法下的成对加权结构一致率](figures/weighted_compatibility.png)

成对加权结果回答“所有可比较窗口中有多少保持一致”；数据集等权平均则让每个数据集具有相同权重。由于各数据集规模差异较大，两种统计量需要分别报告。**在两种统计口径下，BDeu 都得到最高的相邻窗口结构一致性。**

![有效三元组与可比较相邻窗口对](figures/valid_triplets_vs_comparable_pairs.png)

上图明确了分析分母：只有位于同一染色体且三元组索引连续的两个有效窗口才构成可比较对。排除索引间断与染色体边界后，共得到 **461,271 对可比较相邻窗口**。

## 本人完成的工作

- 为 121 个 ENCODE 甲基化数据集构建向量化读取与质量控制流程。
- 使用 BIC、AIC 和 BDeu 穷举比较 25 个三节点 DAG。
- 对齐相邻重叠三元组并比较共享双节点结构。
- 汇总数据集级和成对加权结果，并诊断无法比较的观测。
- 将甲基化类别上的 birth–death Markov 模型扩展为固定三位点的八状态符号系统，并在位置可交换假设下推导平稳联合分布。
- 另行估计观测三元组内部相邻 CpG 位置的经验二状态转移矩阵。
- 生成可复核的汇总表与结果图。

## 两套用途不同的 Markov 分析

项目包含两种回答不同问题的 Markov 表述。将它们分开可以避免把经验局部汇总误读为理论八状态模型的数值拟合。

### 经验局部二状态汇总

对二元 CpG 三元组 $X=(X_1,X_2,X_3)\in\{0,1\}^3$，数据中共有八种有序配置。为概括局部相邻关系，我利用每种配置 $(a,b,c)$ 的观测计数 $n_{abc}$，统计三元组内部的两段转移 $X_1\rightarrow X_2$ 与 $X_2\rightarrow X_3$：

```math
C_{uv}=\sum_{a,b,c}n_{abc}\left[\mathbf{1}\{a=u,b=v\}+\mathbf{1}\{b=u,c=v\}\right].
```

按起始状态进行行归一化，得到 $\widehat P_{uv}=C_{uv}/\sum_v C_{uv}$。全部输入三元组对应的经验转移矩阵为：

| 起始状态 | 转移至 0 | 转移至 1 |
|---|---:|---:|
| 0 | 0.3858 | 0.6142 |
| 1 | 0.1631 | 0.8369 |

联立 $\pi=\pi\widehat P$ 与 $\pi_0+\pi_1=1$，得到 $\pi=(0.2098,\ 0.7902)$。由于两个跨状态转移概率均为正，该拟合二状态链不可约；两个自转移概率也均为正，因此链非周期，平稳分布唯一。

![局部经验 Markov 转移矩阵](figures/empirical_markov_transition_matrix.png)

**核心描述性结果是甲基化状态具有较强局部持续性：$P(1\rightarrow1)=0.8369$，平稳甲基化概率 $\pi_1=0.7902$。** 该结果来自观测三元组内部相邻位置的局部经验汇总，不能据此断言完整基因组 CpG 序列服从平稳一阶 Markov 链，也不代表全基因组因果效应。

### 固定三位点的理论八状态扩展

理论分析考察同一个三位点在时刻 $t$ 与 $t+1$ 之间的状态变化。八种有序配置按甲基化位点数量分为：

| 类别 | 有序状态 |
|---|---|
| $MC_0$ | $000$ |
| $MC_1$ | $001,010,100$ |
| $MC_2$ | $011,101,110$ |
| $MC_3$ | $111$ |

类别模型每一步只允许增加一个甲基、减少一个甲基或保持类别不变。在位置可交换假设下，类别层面的增减概率平均分配给所有可发生变化的 CpG 位置，由此得到固定三位点的符号 $8\times8$ 转移矩阵。它不是 $abc\rightarrow bc0$ 或 $abc\rightarrow bc1$ 形式的滑动窗口模型。

若 $(q_0,q_1,q_2,q_3)$ 是四个甲基化类别的平稳分布，则八状态平稳分布为

```math
\pi_{000}=q_0,\qquad
\pi_{001}=\pi_{010}=\pi_{100}=\frac{q_1}{3},
```

```math
\pi_{011}=\pi_{101}=\pi_{110}=\frac{q_2}{3},\qquad
\pi_{111}=q_3.
```

这是符号理论结果，并非根据 ENCODE 数据拟合得到的八状态数值模型。[完整推导](docs/one-triplet-symbolic-markov-derivation.md)列出了模型假设、完整转移矩阵、birth–death 平稳比例及其对贝叶斯网络结构的含义。

## 结论与解释边界

结构一致性结果支持一个明确但有限的结论：**共享 CpG 位点的相邻窗口通常保留相容的局部依赖模式，且 BDeu 在本组数据中比 BIC 和 AIC 更稳定。** 独立的理论扩展同时说明，在所述位置可交换假设下，可交换性并不等于 CpG 位点相互独立；若没有额外参数约束，平稳联合分布通常不产生条件独立关系。对一般的正参数而言，忠实的三节点贝叶斯网络因此为完整结构，不能仅根据甲基化类别动态推断唯一的稀疏结构或因果方向。

![BIC 与 BDeu 数据集级结构一致率](figures/bic_bdeu_scatter.png)

每个点代表一个 ENCODE 数据集。对角参考线显示，许多数据集的 BDeu 一致率高于 BIC，同时保留了不同数据集之间的异质性信息。

## 目录与运行

- [详细分析说明](docs/analysis_summary.md)
- [固定三位点八状态符号推导](docs/one-triplet-symbolic-markov-derivation.md)
- [数据集级结构一致性结果](results/dataset_compatibility_summary.csv)
- [评分方法汇总统计](results/method_summary_statistics.csv)
- [成对加权一致性表](results/weighted_average_compatibility.csv)
- [补充诊断图](figures/)

| 路径 | 内容 |
|---|---|
| `scripts/` | DAG 评分、诊断、转移建模与可视化的可复现分析代码 |
| `figures/` | 由已复核结果表生成的主要汇总图 |
| `results/` | README 和分析说明使用的紧凑 CSV 结果表 |
| `docs/` | 方法定义、指标解释与分析说明 |
| `data/` | 输入格式与 ENCODE 数据获取说明；不重复分发大体量源文件 |

主要入口脚本按功能命名：`analyze_all_datasets.py` 负责跨数据集 DAG 分析，`analyze_methylation_state_transitions.py` 汇总八种观测配置并估计经验二状态局部转移矩阵，`summarize_compatibility_and_pair_availability.py` 生成加权一致率与分母诊断。理论八状态扩展单独成文，因为它属于符号推导而不是经验拟合。

```bash
python -m pip install -r requirements.txt
python scripts/analyze_all_datasets.py --help
python scripts/analyze_methylation_state_transitions.py --help
```

完整运行需要按 [`data/README.md`](data/README.md) 下载并整理 ENCODE 输入文件。将 `ENCFF*.tsv` 文件放在同一目录后，可运行 `python scripts/analyze_methylation_state_transitions.py --input-dir /path/to/encode-triplets`。仓库不重复分发大体量源数据。

## 个人职责

主要研究者。在导师指导下，我负责数据处理、DAG 评分、相邻结构比较、转移分析、诊断和可视化流程。

