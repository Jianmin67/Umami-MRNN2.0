# Umami-MRNN2.0: PepFusion-PFN for umami peptide prediction from sequence and chemical structure

**中文题名：Umami-MRNN2.0：融合肽序列与化学结构的鲜味肽预测模型 PepFusion-PFN。**

Umami-MRNN 是团队从 1.0 延续下来的系列名，PepFusion-PFN 是 2.0 预测器的名字。Pep 表示肽，Fusion 指序列与化学结构信息的融合，PFN 对应最终分类器 TabPFN。给定一条肽，ESM-2 读取氨基酸及其排列，PeptideCLM-2 读取这条肽的化学结构。模型将这两类表示与理化描述符、肽链两端的残基特征合并，再由 TabPFN 分类，用 Platt 校准将分数转换为鲜味阳性概率。读者可以用这个概率筛选待验证的候选肽；感官强度和呈味浓度需要实验测定。[1.0 论文](https://doi.org/10.1016/j.foodchem.2022.134935) · [English](README.md)

## 下载后预测自己的序列

1. 下载并解压仓库，或用 Git 克隆仓库。在仓库根目录用 Python 3.12 创建环境。Windows PowerShell 运行以下命令。Linux 的激活命令为 `source .venv/bin/activate`。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. 原训练环境使用 PyTorch 2.10.0、CUDA 12.8 和 BF16。兼容的 NVIDIA 显卡可按下列命令安装。仅用 CPU 时，将第一条命令末尾的 `cu128` 改成 `cpu`。64 成员的模型在 CPU 上运行时间较长。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)

   ```powershell
   python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
   python -m pip install -r requirements.txt
   ```

3. 用 Git 克隆仓库后，运行 `python setup_weights.py` 即可从本仓库的 **v2.0.0** Release 下载并校验四个权重包。如果用了 “Download ZIP”，运行 `python setup_weights.py --repo 用户名/仓库名`，把参数替换成浏览器地址里的实际值。也可以在 Release 手动下载四个以 `pepfusion-` 开头的 ZIP，放进同一个文件夹，保持压缩状态，然后运行下列安装命令。

   ```powershell
   python setup_weights.py --assets-dir "D:\Downloads\pepfusion"
   ```

4. 先用自带示例出一份预测，再把输入文件换成自己的 CSV。这条示例序列不在训练集和独立测试集内，会经过两个编码器、拟合模型和校准器。结果写入你指定的 CSV 文件。

   ```powershell
   python predict.py --input examples/new_peptides.csv --output predictions.csv
   ```

   默认优先使用 CUDA，无 CUDA 时使用 CPU。可以显式指定 `--device cuda` 或 `--device cpu`。要复核安装后的所有权重，可运行 `python setup_weights.py --verify-only`。

新示例 `AQEVDG` 没有实验标签，可用它检查安装和推理流程。不同推理设备可能产生小幅数值差异。

## 输入与结果

输入文件至少含一列 `sequence`，使用 20 种标准氨基酸的单字母代码。程序接受大小写并忽略空白，默认按线性 L-肽、游离两端生成结构。可选的 `modification` 支持 `N-acetyl`、`C-amide` 或用分号连接的两种修饰。可选的 `smiles` 或 `canonical_smiles` 必须与输入序列及修饰的完整分子结构和立体化学一致。超出编码器覆盖范围会报错。发布数据中的修饰列均为空，因此对修饰肽的性能尚无这两个数据集的验证。

独立测试集中的 `EPRHT` 在参考表中的 `probability` 为 0.975159，阈值为 0.515，`prediction` 为 1。分类概率不能直接换算为感官强度。

| 输出字段 | 如何阅读 |
| --- | --- |
| `sample_id` | 数据集中的实体编号，或根据新序列与结构生成的稳定编号 |
| `probability`、`prediction`、`threshold` | 校准后的阳性概率、判定类别、该行使用的阈值。概率大于等于阈值时判为 1 |
| `application` | `training_oof` 为训练实体的已保存折外结果，`independent_test` 为独立测试集的已保存结果，`production_refit` 为正式模型的当次推理 |
| `version`、`threshold_mode` | 模型版本与阈值策略 |

程序按“序列＋化学结构”识别已知实体，保留输入行顺序和重复行。默认策略下，训练实体采用各折阈值，独立测试集中的肽和新肽采用 0.515。加入 `--infer-all` 可对所有行重新运行模型，此时训练实体得到的是样本内分数。加入 `--threshold fixed` 可统一按 0.50 判定，使用 `--threshold 0.53` 可复核固定阈值 0.53 的测试对照结果。[两条已知序列示例](examples/reference_peptides.csv) · [逐实体参考结果](evaluation/reference_predictions.csv)

## 数据和评价

| 数据集 | 用途 | 条数 | 鲜味阳性 | 阴性 | 肽长 |
| --- | --- | ---: | ---: | ---: | --- |
| [UmamiPep-Train2671](data/UmamiPep-Train2671.csv) | 训练与五折开发 | 2,671 | 1,513 | 1,158 | 2–39 个残基 |
| [UmamiPep-Test668](data/UmamiPep-Test668.csv) | 独立测试集 | 668 | 380 | 288 | 2–20 个残基 |

每行代表一个肽实体。训练集与独立测试集之间没有重复的实体、氨基酸序列或序列组。`sample_id` 标识实体，`sequence_group_id` 标识划分时使用的序列组。`sequence` 是氨基酸序列，`length` 为残基数，`label` 的 1 和 0 分别表示鲜味阳性和阴性。`canonical_smiles` 是规范化的含立体化学信息的结构，`clm_input_smiles` 是同一分子供编码器读取的写法。五折归属可在逐实体参考结果的 `development_fold` 列按实体编号查询。

最终分类器使用 170 个特征：64 个筛选后的手工描述符、两个编码器各 32 个主成分，以及 N 端和 C 端各三个位置的 42 个残基属性与有效位置标记。特征变换和分类器均在训练子集上拟合，Platt 校准使用训练范围的折外预测。[170 列特征顺序](model/feature_order.csv) · [冻结配置](model/config.json)

五折交叉验证中，每轮留出一折，用其余四折拟合特征变换和 TabPFN 分类器。仅用这四折内部的交叉拟合预测完成 Platt 校准，并为留出折选择阈值规则及具体阈值。每条训练肽获得一次折外预测，合并统计全部 2,671 条训练肽的结果。第 0 至 4 折的阈值依次为 0.50、0.59、0.52、0.50 和 0.50。

对于独立测试集中的 668 条肽，分类器汇总 64 个 TabPFN 成员的预测，经 Platt 校准得到鲜味阳性概率。为确定部署阈值，我们分别在五折中统一使用固定、网格优化和收缩规则，合并后的折外准确率依次为 91.54%、91.50% 和 91.54%。网格优化和收缩规则的阈值仍按折确定。收缩规则与固定规则准确率相同，MCC 更高（0.8283 对 0.8278），因此将合并折外预测的网格最优阈值 0.53 与 0.50 取平均，得到部署阈值 0.515。

| 评价范围 | 阈值 | AUROC | 准确率 | MCC | 假阳性 / 假阴性 |
| --- | --- | ---: | ---: | ---: | ---: |
| 训练集五折折外 | 各折内选择规则和阈值 | 0.9714 | 91.46% | 0.8266 | 105 / 123 |
| 独立测试集 | 0.515 | 0.9700 | 91.17% | 0.8207 | 26 / 33 |

训练集和独立测试集按鲜味类别和肽长联合分层，以 80:20 划分（随机种子 941）。这里的独立测试集（independent test set）指未参与预处理参数估计、模型拟合、概率校准和阈值选择的 668 条肽。最初筛选划分时考虑了训练集折外准确率与测试集准确率之差，仅按训练集折外准确率排序也会选出同一划分。重新拟合时沿用该划分。[各折及各阈值完整指标](evaluation/metrics.csv)

研究包包含团队的冻结拟合状态、特征变换器、校准器及三个上游预训练权重。TabPFN-3.5 权重及其衍生模型遵循 Prior Labs 的非商业、非生产用途许可。两个编码器各按上游 MIT 许可分发。[权重署名及许可](NOTICE.txt) · [TabPFN-3.5 许可原文](licenses/TabPFN-3.5.txt)
