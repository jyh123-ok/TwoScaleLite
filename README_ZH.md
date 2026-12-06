# TwoScaleLite 真实算法代码

本目录复制的是私有 Holter 全量实验冻结的源文件，不是根据论文重新编写的网络。15 个原始文件均逐字节匹配 `evidence/HOLTER_20261121/protocol.json` 中的 SHA-256，详见 SOURCE_MANIFEST.json。新增的 check_model.py 仅用于 CPU 结构检查。

## 算法 1 与实现对应

| 算法步骤 | 实际代码 |
|---|---|
| 观测信号缩放 | holter_twoscalelite_full_20261121/core.py: observed_scale |
| 统一肢体输入 | anchored_twoscale_20261120/decoder.py: canonical_input |
| 身份与可用性编码、细/粗尺度、融合解码 | sparselead_lite_20261022/model.py: SparseLeadLite.forward |
| 形态细化 | models.py: MorphologyRefiner |
| 肢体子空间投影 | universal_sparse_lead_stage1_20260921/model.py: SparseLimbProjection |
| 观测锚定输出 | anchored_twoscale_20261120/decoder.py: forward |
| 反缩放与已观测信号保留 | holter_twoscalelite_full_20261121/core.py: Reconstructor.forward / complete |
| 缺失目标 Huber 损失 | holter_twoscalelite_full_20261121/core.py: objective |
| Random-K | anchored_training_20261120/model.py: CountSampler |
| 原始训练入口 | holter_twoscalelite_full_20261121/worker.py |

## CPU 结构检查

安装 requirements.txt 中的依赖，在本目录运行 `python check_model.py`。检查参数量、输入/输出维度、有限值、已观测信号精确保留和局部算子 GFLOPs。检查使用随机数，不读取患者数据、不加载最终检查点、不训练、不计算论文重建精度。

## 数据与权重

不包含私有患者数据或检查点。原始训练入口保留实验服务器的路径，重现训练需要合法数据访问权限和原协议指定的加载器。Holter 模型使用 128 Hz / 1,280 点；论文独立 PTB-XL 比较使用 100 Hz 接口。本次仅整理和交付代码，未向 GitHub 上传或修改远程仓库。
