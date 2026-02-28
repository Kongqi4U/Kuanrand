# Teaching Session 01 - 项目全景与核心逻辑

日期: 2026-02-28
目标: 从 0 到 1 看懂 KuaiRand-CTR 项目在“解决什么问题、怎么解决、怎么验证”。

## 1) 一句话项目定义
这是一个短视频推荐精排项目, 核心是把 `watch time` 作为更有价值的目标, 但先修正其偏差与噪声, 再做多任务学习。

## 2) 三个核心问题
- 问题 A: 原始 watch time 有偏 (视频时长 bias + 噪声观看)
- 问题 B: 只做 click 目标信息不够
- 问题 C: 多任务训练会有梯度冲突

## 3) 对应三段方案
- DeepFM: 作为稳定 baseline 表征与预测骨架
- D2Co: 修正 watch time 标签质量 (先改标签)
- HTLNet: 在模型层做多任务融合与梯度控制 (再改结构)

## 4) 代码地图 (必须能对上)
- 数据与特征: `src/data_loader.py`
- Baseline 模型: `src/models/deepfm.py`
- 标签校正: `src/d2co/pipeline.py`
- 多任务模型: `src/models/htlnet.py`
- 实验主控: `src/run_experiments.py`
- 评估指标: `src/evaluate.py`

## 5) 实验叙事 (面试主线)
- Exp1: DeepFM baseline
- Exp2: DeepFM + D2Co (验证“标签变好”)
- Exp3: DeepFM + D2Co + HTLNet (验证“结构进一步增益”)

面试时重点不是死记数字, 而是说清趋势:
`Exp2 优于 Exp1` -> 标签质量有帮助
`Exp3 优于 Exp2` -> 多任务结构与梯度控制继续带来收益

## 6) 今天你只要掌握这 5 句话
1. 我们的问题不是单纯做 CTR, 而是做更接近用户兴趣的 watch-time 精排。
2. 原始 watch time 有偏有噪, 直接学会误导模型。
3. D2Co 先把标签修正, 解决的是“数据侧问题”。
4. HTLNet 再解决多任务冲突, 解决的是“模型侧问题”。
5. 实验按 Exp1->Exp2->Exp3 逐步验证每个增益来源。

## 7) 下节课预告
Session 02: 数据流与标签定义, 重点讲清 `label / long_view / d2co_label / wtp / duration`。
