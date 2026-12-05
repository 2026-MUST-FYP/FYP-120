# TACK 新分组与配对训练（2026-12-05）

TA、TB按拍摄序列重新分组，TACK训练1,500张、验证502张、测试462张。TC的1,305张保持单独留出。检测器加入580张LinkCrack和98张上海地铁裂缝图，总计2,178张独立训练图。评分器只使用1,500张TACK训练图。

同一隧道连续8个帧编号的摄像头视角和裁剪图共用一组，像素相同图像所属分组合并。划分按图片、含裂缝图片和框数量接近60/20/20，未使用模型指标选择划分。各组正负样本数量见`split_summary.json`，逐图归属见`partition_membership.csv`。

## 训练与结果

原版REEM和P2细节改版均从仅经LinkCrack训练的初始YOLO11n权重开始，两种结构各跑20轮、两个种子，按验证集整模型mAP50–95选择检查点。评分器用新训练集拟合，工作阈值只在验证集上确定。

| 随机种子 | 原版REEM mAP50–95 | P2细节版 mAP50–95 |
| --- | ---: | ---: |
| 20261205 | 19.11% | 18.59% |
| 20261206 | 16.70% | 18.15% |
| 平均 | 17.91% | 18.37% |

两组平均变化约+0.47个百分点，变化方向不同。评分器使小框检出分别从21到11、22到10，无裂缝误报图片从13到10、7到5。误报减少的同时漏检增加。测试集中的已核查无裂缝接缝子集为3张，三种方案均未误报。

`result.json`保存检查点路径和哈希、评分器参数、验证阈值、整模型mAP及候选框评分mAP。整模型标准mAP与候选框重排mAP分开记录。`training_history/`保存四组20轮日志。

## 复跑与文件范围

这里归档的是原毕业设计工作区中的新增脚本和实验记录。将`scripts/`中的两个脚本放回完整工作区的`scripts/`目录，再运行：

```powershell
.venv\Scripts\python.exe scripts\repartition_tack_20261205.py
.venv\Scripts\python.exe scripts\retrain_grouped_tack_20261205.py
```

依赖原工作区已有训练、评价脚本，原始数据、LinkCrack初始权重和本仓库`src/`模块。划分脚本生成数据清单并保存校验值；训练脚本保存协议、四组权重、结果及答辩数据说明。原始图像和模型权重保留在本地，仓库记录清单、代码和实测结果。

本轮是既有TACK数据的重新分组实验。新旧测试集不同，旧1,898张测试指标与本轮462张结果分别保存。相邻序列组仍可能相关，TC作为单独场景留出，本轮未报告TC新指标。

来源：TACK项目 https://huggingface.co/datasets/TACK-project/TACK_Tunnel_Data ，LinkCrack作者仓库 https://github.com/urban-informatics/LinkCrack ，上海地铁增补数据核验记录位于原工作区`reports/tongji_tunnel_data/`。
