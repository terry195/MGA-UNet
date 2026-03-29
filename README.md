# MGA-UNet 使用文档

## 项目简介
MGA-UNet 是一个基于 UNet 架构的医学图像分割模型。本项目提供了完整的训练、验证与测试流程。

## 环境配置

### 1. 创建虚拟环境（推荐）
```bash
conda create -n mgaunet python=3.8
conda activate mgaunet

## 数据集

本模型在以下三个公开医学图像分割数据集上进行训练与评估：

| 数据集 | 任务 | 引用 |
|--------|------|------|
| ISIC 2017 | 皮肤病变分割 | [1] |
| ISIC 2018 | 皮肤病变分割 | [2] |
| KVAIR-SEG | 胃肠道息肉分割 | [3] |

### 引用信息
[1] Codella et al., "Skin lesion analysis toward melanoma detection: A challenge at the 2017 international symposium on biomedical imaging (isbi)", ISBI 2017.  
[2] Codella et al., "Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the international skin imaging collaboration (isic)", arXiv 2019.  
[3] Jha et al., "Kvasir-SEG: A segmented polyp dataset", arXiv 2020.
