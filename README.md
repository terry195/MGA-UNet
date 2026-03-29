# MGA-UNet 使用文档

## 项目简介
MGA-UNet 是一个基于 UNet 架构的医学图像分割模型。本项目提供了完整的训练、验证与测试流程。

## 环境配置

### 1. 创建虚拟环境
```bash
conda create -n mgaunet python=3.8
conda activate mgaunet
```
## 数据集

本模型在以下三个公开医学图像分割数据集上进行训练与评估：

| ISIC 2017 | 皮肤病变分割 | [1] |
| ISIC 2018 | 皮肤病变分割 | [2] |
| KVAIR-SEG | 胃肠道息肉分割 | [3] |


