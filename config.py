# config.py
import os

import torch
class Config:
    # 数据集配置
    data_dir = './data'  # 数据存放路径
    num_classes = 10      # CIFAR-10是10类，如果是你自己的数据集请修改
    
    # 训练配置
    batch_size = 64
    num_workers = 0        # Windows下建议设为0，避免多进程问题
    epochs = 50
    learning_rate = 0.001
    momentum = 0.9
    weight_decay = 5e-4
    
    # 模型配置
    model_name = 'resnet18'  # 可选: resnet18, resnet34, resnet50, convnext_tiny等
    
    # 保存配置
    checkpoint_dir = './checkpoints'
    log_dir = './logs'
    save_freq = 5           # 每5个epoch保存一次
    
    # 设备配置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 是否使用预训练权重
    pretrained = True
    
# 创建一个配置实例
config = Config()