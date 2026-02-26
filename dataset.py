# dataset.py
import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from config import config

def get_transforms(mode='train'):
    """
    获取数据增强和预处理
    mode: 'train' 或 'val'
    """
    if mode == 'train':
        # 训练集数据增强
        return transforms.Compose([
            transforms.RandomResizedCrop(32),  # CIFAR-10是32x32
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],  # CIFAR-10的mean/std
                                std=[0.2470, 0.2435, 0.2616])
        ])
    else:
        # 验证集/测试集：只做基础预处理
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                std=[0.2470, 0.2435, 0.2616])
        ])

def get_dataloader(data_dir='./data', batch_size=64, num_workers=0, mode='train'):
    """
    创建DataLoader
    假设数据目录结构：
    data/
        train/
            class1/
                img1.jpg
                img2.jpg
            class2/
                ...
        val/
            class1/
                ...
    """
    transform = get_transforms(mode)
    
    # 如果是第一次运行，下载CIFAR-10作为示例
    if not os.path.exists(os.path.join(data_dir, 'train')):
        print("未找到本地数据集，下载CIFAR-10作为示例...")
        # 下载CIFAR-10到临时目录
        train_dataset = datasets.CIFAR10(root=data_dir, train=True, 
                                         download=True, transform=transform)
        val_dataset = datasets.CIFAR10(root=data_dir, train=False, 
                                       download=True, transform=get_transforms('val'))
    else:
        # 使用你的本地数据集（按照ImageFolder格式组织）
        dataset = datasets.ImageFolder(
            root=os.path.join(data_dir, mode),
            transform=transform
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(mode == 'train'),  # 训练集打乱，验证集不打乱
            num_workers=num_workers,
            pin_memory=True
        )
    
    # 如果是CIFAR-10，返回对应的DataLoader
    if mode == 'train':
        return DataLoader(train_dataset, batch_size=batch_size, 
                         shuffle=True, num_workers=num_workers, pin_memory=True)
    else:
        return DataLoader(val_dataset, batch_size=batch_size, 
                         shuffle=False, num_workers=num_workers, pin_memory=True)

def get_classes(data_dir='./data'):
    """获取类别名称"""
    if os.path.exists(os.path.join(data_dir, 'train')):
        dataset = datasets.ImageFolder(root=os.path.join(data_dir, 'train'))
        return dataset.classes
    else:
        # CIFAR-10的类别
        return ['airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck']