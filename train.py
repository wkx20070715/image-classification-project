# train.py
import os
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import config
from model import create_model
from dataset import get_dataloader, get_classes
from utils import setup_logger, AverageMeter, save_checkpoint, plot_curves

def parse_args():
    """命令行参数解析"""
    parser = argparse.ArgumentParser(description='PyTorch图像分类训练')
    parser.add_argument('--batch_size', type=int, default=config.batch_size,
                        help='batch size')
    parser.add_argument('--epochs', type=int, default=config.epochs,
                        help='number of epochs')
    parser.add_argument('--lr', type=float, default=config.learning_rate,
                        help='learning rate')
    parser.add_argument('--model', type=str, default=config.model_name,
                        help='model name')
    parser.add_argument('--data_dir', type=str, default=config.data_dir,
                        help='data directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='resume from checkpoint')
    return parser.parse_args()

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, logger):
    """训练一个epoch"""
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 计算准确率
        _, preds = torch.max(outputs, 1)
        acc = (preds == labels).float().mean()
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 更新统计
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc.item(), images.size(0))
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.2%}'
        })
    
    return loss_meter.avg, acc_meter.avg

def validate(model, dataloader, criterion, device, epoch, logger):
    """验证"""
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            _, preds = torch.max(outputs, 1)
            acc = (preds == labels).float().mean()
            
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(acc.item(), images.size(0))
            
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'acc': f'{acc_meter.avg:.2%}'
            })
    
    return loss_meter.avg, acc_meter.avg

def main():
    """主训练函数"""
    args = parse_args()
    
    # 更新配置
    config.batch_size = args.batch_size
    config.epochs = args.epochs
    config.learning_rate = args.lr
    config.model_name = args.model
    config.data_dir = args.data_dir
    
    # 创建必要的文件夹
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    # 设置日志
    logger, writer = setup_logger(config.log_dir)
    logger.info("=" * 50)
    logger.info("开始训练 - 图像分类项目")
    logger.info("=" * 50)
    logger.info(f"配置: {vars(args)}")
    
    # 设置设备
    device = torch.device(config.device)
    logger.info(f"使用设备: {device}")
    
    # 创建数据加载器
    logger.info("加载数据集...")
    train_loader = get_dataloader(config.data_dir, config.batch_size, 
                                  config.num_workers, mode='train')
    val_loader = get_dataloader(config.data_dir, config.batch_size, 
                                config.num_workers, mode='val')
    
    # 获取类别名称
    classes = get_classes(config.data_dir)
    logger.info(f"类别数: {len(classes)}")
    logger.info(f"类别: {classes}")
    
    # 创建模型
    logger.info(f"创建模型: {config.model_name}")
    model = create_model(config.model_name, len(classes), config.pretrained)
    model = model.to(device)
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=config.learning_rate,
                          momentum=config.momentum, weight_decay=config.weight_decay)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    
    # 从checkpoint恢复
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        logger.info(f"从 {args.resume} 恢复训练...")
        start_epoch, best_acc = load_checkpoint(args.resume, model, optimizer)
        logger.info(f"恢复完成，从epoch {start_epoch}开始，最佳准确率: {best_acc:.2%}")
    
    # 训练记录
    train_losses = []
    val_accs = []
    
    # 训练循环
    logger.info("开始训练...")
    for epoch in range(start_epoch, config.epochs):
        epoch_start_time = time.time()
        
        # 训练一个epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, logger
        )
        
        # 验证
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch, logger
        )
        
        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # 记录
        train_losses.append(train_loss)
        val_accs.append(val_acc)
        
        # TensorBoard记录
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        
        # 日志输出
        epoch_time = time.time() - epoch_start_time
        logger.info(
            f"Epoch {epoch:03d} | "
            f"Time: {epoch_time:.1f}s | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2%} | "
            f"Val Acc: {val_acc:.2%} | "
            f"LR: {current_lr:.2e}"
        )
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            best_path = os.path.join(config.checkpoint_dir, 'best_model.pth')
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': vars(args)
            }, best_path)
            logger.info(f"✓ 新的最佳模型保存! 准确率: {best_acc:.2%}")
        
        # 定期保存checkpoint
        if (epoch + 1) % config.save_freq == 0:
            checkpoint_path = os.path.join(
                config.checkpoint_dir, f'checkpoint_epoch{epoch:03d}.pth'
            )
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': vars(args)
            }, checkpoint_path)
    
    # 训练结束
    logger.info("=" * 50)
    logger.info(f"训练完成! 最佳验证准确率: {best_acc:.2%}")
    
    # 绘制训练曲线
    curve_path = os.path.join(config.log_dir, 'training_curves.png')
    plot_curves(train_losses, val_accs, curve_path)
    logger.info(f"训练曲线已保存到: {curve_path}")
    
    writer.close()
    logger.info("日志已关闭")

if __name__ == '__main__':
    main()