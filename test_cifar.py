import torch
from model import create_model
from dataset import get_dataloader, get_classes
import matplotlib.pyplot as plt
import numpy as np

# 加载模型
print("正在加载模型...")
model = create_model('resnet18', num_classes=10)
checkpoint = torch.load('./checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✅ 模型加载成功！最佳准确率: {checkpoint['best_acc']:.2%}")

# 加载测试数据
test_loader = get_dataloader('./data', batch_size=1, mode='val')
classes = get_classes('./data')

# 随机测试几张图片
def denormalize(img):
    """反归一化显示图片"""
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3,1,1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3,1,1)
    img = img * std + mean
    return img.clamp(0, 1)

# 测试10张图片
plt.figure(figsize=(15, 6))
for i, (images, labels) in enumerate(test_loader):
    if i >= 10:
        break
    
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
    
    # 显示图片
    plt.subplot(2, 5, i+1)
    img = denormalize(images[0])
    plt.imshow(np.transpose(img.numpy(), (1, 2, 0)))
    color = 'green' if predicted[0] == labels[0] else 'red'
    plt.title(f"真: {classes[labels[0]]}\\n预: {classes[predicted[0]]}", color=color)
    plt.axis('off')

plt.tight_layout()
plt.show()