# model.py
import torch
import torch.nn as nn
import torchvision.models as models

# 方法1：直接使用torchvision预定义模型（推荐，稳定可靠）
def create_model(model_name='resnet18', num_classes=10, pretrained=True):
    """
    创建图像分类模型
    支持: resnet18, resnet34, resnet50, convnext_tiny, mobilenet_v3等
    """
    if model_name == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        # 修改最后一层，适配自己的类别数
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    
    elif model_name == 'resnet34':
        model = models.resnet34(pretrained=pretrained)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    
    elif model_name == 'convnext_tiny':
        model = models.convnext_tiny(pretrained=pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    
    elif model_name == 'mobilenet_v3':
        model = models.mobilenet_v3_small(pretrained=pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    
    return model

# 方法2：如果你想自己定义一个简单的CNN（适合学习理解）
class SimpleCNN(nn.Module):
    """一个简单的CNN网络，适合CIFAR-10这样的小图像"""
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            # Conv1: 3x32x32 -> 32x32x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32x16x16
            
            # Conv2: 32x16x16 -> 64x16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 64x8x8
            
            # Conv3: 64x8x8 -> 128x8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 128x4x4
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.classifier(x)
        return x

# 使用示例：
if __name__ == '__main__':
    # 测试模型
    model = create_model('resnet18', num_classes=10)
    print(model)
    
    # 测试前向传播
    dummy_input = torch.randn(2, 3, 32, 32)
    output = model(dummy_input)
    print(f"输出形状: {output.shape}")  # 应该是 [2, 10]