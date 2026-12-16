from torch import nn
from torchvision import models, transforms


class SimpleCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(3),
            nn.Flatten(), nn.Linear(1152, classes)
        )

    def forward(self, images):
        return self.network(images)


def build_model(name, classes, pretrained=False):
    if name == 'cnn':
        return SimpleCNN(classes)
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.last_channel, classes)
    return model


def image_transform():
    return transforms.Compose([
        transforms.Resize((160, 160)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
