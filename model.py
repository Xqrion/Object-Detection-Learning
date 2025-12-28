import torch
from torch import nn
from torchvision import transforms
from torchvision.models import vgg16

from yolo_dataset import YOLODataset

class XqrionModel(nn.Module):
    def __init__(self):
        super(XqrionModel, self).__init__()
        self.feature_extract = vgg16().features #只要了一个feature 作为我的backbone
        self.fc_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 14 * 14, 4096),
            nn.ReLU(),
            nn.Linear(4096, 1024),
            nn.ReLU(),
            nn.Linear(1024, 8)
        ) #相当于neck 和 head 结果8个，前四是位置信息，后四是分类

    def forward(self, x):
        x = self.feature_extract(x)
        x = self.fc_layer(x)
        return x


if __name__ == '__main__':
    model = XqrionModel()
    input = torch.randn(1, 3, 448, 448) #batch channel width height
    output = model(input)

    print(output.size())

    # dataset = YOLODataset(image_path='data/YOLO/train/images',
    #                       label_path='data/YOLO/train/labels',
    #                       transform=transforms.Compose([
    #                           transforms.ToTensor(),
    #                           transforms.Resize((512, 512))
    #                       ]))
    # image, label = dataset[0]
    # output = model(image)
    # print(output)

    # torch.onnx.export(model, image, 'onnx/xqrionact.onnx')
