import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class YOLODataset(Dataset):
    """YOLO dataset class"""
    def __init__(self, image_path, label_path, transform=None):
        self.image_path = image_path
        self.label_path = label_path
        self.transform = transform

        self.image_names = os.listdir(image_path)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        image_path = os.path.join(self.image_path, image_name)
        label_path = os.path.join(self.label_path, image_name)
        image = Image.open(image_path).convert('RGB')
        label_name = image_name.split('.')[0] + '.txt'
        label_path = os.path.join(self.label_path, label_name)
        with open(label_path, 'r') as f:
            label_content = f.read()
        object_infos = label_content.strip().split('\n')
        target = []
        for object_info in object_infos:
            info_list = object_info.strip().split(' ')
            class_id = float(info_list[0])
            center_x = float(info_list[1])
            center_y = float(info_list[2])
            width = float(info_list[3])
            height = float(info_list[4])
            target.extend([class_id, center_x, center_y, width, height])
        target = torch.tensor(target)
        if self.transform:
            image = self.transform(image)

        return image, target


if __name__ == '__main__':
    dataset = YOLODataset(image_path='data/YOLO/train/images', label_path='data/YOLO/train/labels', transform=transforms.ToTensor())
    print(len(dataset))
    print(dataset[0])