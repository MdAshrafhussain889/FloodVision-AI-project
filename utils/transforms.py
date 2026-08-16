import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
import numpy as np
from PIL import Image


def get_classifier_transforms(img_size=224):
    train_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, val_transform


class SegTrainTransform:
    def __init__(self, img_size=384):
        self.img_size = img_size

    def __call__(self, image, mask):
        image = TF.resize(image, (self.img_size, self.img_size), interpolation=T.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image = TF.rotate(image, angle, fill=0)
            mask = TF.rotate(mask, angle, fill=0)
        image = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05)(image)
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        mask_arr = np.array(mask, dtype=np.float32)
        mask_arr = (mask_arr > 127.5).astype(np.float32)
        mask = torch.tensor(mask_arr, dtype=torch.float32)
        return image, mask


class SegValTransform:
    def __init__(self, img_size=384):
        self.img_size = img_size

    def __call__(self, image, mask):
        image = TF.resize(image, (self.img_size, self.img_size), interpolation=T.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        mask_arr = np.array(mask, dtype=np.float32)
        mask_arr = (mask_arr > 127.5).astype(np.float32)
        mask = torch.tensor(mask_arr, dtype=torch.float32)
        return image, mask


def get_segmentation_transforms(img_size=384):
    return SegTrainTransform(img_size), SegValTransform(img_size)


def get_class_weight(labels):
    counts = np.bincount(labels)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(counts)
    return torch.tensor(weights, dtype=torch.float32)
