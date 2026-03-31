import os
import time
import logging
import json

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# basic settings
IMG_HEIGHT = 256
IMG_WIDTH = 512
NUM_CLASSES = 20
BATCH_SIZE = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CITYSCAPES_PATH = r"C:\Users\moa223\Desktop\CV_Project\data\cityscapes"
MODEL_PATH = r"C:\Users\moa223\Desktop\CV_Project\Saved_Models"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# reproducibility
torch.manual_seed(42)
np.random.seed(42)


def convert_label(label):
    arr = np.array(label)
    arr[arr == 255] = 19
    arr[arr > 19] = 0
    return Image.fromarray(arr.astype(np.uint8))


class CityscapesDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.images = [os.path.join(root, f)
                       for root, _, files in os.walk(image_dir)
                       for f in files if f.endswith("_leftImg8bit.png")]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label_path = img_path.replace("leftImg8bit", "gtFine") \
                           .replace("_gtFine.png", "_gtFine_labelIds.png")
        image = Image.open(img_path).convert("RGB") \
                     .resize((IMG_WIDTH, IMG_HEIGHT))
        label = Image.open(label_path).resize((IMG_WIDTH, IMG_HEIGHT), Image.NEAREST)
        label = convert_label(label)

        if self.transform:
            image = self.transform(image)
        label = torch.from_numpy(np.array(label)).long()
        return image, label


transform = transforms.Compose([
    transforms.ToTensor(),
])

dataset = CityscapesDataset(
    os.path.join(CITYSCAPES_PATH, "leftImg8bit/train"), 
    transform=transform
)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(),
            nn.Conv2d(16, num_classes, 1),
        )

    def forward(self, x):
        x = self.encoder(x)
        return self.decoder(x)


class DilatedCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, dilation=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=4, dilation=4), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(),
            nn.Conv2d(16, num_classes, 1),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return nn.functional.interpolate(x, size=(IMG_HEIGHT, IMG_WIDTH), 
                                         mode='bilinear', align_corners=False)


class VGG16_Dilated(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        vgg = models.vgg16_bn(pretrained=False)
        features = list(vgg.features.children())
        for layer in features:
            if isinstance(layer, nn.MaxPool2d):
                layer.stride = (1, 1)
                layer.padding = (1, 1)
            elif isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
                layer.dilation = (2, 2)
                layer.padding = (2, 2)
                layer.stride = (1, 1)
        self.encoder = nn.Sequential(*features[:33])
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 2, stride=2), nn.ReLU(),
            nn.Conv2d(128, num_classes, 1),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return nn.functional.interpolate(x, size=(IMG_HEIGHT, IMG_WIDTH), 
                                         mode='bilinear', align_corners=False)


def compute_iou(pred, target, num_classes, ignore_index=19):
    ious = []
    for cls in range(num_classes):
        if cls == ignore_index:
            continue
        pred_inds = (pred == cls)
        target_inds = (target == cls)
        inter = (pred_inds & target_inds).sum()
        uni = (pred_inds | target_inds).sum()
        ious.append(inter / uni if uni else float('nan'))
    return np.nanmean(ious)


def evaluate_model(model, dataset, num_samples=100):
    model.eval()
    total = []
    for idx in tqdm(range(min(num_samples, len(dataset))), 
                    desc="Eval samples", leave=False):
        img, lbl = dataset[idx]
        inp = img.unsqueeze(0).to(DEVICE)
        out = model(inp)
        pred = torch.argmax(out.squeeze(), dim=0).cpu().numpy()
        iou = compute_iou(pred, lbl.numpy(), NUM_CLASSES)
        total.append(iou)
    return np.nanmean(total)


models_to_eval = {
    "SimpleCNN": ("simple_cnn_cityscapes.pth", SimpleCNN(NUM_CLASSES)),
    "DilatedCNN": ("dilated_cnn_cityscapes.pth", DilatedCNN(NUM_CLASSES)),
    "VGG16_Dilated": ("vgg16_dilated_cityscapes.pth", VGG16_Dilated(NUM_CLASSES)),
}

results = {}
for name, (fname, model) in models_to_eval.items():
    logger.info(f"Loading {name}")
    path = os.path.join(MODEL_PATH, fname)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    miou = evaluate_model(model, dataset)
    results[name] = miou
    logger.info(f"{name} Mean IoU: {miou:.4f}")

# Save metrics to file
with open('evaluation_results.json', 'w') as f:
    json.dump(results, f)
logger.info("Results saved to evaluation_results.json")
