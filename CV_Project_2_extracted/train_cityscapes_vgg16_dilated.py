import os

# not sure if I need this now, used it before
# import torch
# torch.cuda.empty_cache()

import torch
import torchvision
import numpy     as np
import torch.nn  as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import transforms, models

from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

IMG_HEIGHT   = 256
IMG_WIDTH    = 512
NUM_CLASSES  = 20
BATCH_SIZE   = 2
EPOCHS       = 5

# torch.cuda.empty_cache()  # maybe for clearing gpu memory, not sure

CITYSCAPES_PATH = r"C:\\Users\\moa223\\Desktop\\CV_Project\\data\\cityscapes"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print( DEVICE )

def convert_label(label):
    # turn the label to np, then fix ids (ignore stuff over 19)
    label = np.array(label)
    label[ label == 255 ] = 19
    label[ label > 19 ] = 0
    return Image.fromarray(label.astype(np.uint8))

class CityscapesDataset(torch.utils.data.Dataset):

    def __init__(self, image_dir , label_dir , transform = None ):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.images = []

        # geting all the image paths from subfolders
        for root , _ , files in os.walk(image_dir):
            for f in files:
                if f.endswith("_leftImg8bit.png"):
                    self.images.append( os.path.join(root , f) )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]

        label_path = img_path.replace("leftImg8bit", "gtFine").replace("_gtFine.png", "_gtFine_labelIds.png")

        # loading image and resizing to match input size
        image = Image.open(img_path).convert("RGB").resize((IMG_WIDTH , IMG_HEIGHT))

        # resized the label too (bilinr maybe better?)
        label = Image.open(label_path).resize((IMG_WIDTH , IMG_HEIGHT), Image.NEAREST)

        label = convert_label(label)

        if self.transform:
            image = self.transform(image)

        label = torch.from_numpy( np.array(label) ).long()

        return image , label

class VGG16_Dilated(nn.Module):

    def __init__(self , num_classes):
        super(VGG16_Dilated, self).__init__()

        # loading vgg16 pretrained backbone
        vgg_pretrained = models.vgg16_bn( pretrained=True )

        features = list(vgg_pretrained.features.children())

        # change pooling + dilate convs (not 100% sure if correct here)
        for i , layer in enumerate(features):
            if isinstance(layer , nn.MaxPool2d):
                features[i] = nn.MaxPool2d(kernel_size=2, stride=1, padding=1)
            elif isinstance(layer , nn.Conv2d):
                if layer.kernel_size == (3,3):
                    layer.dilation = (2,2)
                    layer.padding  = (2,2)
                    layer.stride   = (1,1)

        # only taking first 33 layers of vgg
        self.encoder = nn.Sequential( *features[:33] )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512,256,2,stride=2), nn.ReLU(),
            nn.ConvTranspose2d(256,128,2,stride=2), nn.ReLU(),
            nn.Conv2d(128 , num_classes , kernel_size=1)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)

        # upsample to match label shape (otherwise crash)
        x = nn.functional.interpolate(x, size=(IMG_HEIGHT, IMG_WIDTH), mode='bilinear', align_corners=False)

        return x

transform = transforms.Compose([ transforms.ToTensor() ])

train_dataset = CityscapesDataset(
    os.path.join(CITYSCAPES_PATH, "leftImg8bit/train"),
    os.path.join(CITYSCAPES_PATH, "gtFine/train"),
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

model = VGG16_Dilated( NUM_CLASSES ).to(DEVICE)

criterion = nn.CrossEntropyLoss(ignore_index=19)

# using adam but maybe try sgd later
optimizer = optim.Adam( model.parameters(), lr = 1e-4 )

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0.0

    for imgs , labels in tqdm(train_loader):
        # move img and label to device
        imgs   = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(imgs)

        # compute los
        loss = criterion(outputs , labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss / len(train_loader)}")

torch.save( model.state_dict() , "vgg16_dilated_cityscapes.pth" )

def visualize_predictions(model, dataset, num_samples=3, save_dir=r"C:\\Users\\moa223\\Desktop\\CV_Project\\SimpleCNN"):

    os.makedirs(save_dir , exist_ok=True)

    model.eval()

    with torch.no_grad():
        for i in range(num_samples):

            # just get one sample from dataset
            img , label = dataset[i]

            img_input = img.unsqueeze(0).to(DEVICE)

            output = model(img_input)

            # get predicted class per pixel
            pred = torch.argmax(output.squeeze(), dim=0).cpu().numpy()

            img_np = TF.to_pil_image(img)
            label_np = label.numpy()

            fig, axs = plt.subplots(1,3,figsize=(12,4))

            axs[0].set_title("Input Image")
            axs[0].imshow(img_np)
            axs[0].axis("off")

            axs[1].set_title("Ground Truth")
            axs[1].imshow(label_np, cmap='tab20', vmin=0, vmax=NUM_CLASSES-1)
            axs[1].axis("off")

            axs[2].set_title("Prediction")
            axs[2].imshow(pred, cmap='tab20', vmin=0, vmax=NUM_CLASSES-1)
            axs[2].axis("off")

            plt.tight_layout()

            save_path = os.path.join(save_dir, f"vgg16_dilated_sample_{i+1}.pdf")

            plt.savefig(save_path, dpi=300, bbox_inches='tight')

            plt.close()

visualize_predictions(model, train_dataset, num_samples=3)

def compute_iou(pred , target , num_classes , ignore_index = 19):

    ious = []

    for cls in range(num_classes):

        if cls == ignore_index:
            continue

        # get masks
        pred_inds = (pred == cls)
        target_inds = (target == cls)

        # intesection + union
        intersection = (pred_inds & target_inds).sum()
        union = (pred_inds | target_inds).sum()

        if union == 0:
            ious.append(float('nan'))  # if not in either maybe?
        else:
            ious.append(intersection / union)

    return np.nanmean(ious)

def evaluate_miou(model, dataset, num_samples=100):

    model.eval()
    total_iou = []

    with torch.no_grad():

        for i in range(min(num_samples, len(dataset))):

            img , label = dataset[i]

            img_input = img.unsqueeze(0).to(DEVICE)

            output = model(img_input)

            pred = torch.argmax(output.squeeze(), dim=0).cpu()

            iou = compute_iou(pred.numpy(), label.numpy(), num_classes=NUM_CLASSES)

            total_iou.append(iou)

    mean_iou = np.nanmean(total_iou)

    print(f"\nMean IoU over {len(total_iou)} samples: {mean_iou:.4f}")

evaluate_miou(model, train_dataset, num_samples=100)
