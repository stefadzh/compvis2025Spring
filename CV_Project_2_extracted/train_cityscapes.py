# -*- coding: utf-8 -*- 
"""

    A small project for semantic segmentation (Cityscapes)
    Note: Not the best code, just trying things out

    @author: Mohammadamin Alibakhshi
"""

import os
import torch
import torchvision
import numpy   as np
import torch.nn      as nn
import torch.optim    as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm


# ===========
# Some Params (maybe should make these args later?)
# ===========

IMG_HEIGHT  = 256
IMG_WIDTH = 512
# NOTE: This is kinda simplified... cityscapes has more
NUM_CLASSES = 20     
BATCH_SIZE=2
EPOCHS   = 50

CITYSCAPES_PATH = r"C:\Users\moa223\Desktop\CV_Project\data\cityscapes"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



# ============
# Label Mapper (not sure if the mapping is ideal, tbh)
# ============

def convert_label(label):
# convert to numpy first
    label  = np.array(label)    
# mark the ignored stuff      
    label[ label == 255 ] = 19 
 # just zero out anything we don't use        
    label[ label > 19 ] = 0           
    return Image.fromarray(label.astype(np.uint8))



# ============
# Custom Dataset class for Cityscapes
# ============
class CityscapesDataset(torch.utils.data.Dataset):

    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir=image_dir
        self.label_dir = label_dir
        self.transform   = transform
        self.images = []

        # Load file names
        for root, _, files in os.walk(image_dir):
            for f in files:
                if f.endswith("_leftImg8bit.png"):
                    self.images.append( os.path.join(root, f) )


    def __len__(self):
        return len(self.images)


    def __getitem__(self, idx):
        img_path = self.images[idx]

        # auto-generate the label path
        label_path = img_path.replace("leftImg8bit", "gtFine").replace("_gtFine.png", "_gtFine_labelIds.png")

        #
        image = Image.open(img_path).convert("RGB")
        image = image.resize( (IMG_WIDTH, IMG_HEIGHT) )

        label = Image.open(label_path)
        label = label.resize((IMG_WIDTH , IMG_HEIGHT), Image.NEAREST)

        label = convert_label(label)

        if self.transform:
            image = self.transform(image)

        label = torch.from_numpy(np.array(label)).long()

        return image, label



# ============
# CNN Architecture —\
# ============
class SimpleCNN( nn.Module ):
    
    def __init__(self, num_classes):
        super(SimpleCNN , self).__init__()

        # maybe should try deeper later?
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3 , padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16 , 32 , 3 , padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(),
            nn.Conv2d(16, num_classes, 1)      # logits output, no softmax
        )

    def forward(self,x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x



# ============
# Data loading (only doing train for now)
# ============
transform = transforms.Compose([
    transforms.ToTensor()   
])

train_dataset = CityscapesDataset(
        os.path.join(CITYSCAPES_PATH , "leftImg8bit/train"),
        os.path.join(CITYSCAPES_PATH , "gtFine/train"),
        transform = transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)


# ============
# Setup model & training tools
# ============
model = SimpleCNN( NUM_CLASSES ).to( DEVICE )
criterion = nn.CrossEntropyLoss( ignore_index = 19 )
optimizer = optim.Adam( model.parameters(), lr =   1e-3 )


# ============
# Training loop (commented out for now)
# ============
# for epoch in range(EPOCHS):
#     model.train()
#     running_loss = 0.0
#     for imgs , labels in tqdm(train_loader):
#         imgs = imgs.to(DEVICE)
#         labels = labels.to(DEVICE)
#         optimizer.zero_grad()
#         outputs = model(imgs)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()
#         running_loss += loss.item()
#     
#     print("Epoch ", epoch+1, "/", EPOCHS , "Loss:", running_loss / len(train_loader))
# 
# torch.save(model.state_dict(), "simple_cnn_cityscapes.pth")



#%%
# Visualizations — just saving PDFs for now
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

def visualize_predictions(model, dataset, num_samples=3, save_dir=r"C:\Users\moa223\Desktop\CV_Project\SimpleCNN"):

    import os
    os.makedirs(save_dir , exist_ok=True)

    model.eval()
    with torch.no_grad():
        for i in range(num_samples):
            img , label = dataset[i]
            img_input = img.unsqueeze(0).to(DEVICE)
            output = model(img_input)

            pred = torch.argmax(output.squeeze(), dim=0).cpu().numpy()

            img_np = TF.to_pil_image(img)
            label_np = label.numpy()

            fig , axs = plt.subplots(1,3, figsize=(12 , 4))

            axs[0].imshow(img_np)
            axs[0].set_title("Input Image")
            axs[0].axis("off")

            axs[1].imshow(label_np , cmap='tab20', vmin=0, vmax=NUM_CLASSES-1)
            axs[1].set_title("Ground Truth")
            axs[1].axis("off")

            axs[2].imshow(pred , cmap='tab20', vmin=0, vmax=NUM_CLASSES-1)
            axs[2].set_title("Prediction")
            axs[2].axis("off")

            plt.tight_layout()
            plt.savefig( os.path.join(save_dir, f"sample_{i+1}.pdf"), dpi=300, bbox_inches='tight' )
            plt.close()



visualize_predictions(model, train_dataset, num_samples = 3)


#%%
# Evaluation code — mIoU, not pixel acc (yet)
def compute_iou(pred , target , num_classes , ignore_index=19):
    ious = []
    for cls in range(num_classes):
        if cls == ignore_index:
            continue

        pred_inds   = (pred == cls)
        target_inds = (target == cls)

        intersection = (pred_inds & target_inds).sum()
        union = (pred_inds | target_inds).sum()

        if union == 0:
            ious.append( float('nan') )     # no presence of this class
        else:
            ious.append( intersection / union )

    return np.nanmean(ious)       # skip NaNs in mean



def evaluate_miou(model, dataset, num_samples = 100):
    model.eval()
    total_iou = []

    with torch.no_grad():
        for i in range( min(num_samples , len(dataset)) ):
            img , label = dataset[i]
            img_input = img.unsqueeze(0).to(DEVICE)
            output = model(img_input)
            pred = torch.argmax( output.squeeze() , dim=0 ).cpu()
            
            # Could cache np version to avoid repeating this
            iou = compute_iou(pred.numpy(), label.numpy(), num_classes = NUM_CLASSES)
            total_iou.append(iou)

    mean_iou = np.nanmean(total_iou)
    print("\nMean IoU over", len(total_iou), "samples:", round(mean_iou,4))



evaluate_miou(model , train_dataset , num_samples=100)
