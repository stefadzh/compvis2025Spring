import os
import torch
import torchvision
import numpy     as np
import torch.nn as nn
import torch.optim    as optim

from torch.utils.data import DataLoader
from torchvision import transforms

from PIL import Image
from tqdm import tqdm

IMG_HEIGHT  = 256
IMG_WIDTH   = 512

NUM_CLASSES  = 20
BATCH_SIZE   = 2
EPOCHS       = 50

CITYSCAPES_PATH = r"C:\Users\moa223\Desktop\CV_Project\data\cityscapes"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(DEVICE)

def convert_label(label):
    # maybe this funtion just maps labels to smaler classes
    label = np.array( label )
    label[ label == 255 ] = 19
    label[ label > 19 ] = 0
    return Image.fromarray( label.astype(np.uint8) )

class CityscapesDataset( torch.utils.data.Dataset ):

    def __init__(self , image_dir , label_dir , transform = None ):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.images = []

        for root , _ , files in os.walk(image_dir):
            for f in files:
                if f.endswith("_leftImg8bit.png"):
                    self.images.append( os.path.join(root , f) )

    def __len__(self):
        return len( self.images )

    def __getitem__(self , idx ):
        img_path = self.images[idx]

        label_path = img_path.replace("leftImg8bit", "gtFine").replace("_gtFine.png", "_gtFine_labelIds.png")

        # load image and maybe fix the size
        image = Image.open( img_path ).convert("RGB").resize( (IMG_WIDTH , IMG_HEIGHT) )

        label = Image.open( label_path )

        label = convert_label( label )

        if self.transform:
            image = self.transform( image )

        label = torch.from_numpy( np.array(label) ).long()

        return image , label

class DilatedCNN( nn.Module ):

    def __init__(self , num_classes):
        super( DilatedCNN , self ).__init__()

        # encoder with dilate convs not using pooling tho
        self.encoder = nn.Sequential(
            nn.Conv2d(3,16,kernel_size=3,padding=1,dilation=1), nn.ReLU(),
            nn.Conv2d(16,32,kernel_size=3,padding=2,dilation=2), nn.ReLU(),
            nn.Conv2d(32,64,kernel_size=3,padding=4,dilation=4), nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64,32,kernel_size=2,stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32,16,kernel_size=2,stride=2), nn.ReLU(),
            nn.Conv2d(16,num_classes,kernel_size=1)
        )

    def forward(self,x):
        # foward pass thru encoder-decoder
        x = self.encoder(x)
        x = self.decoder(x)
        return x

transform = transforms.Compose([ transforms.ToTensor() ])

train_dataset = CityscapesDataset(
    os.path.join(CITYSCAPES_PATH, "leftImg8bit/train"),
    os.path.join(CITYSCAPES_PATH, "gtFine/train"),
    transform = transform
)

train_loader = DataLoader(
    train_dataset, 
    batch_size = BATCH_SIZE, 
    shuffle = True
)

model = DilatedCNN( NUM_CLASSES ).to( DEVICE )

criterion = nn.CrossEntropyLoss( ignore_index = 19 )

optimizer = optim.Adam( model.parameters() , lr = 1e-3 )

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0.0

    for imgs , labels in tqdm( train_loader ):

        # move to devic (cuda or cpu)
        imgs   = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(imgs)

        # calc the loss
        loss = criterion(outputs , labels)

        loss.backward()

        optimizer.step()

        running_loss = running_loss + loss.item()

    print( "Epoch", epoch+1 , "/" , EPOCHS , ", Loss:" , running_loss / len(train_loader) )

torch.save( model.state_dict() , "simple_dilated_cnn_cityscapes.pth" )

import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

def visualize_predictions(model , dataset , num_samples = 3 , save_dir = r"C:\\Users\\moa223\\Desktop\\CV_Project\\SimpleCNN"):

    os.makedirs( save_dir , exist_ok = True )

    model.eval()

    with torch.no_grad():

        for i in range( num_samples ):

            # get img and lbl
            img , label = dataset[i]

            img_input = img.unsqueeze(0).to(DEVICE)

            output = model( img_input )

            # not sure if squeeze is safe here?
            pred = torch.argmax( output.squeeze() , dim = 0 ).cpu().numpy()

            img_np = TF.to_pil_image( img )
            label_np = label.numpy()

            fig , axs = plt.subplots(1,3,figsize=(12 , 4))

            axs[0].set_title("Input Image")
            axs[0].imshow( img_np )
            axs[0].axis("off")

            axs[1].set_title("Ground Truth")
            axs[1].imshow(label_np, cmap='tab20', vmin=0, vmax=NUM_CLASSES-1)
            axs[1].axis("off")

            axs[2].set_title("Prediction")
            axs[2].imshow(pred, cmap='tab20', vmin=0, vmax=NUM_CLASSES-1)
            axs[2].axis("off")

            plt.tight_layout()

            save_path = os.path.join(save_dir , f"dilated_sample_{i+1}.pdf")

            plt.savefig(save_path , dpi=300 , bbox_inches='tight')

            plt.close()

visualize_predictions( model , train_dataset , num_samples = 3 )

def compute_iou( pred , target , num_classes , ignore_index = 19 ):

    ious = []

    for cls in range(num_classes):

        if cls == ignore_index:
            continue

        pred_inds = ( pred == cls )
        target_inds = ( target == cls )

        # comput inter and union
        intersection = ( pred_inds & target_inds ).sum()
        union = ( pred_inds | target_inds ).sum()

        if union == 0:
            # maybe class not in either
            ious.append( float('nan') )
        else:
            ious.append( intersection / union )

    return np.nanmean( ious )

def evaluate_miou( model , dataset , num_samples = 100 ):

    model.eval()

    total_iou = []

    with torch.no_grad():

        for i in range( min(num_samples , len(dataset)) ):

            img , label = dataset[i]

            img_input = img.unsqueeze(0).to(DEVICE)

            output = model( img_input )

            pred = torch.argmax( output.squeeze() , dim = 0 ).cpu()

            iou = compute_iou( pred.numpy() , label.numpy() , num_classes = NUM_CLASSES )

            total_iou.append( iou )

    mean_iou = np.nanmean( total_iou )

    # final result outputed
    print( "\nMean IoU over", len(total_iou), "samples:" , round(mean_iou , 4) )

evaluate_miou( model , train_dataset , num_samples = 100 )
