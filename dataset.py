import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class RetinaOCTDataset(Dataset):
    def __init__(self, root_normal, root_cnv, transform=None):
        self.root_normal = root_normal
        self.root_cnv = root_cnv
        self.transform = transform

        self.normal_images = os.listdir(root_normal)
        self.cnv_images = os.listdir(root_cnv)

        # Dataset length is the larger of the two classes; smaller class wraps around
        self.length_dataset = max(len(self.normal_images), len(self.cnv_images))
        self.normal_len = len(self.normal_images)
        self.cnv_len = len(self.cnv_images)

    def __len__(self):
        return self.length_dataset

    def __getitem__(self, index):
        normal_img_name = self.normal_images[index % self.normal_len]
        cnv_img_name = self.cnv_images[index % self.cnv_len]

        normal_path = os.path.join(self.root_normal, normal_img_name)
        cnv_path = os.path.join(self.root_cnv, cnv_img_name)

        normal_img = np.array(Image.open(normal_path).convert("RGB"))
        cnv_img = np.array(Image.open(cnv_path).convert("RGB"))

        if self.transform:
            # Apply transforms independently to handle different image sizes
            # and decouple augmentations between the two domains
            normal_img = self.transform(image=normal_img)["image"]
            cnv_img = self.transform(image=cnv_img)["image"]

        return normal_img, cnv_img
