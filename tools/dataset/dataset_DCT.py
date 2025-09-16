from distutils.command.config import config
import json
import os
import random

from torch.utils.data import Dataset
import torch
from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

from .utils import pre_caption
import os
from torchvision.transforms.functional import hflip, resize

import math
import random
from random import random as rand
import numpy as np
from scipy.fftpack import fft, dct
from torchvision import transforms
import torch.nn.functional as F

def process_dct_img(img):
    img = img.numpy()  # size = [1, 224, 224]
    height = img.shape[1]
    width = img.shape[2]
    # print('height:{}'.format(height))
    N = 8
    step = int(height / N)  # 28

    dct_img = np.zeros((1, N * N, step * step, 1), dtype=np.float32)  # [1,64,784,1]
    fft_img = np.zeros((1, N * N, step * step, 1))
    # print('dct_img:{}'.format(dct_img.shape))

    i = 0
    for row in np.arange(0, height, step):
        for col in np.arange(0, width, step):
            block = np.array(img[:, row:(row + step), col:(col + step)], dtype=np.float32)
            # print('block:{}'.format(block.shape))
            block1 = block.reshape(-1, step * step, 1)  # [batch_size,784,1]
            dct_img[:, i, :, :] = dct(block1)  # [batch_size, 64, 784, 1]

            i += 1

    # for i in range(64):
    fft_img[:, :, :, :] = fft(dct_img[:, :, :, :]).real  # [batch_size,64, 784,1]

    fft_img = torch.from_numpy(fft_img).float()  # [batch_size, 64, 784, 1]
    new_img = F.interpolate(fft_img, size=[250, 1])  # [batch_size, 64, 250, 1]
    new_img = new_img.squeeze(0).squeeze(-1)  # torch.size = [64, 250]

    return new_img


transform_dct = transforms.Compose(
            [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.mean(dim=0, keepdim=True))  # Convert RGB to Grayscale
             ])

transform_vgg = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.454], [0.282])  # Update normalization for single channel
        ])

class DGM4_frequncy_Dataset(Dataset):
    def __init__(self, config, ann_file, transform, max_words=30, is_train=True): 
        
        # self.root_dir = '../../datasets'       
        self.root_dir = './datasets'       
        self.ann = []
        # for f in ann_file:
        #     self.ann += json.load(open(f,'r'))
        # if 'dataset_division' in config:
        #     self.ann = self.ann[:int(len(self.ann)/config['dataset_division'])]
        if 'bbc' in ann_file[0] or 'guardian' in ann_file[0] or 'usa' in ann_file[0] or 'washington'in ann_file[0]:
            for f in ann_file:
                file = open(f, 'r', encoding='utf-8')
                for line in file.readlines():
                    data = json.loads(line)
                    self.ann.append(data)
        else:
            for f in ann_file:
                self.ann += json.load(open(f,'r'))
        self.transform = transform
        self.max_words = max_words
        self.image_res = config['image_res']

        self.is_train = is_train
        
    def __len__(self):
        return len(self.ann)

    def get_bbox(self, bbox):
        xmin, ymin, xmax, ymax = bbox
        w = xmax - xmin
        h = ymax - ymin
        return int(xmin), int(ymin), int(w), int(h)    

    def __getitem__(self, index):    
        
        ann = self.ann[index]
        img_dir = ann['image']    
        image_dir_all = f'{self.root_dir}/{img_dir}'

        try:
            image = Image.open(image_dir_all).convert('RGB')   
        except Warning:
            raise ValueError("### Warning: fakenews_dataset Image.open")   
                         
        W, H = image.size
 
        fake_image_box = torch.tensor([0, 0, 0, 0], dtype=torch.float)

        do_hflip = False
        if self.is_train:
            if rand() < 0.5:
                # flipped applied
                image = hflip(image)
                do_hflip = True

            image = resize(image, [self.image_res, self.image_res], interpolation=Image.BICUBIC)
        
        dct_img = transform_dct(image)
        dct_img = process_dct_img(dct_img)
        image = transform_vgg(image)
            
        label = ann['fake_cls']
        caption = pre_caption(ann['text'], self.max_words)
        fake_text_pos = ann['fake_text_pos']

        fake_text_pos_list = torch.zeros(self.max_words)

        for i in fake_text_pos:
            if i<self.max_words:
                fake_text_pos_list[i]=1
            
        return image, label, caption, fake_image_box, fake_text_pos_list, W, H, dct_img
