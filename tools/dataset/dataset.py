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

class DGM4_Dataset(Dataset):
    def __init__(self, config, ann_file, transform, max_words=30, is_train=True): 
        
        # self.root_dir = '../../datasets'       
        self.root_dir = './datasets'       
        self.ann = []
        # print(config['train_file'])
        # print('bbc' in config['train_file'])
        # print(ann_file)
        # print('bbc' in ann_file[0])
        # print(ann_file)
        if 'consistency' in ann_file:
            self.ann += json.load(open(ann_file,'r'))
        elif 'bbc' in ann_file or 'guardian' in ann_file or 'usa' in ann_file or 'washington'in ann_file:
            file = open(ann_file, 'r', encoding='utf-8')
            for line in file.readlines():
                data = json.loads(line)
                self.ann.append(data)
        else:
            self.ann += json.load(open(ann_file,'r'))

        if 'dataset_division' in config:
            self.ann = self.ann[:int(len(self.ann)/config['dataset_division'])]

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
        has_bbox = False
        try:
            x, y, w, h = self.get_bbox(ann['fake_image_box'])
            has_bbox = True
        except:
            fake_image_box = torch.tensor([0, 0, 0, 0], dtype=torch.float)

        do_hflip = False
        if self.is_train:
            if rand() < 0.5:
                # flipped applied
                image = hflip(image)
                do_hflip = True

            image = resize(image, [self.image_res, self.image_res], interpolation=Image.BICUBIC)
        image = self.transform(image)
            
        if has_bbox:
            # flipped applied
            if do_hflip:  
                x = (W - x) - w  # W is w0

            # resize applied
            x = self.image_res / W * x
            w = self.image_res / W * w
            y = self.image_res / H * y
            h = self.image_res / H * h

            center_x = x + 1 / 2 * w
            center_y = y + 1 / 2 * h

            fake_image_box = torch.tensor([center_x / self.image_res, 
                        center_y / self.image_res,
                        w / self.image_res, 
                        h / self.image_res],
                        dtype=torch.float)

        label = ann['fake_cls']
        caption = pre_caption(ann['text'], self.max_words)
        fake_text_pos = ann['fake_text_pos']

        fake_text_pos_list = torch.zeros(self.max_words)

        for i in fake_text_pos:
            if i<self.max_words:
                fake_text_pos_list[i]=1
        
        
        batch_data={
            'image': image,
            'label': label,
            'text': caption,
            'itm_labels':  0 if "orig" in label else 1 ,
            'itm_img_labels': 1 if "face" in label else 0 ,
            'itm_text_labels': 1 if "text" in label else 0 ,
            'fake_image_box': fake_image_box,
            'fake_text_pos': fake_text_pos_list,
            'W': W,
            'H': H,
            'idx': ann['id'],
            'image_path': image_dir_all,
        }
    
        return batch_data
    
        # return image, label, caption, fake_image_box, fake_text_pos_list, W, H, ann['id']
    
class Weibo_Dataset(Dataset):
    def __init__(self, config, ann_file, transform, max_words=30, is_train=True): 
        
        # self.root_dir = '../../datasets'       
        self.root_dir = './datasets/weibo'       
        self.ann = []
        # print(config['train_file'])
        # print('bbc' in config['train_file'])
        # print(ann_file)
        # print('bbc' in ann_file[0])
        # if 'test'in ann_file[0]:
        # for f in ann_file:
        #     file = open(f, 'r', encoding='utf-8')
        #     for line in file.readlines():
        #         data = json.loads(line)
        #         self.ann.append(data)
        # else:
        print(ann_file)

        self.ann += json.load(open(ann_file,'r'))

        if 'dataset_division' in config:
            self.ann = self.ann[:int(len(self.ann)/config['dataset_division'])]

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
        has_bbox = False

        fake_image_box = torch.tensor([0, 0, 0, 0], dtype=torch.float)

        do_hflip = False
        if self.is_train:
            if rand() < 0.5:
                # flipped applied
                image = hflip(image)
                do_hflip = True

            image = resize(image, [self.image_res, self.image_res], interpolation=Image.BICUBIC)
        image = self.transform(image)
            
        if has_bbox:
            # flipped applied
            if do_hflip:  
                x = (W - x) - w  # W is w0

            # resize applied
            x = self.image_res / W * x
            w = self.image_res / W * w
            y = self.image_res / H * y
            h = self.image_res / H * h

            center_x = x + 1 / 2 * w
            center_y = y + 1 / 2 * h

            fake_image_box = torch.tensor([center_x / self.image_res, 
                        center_y / self.image_res,
                        w / self.image_res, 
                        h / self.image_res],
                        dtype=torch.float)

        label = ann['fake_cls']
        caption = pre_caption(ann['text'], self.max_words)
        fake_text_pos = []

        fake_text_pos_list = torch.zeros(self.max_words)

        for i in fake_text_pos:
            if i<self.max_words:
                fake_text_pos_list[i]=1
        
                
        batch_data={
            'image': image,
            'label': label,
            'text': caption,
            'itm_labels':  0 if "orig" in label else 1 ,
            'itm_img_labels': 0 if "orig" in label else 1  ,
            'itm_text_labels': 0 if "orig" in label else 1  ,
            'fake_image_box': fake_image_box,
            'fake_text_pos': fake_text_pos_list,
            'W': W,
            'H': H,
        }
    
        return batch_data
    
import pickle
import pandas as pd
from torchvision.transforms.functional import to_pil_image

class Weibo21_Dataset(Dataset):
    def __init__(self, config, ann_file, transform, max_words=30, is_train=True): 
    # def __init__(self, config, ann_file, transform, max_words=30, is_train=True): 
        
        # self.root_dir = '../../datasets'       
        self.root_dir = './datasets/weibo21/data'    

        self.ann = []
        print(ann_file)
        self.ann += json.load(open(ann_file,'r'))
        if 'train' in ann_file:
            img_files = "datasets/weibo21/data/train_loader.pkl"
        elif 'test' in ann_file:
            img_files = "datasets/weibo21/data/test_loader.pkl"
        else:
            assert("weibo21 annfile path error!")

        if 'dataset_division' in config:
            self.ann = self.ann[:int(len(self.ann)/config['dataset_division'])]
        with open(img_files, 'rb') as file:
            self.img_data = pickle.load(file)
        self.transform = transform
        self.max_words = 100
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
        image = self.img_data[index]    
        
        C, W, H = image.shape
        has_bbox = False

        fake_image_box = torch.tensor([0, 0, 0, 0], dtype=torch.float)

        do_hflip = False
        if self.is_train:
            if rand() < 0.5:
                # flipped applied
                image = hflip(image)
                do_hflip = True

            image = resize(image, [self.image_res, self.image_res], interpolation=Image.BICUBIC)
        image = to_pil_image(image)
        image = self.transform(image)
            

        label = ann['fake_cls']
        caption = pre_caption(ann['text'], self.max_words)
        fake_text_pos = []
        fake_text_pos_list = torch.zeros(self.max_words)

        for i in fake_text_pos:
            if i<self.max_words:
                fake_text_pos_list[i]=1
        
        batch_data={
            'image': image,
            'label': label,
            'text': caption,
            'itm_labels':  0 if "orig" in label else 1,
            'itm_img_labels': 0 if "orig" in label else 1,
            'itm_text_labels': 0 if "orig" in label else 1,
            'fake_image_box': fake_image_box,
            'fake_text_pos': fake_text_pos_list,
            'W': W,
            'H': H,
        }
    
        return batch_data
    
class MFC_Dataset(Dataset):
    def __init__(self, config, ann_file, transform, max_words=30, is_train=True): 
             
        self.root_dir = './datasets/MFC'       
        self.ann = []

        self.ann += json.load(open(ann_file,'r'))

        if 'dataset_division' in config:
            self.ann = self.ann[:int(len(self.ann)/config['dataset_division'])]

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
        has_bbox = False

        fake_image_box = torch.tensor([0, 0, 0, 0], dtype=torch.float)

        do_hflip = False
        if self.is_train:
            if rand() < 0.5:
                # flipped applied
                image = hflip(image)
                do_hflip = True

            image = resize(image, [self.image_res, self.image_res], interpolation=Image.BICUBIC)
        image = self.transform(image)
            
        if has_bbox:
            # flipped applied
            if do_hflip:  
                x = (W - x) - w  # W is w0

            # resize applied
            x = self.image_res / W * x
            w = self.image_res / W * w
            y = self.image_res / H * y
            h = self.image_res / H * h

            center_x = x + 1 / 2 * w
            center_y = y + 1 / 2 * h

            fake_image_box = torch.tensor([center_x / self.image_res, 
                        center_y / self.image_res,
                        w / self.image_res, 
                        h / self.image_res],
                        dtype=torch.float)

        label = ann['fake_cls']
        # print(ann)
        caption = pre_caption(ann['text'], self.max_words)
        fake_text_pos = []

        fake_text_pos_list = torch.zeros(self.max_words)

        for i in fake_text_pos:
            if i<self.max_words:
                fake_text_pos_list[i]=1
        
                
        batch_data={
            'image': image,
            'label': label,
            'text': caption,
            'itm_labels':  0 if "orig" in label else 1 ,
            'itm_img_labels': 0 if "orig" in label else 1,
            'itm_text_labels': 0 if "orig" in label else 1,
            'fake_image_box': fake_image_box,
            'fake_text_pos': fake_text_pos_list,
            'W': W,
            'H': H,
        }
    
        return batch_data
    
