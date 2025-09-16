# Info-Filter
This is the official implementation code repository for the Info-Filter paper.

<!-- The code will be released upon acceptance of the paper. -->

## 📌 Installation Guide

### 💡 1. Clone our repository

```
git clone https://github.com/Julien000/Info-Filter.git
cd Info-Filter
```

### ⚙️ Environment Setup

```
conda create -n Info-Filter python=3.8
conda activate Info-Filter 

pip install -r requirements.txt
```

## Downloading Datasets and Pre-trained Vision-Language Models

### Datasets

The datasets used in our experiments include: 

[Weibo：(https://pan.baidu.com/s/14qjQrJd10cZaCJ6FIgfpPQ)](https://pan.baidu.com/s/14qjQrJd10cZaCJ6FIgfpPQ), 

[Weibo21：(https://forms.office.com/Pages/ResponsePage.aspx?id=DQSIkWdsW0yxEjajBLZtrQAAAAAAAAAAAAO__Q4mnQlURFcxUTBYOEZSWEk1SFA2Q1BRRDhaOTRQQi4u)](https://forms.office.com/Pages/ResponsePage.aspx?id=DQSIkWdsW0yxEjajBLZtrQAAAAAAAAAAAAO__Q4mnQlURFcxUTBYOEZSWEk1SFA2Q1BRRDhaOTRQQi4u), 

[DGM4：(https://huggingface.co/datasets/rshaojimmy/DGM4)](https://huggingface.co/datasets/rshaojimmy/DGM4), 

[MFC：(https://huggingface.co/datasets/ShuhanXia/MMFakeBench)](https://huggingface.co/datasets/ShuhanXia/MMFakeBench).


### Pre-trained Vision-Language Models
The pre-trained visual language model used in our experiment.

CLIP-Base/ViT-16 : [https://huggingface.co/openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16)

Chinese-CLIP-Base/ViT-16 : [https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)

siglip-base-patch16-multilingual : [https://huggingface.co/google/siglip-base-patch16-256-multilingual](https://huggingface.co/google/siglip-base-patch16-256-multilingual)


### File Directory
```
├── ckpt
├── configs
│   ├── VLM
│   ├── base.yaml
│   ├── config_bert.json
│   └── model.yaml
├── datasets
│   ├── DGM4
│   ├── MFC
│   ├── weibo
│   └── weibo21
├── models
├── results
├── shell
│   ├── train.sh
│   └── test.sh
├── tools
└── train_test_main.py

```

## 🔨 Training

```
./shell/train.sh
```

## 🚀 Testing 
```
./shell/test.sh
```

Our Checkpoints in DGM4 datasets with CLIP-B/ViT-16 and SigLIP in [https://drive.google.com/drive/folders/1zgk8T8VwsEvlMMRRhoQmsoZjSJoQoYna?usp=drive_link](https://drive.google.com/drive/folders/1zgk8T8VwsEvlMMRRhoQmsoZjSJoQoYna?usp=drive_link)

## Acknowledgements

Info-Filter is based on [DGM4](https://github.com/rshaojimmy/MultiModal-DeepFake). It is also greatly inspired by the following outstanding contributions to the open-source community: [vibert]https://github.com/rabeehk/vibert), [FND-CLIP](https://github.com/zhouyangming/FND-CLIP-Fake-News-Detection?tab=readme-ov-file), and [MMFakeBench](https://github.com/liuxuannan/MMFakeBench).



