import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoProcessor, BlipModel, ChineseCLIPModel, CLIPModel, AutoModel\
, AlignModel, FlavaModel, SiglipProcessor, FlavaProcessor, BridgeTowerProcessor, BridgeTowerModel

# from models import VIB
from models.MLP_layer_factory import MLP_factory, build_LGX3
from models.VIB.VIB import VIB_model_factory
from torch.nn import CrossEntropyLoss
import numpy as np


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        
        self.q_linear = nn.Linear(dim, dim)
        self.k_linear = nn.Linear(dim, dim)
        self.v_linear = nn.Linear(dim, dim)
        self.out_linear = build_LGX3(dim, dim)
        
    def forward(self, X, Y):
        q=Y
        k, v = X, X
        if len(q.shape)>=3:
            ss,batch_size,c = q.shape
            q = q.view(ss*batch_size, c)
            k = k.view(ss*batch_size, c)
            v = v.view(ss*batch_size, c)
        num_heads = 4

        # Linear transformations
        q = self.q_linear(q)
        k = self.k_linear(k)
        v = self.v_linear(v)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, -1, num_heads, q.size(-1) // num_heads).transpose(1, 2)
        k = k.view(batch_size, -1, num_heads, k.size(-1) // num_heads).transpose(1, 2)
        v = v.view(batch_size, -1, num_heads, v.size(-1) // num_heads).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        attn = torch.softmax(scores, dim=-1)
        
        context = torch.matmul(attn, v)
        
        # Reshape and final linear transformation
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, context.size(-1) * num_heads)

        z = self.out_linear(context)

        return z.view(ss, batch_size, -1)

class ConcatFusion(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, X, Y):
        if len(X.shape)<3:
            return torch.concat((X,Y), dim=1)
        else:
            return torch.concat((X,Y), dim=2)

def ALign_Loss(image_features, text_features, logit_scale):
    device = image_features.device
    if len(image_features.shape)>2:
        image_features = image_features.mean(dim=0)
        text_features = text_features.mean(dim=0)
    logits_per_image = image_features @ text_features.T
    logits_per_text = text_features @ image_features.T
    labels = torch.arange(logits_per_image.shape[0], device=device, dtype=torch.long)
    total_loss = (
        F.cross_entropy(logit_scale * logits_per_image, labels) + F.cross_entropy(logit_scale * logits_per_text, labels)
    ) / 2

    return total_loss
       
# self.logit_scale = torch.nn.Parameter(torch.ones([]) * init_logit_scale)

class BaseModel(nn.Module):
    def __init__(self, 
                 args = None, 
                 config = None,
                 **kwargs,
                 ):
        super().__init__()
        
        self.args = args
        self.config = config
        self.mm_processor = AutoProcessor.from_pretrained(args.txt_encoder)

        self.not_do_rescale=True
        self.input_dim = 512
        self.token_max_length=70
        if "chinese" in args.txt_encoder:
            self.encoder_model = ChineseCLIPModel.from_pretrained(args.txt_encoder)        
        elif 'clip' in args.txt_encoder:
            self.encoder_model = CLIPModel.from_pretrained(args.txt_encoder)
        elif 'bridge' in args.txt_encoder:
            # self.mm_processor = BridgeTowerProcessor.from_pretrained(args.txt_encoder)
            self.encoder_model = BridgeTowerModel.from_pretrained(args.txt_encoder)
            # 这个代码有个bug ，processor 只能处理单张图像，
        elif 'siglip' in  args.txt_encoder:
            self.encoder_model = AutoModel.from_pretrained(args.txt_encoder)
            self.token_max_length=64
            self.input_dim = 768
            self.not_do_rescale=False
        elif 'flava' in  args.txt_encoder:
            self.encoder_model = FlavaModel.from_pretrained(args.txt_encoder)
            self.input_dim = 768
            self.not_do_rescale=False


        self.model_pairs = [[self.encoder_model]]
        if config['frozen_params']:
            self.frozen_params() # 冻结预训练模型权重
                       
    def init_weights(self):
        """Initialize weights for the model."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)  # 使用 Xavier 初始化
                if m.bias is not None:
                    nn.init.zeros_(m.bias)  # 将偏置初始化为零  

    def forward(self):
        pass

    def get_features(self, batch_data):
        # 主要的作用是帮助，模型提取特征。
        device = batch_data['image'].device
        # #1 extract features 
        if self.not_do_rescale:
            mm_inputs = self.mm_processor(text=batch_data['text'], images=batch_data['image'], do_rescale=False, return_tensors="pt", padding="max_length",  truncation=True, max_length=self.token_max_length).to(device)
            mm_output = self.encoder_model(**mm_inputs)
            img_embed=mm_output.image_embeds
            txt_embed=mm_output.text_embeds
            return img_embed, txt_embed, mm_inputs['pixel_values'], mm_inputs['input_ids']
        
        else:
            img_inputs = self.mm_processor.image_processor(images=batch_data['image'],  return_tensors="pt",do_rescale=False, adding="max_length",  truncation=True, max_length=self.token_max_length).to(device)
            text_inputs = self.mm_processor.tokenizer(text=batch_data['text'], return_tensors="pt", padding="max_length",  truncation=True, max_length=self.token_max_length ).to(device)
            img_embed=self.encoder_model.get_image_features(**img_inputs)
            txt_embed=self.encoder_model.get_text_features(**text_inputs)
            if len(img_embed.shape)>2:
                img_embed=img_embed[ :, 0, :]
                txt_embed=txt_embed[ :, 0, :]

            return img_embed, txt_embed, img_inputs['pixel_values'], text_inputs['input_ids']

    @torch.no_grad()     
    def frozen_params(self):
        for model_pair in self.model_pairs:           
            for param in model_pair[0].parameters():
                param.requires_grad=False 

### SetUp1 
class VLMS_MLP(BaseModel):
    def __init__(self, args = None, config = None, **kwargs, ):
        super().__init__(args, config, **kwargs)  # 直接调用父类的初始化方法
        # self.input_dim = 512

        # Fusion Layer
        if config['fusion_type']=="CA":
            self.fusion_layer=CrossAttentionFusion(self.input_dim//config['vib_dim'])
        else:
            self.fusion_layer=ConcatFusion()
            self.input_dim = self.input_dim *2
            # Fusion VIB

        self.classifier = MLP_factory(config['mlp_type'][0], self.input_dim, 2) 
        self.init_weights()    

    def init_weights(self):
        """Initialize weights for the model."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)  # 使用 Xavier 初始化
                if m.bias is not None:
                    nn.init.zeros_(m.bias)  # 将偏置初始化为零                       
    
    def forward(self, batch_data):
        # #1 extract features 
        img_embed, txt_embed, _, _ = self.get_features(batch_data)
        #fusion 
        z = self.fusion_layer( img_embed, txt_embed)
        # get results
        logits= self.classifier(z)# \hat{Z}^t
        if batch_data['is_train']:

            loss_fct = CrossEntropyLoss(reduce=False)
            ce_loss = loss_fct(logits, batch_data['itm_labels'].to(logits.device)).mean() #
            loss_tot = ce_loss
            outputs={
                'train/loss_tot': loss_tot,
                "train/ce_loss": ce_loss,
                'logits_real_fake': logits
            }
            return outputs

        else:
            probs = F.softmax(logits, dim=1)
            entropys =  -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
            
            outputs={
                'logits_real_fake': logits,
                'img_pred': [],
                'txt_pred': [],
                "Zi": img_embed,
                "Zt": txt_embed,
                "HZi": [],
                "HZt": [],
                "fusion_z": self.classifier[:-2](z), 
                'probs':  probs,
                'entropys':  entropys,
            }
            return  outputs
## setUp2
class VLMS_AVIB(BaseModel):
    "this is for alignment VIB methods "
    def __init__(self, args = None, config = None, **kwargs, ):
        super().__init__(args, config, **kwargs)  # 直接调用父类的初始化方法
        
        self.img_vib = VIB_model_factory(config['vib_ver_MSL'][0])(args, config, self.input_dim , self.input_dim//config['vib_dim'] , sample_size=config['sample_size'])
        self.txt_vib = VIB_model_factory(config['vib_ver_MSL'][1])(args, config, self.input_dim, self.input_dim//config['vib_dim'], sample_size=config['sample_size'])
                    
    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        img_embed, txt_embed,_ , _= self.get_features(batch_data)

        if batch_data['is_train']:
            img_output= self.img_vib(img_embed, batch_data['itm_labels'])# \hat{Z}^t
            txt_output = self.txt_vib(txt_embed, batch_data['itm_labels'])# \hat{Z}^t
            logits = (img_output['pred'] + txt_output['pred'])/2

            loss_fct = CrossEntropyLoss(reduce=False)
            ce_loss = loss_fct(logits, batch_data['itm_labels'].to(logits.device)).mean() #
            loss_tot = ce_loss + 0.5*( img_output['loss_tot'] + txt_output['loss_tot']  )

            outputs={
                'train/loss_tot': loss_tot,
                "train/ce_loss": ce_loss,
                "train/img_BIC": img_output['ce_loss'],
                "train/txt_BIC": txt_output['ce_loss'],
                "train/img_KL": img_output['kl_loss'],
                "train/txt_KL": txt_output['kl_loss'],
                'logits_real_fake': logits
            }
            return outputs
        else:
            img_output= self.img_vib(img_embed, batch_data['itm_labels'])# \hat{Z}^t
            txt_output = self.txt_vib(txt_embed, batch_data['itm_labels'])# \hat{Z}^t
            logits = (img_output['pred'] + txt_output['pred'])/2

            outputs={
                'logits_real_fake': logits,
                'img_pred': [],
                'txt_pred': [],
                "Zi": img_embed,
                "Zt": txt_embed,
                'fusion_z': torch.concat((img_output['z'].mean(dim=0), txt_output['z'].mean(dim=0)), dim=1),
                'HZi': img_output['z'].mean(dim=0) ,
                'HZt': txt_output['z'].mean(dim=0),
            }
            return  outputs
    
## setUp3
class VLMS_FVIB(BaseModel):
    "this class is for fusion vib"
    def __init__(self, args = None, config = None, **kwargs, ):
        super().__init__(args, config, **kwargs)  # 直接调用父类的初始化方法
        # self.input_dim 
        if config['fusion_type']=="CA":
            self.fusion_layer=CrossAttentionFusion(self.input_dim)
            fusion_input_dim = self.input_dim
        else:
            self.fusion_layer=ConcatFusion()
            fusion_input_dim = (self.input_dim) * 2

        # Fusion VIB
        self.fusion_vib = VIB_model_factory(config['vib_ver_MCL'])(args, config, fusion_input_dim , fusion_input_dim //config['vib_dim'], sample_size=config['sample_size'])

    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        img_embed, txt_embed, img, txt =self.get_features(batch_data)
        z = self.fusion_layer( img_embed, txt_embed)

        if batch_data['is_train']:
            fusion_output= self.fusion_vib(z, batch_data['itm_labels'], epoch=batch_data['epoch']+1)  #\hat{z}^u
            loss_tot = self.config['loss_BIC_wgt']*fusion_output['loss_tot']

            outputs={
                'train/loss_tot': loss_tot,
                "train/fusion_BIC": fusion_output['ce_loss'],
                "train/fusion_KL": fusion_output['kl_loss'],
                "train/beta": fusion_output['kl_beta'],
                'logits_real_fake': fusion_output['pred']
            }
            return outputs
        else:
            fusion_output= self.fusion_vib(z, fusion=True, testing=True)  #\hat{z}^u
            
            outputs={
                'logits_real_fake':  fusion_output['pred'],
                'img_pred': [],
                'txt_pred': [],
                "Zi": img_embed,
                "Zt": txt_embed,
                "HZi": [],
                "HZt": [],
                'fusion_z': fusion_output['z'].mean(dim=0),
            }
            return  outputs

#SETUP4
class VLMS_MTL(BaseModel):
    "this is for multitask "
    def __init__(self,  args = None,  config = None, **kwargs, ):
        super().__init__(args, config, **kwargs)  # 直接调用父类的初始化方法
        
        self.img_classifier = MLP_factory(config['mlp_type'][0], self.input_dim, 2) 
        self.txt_classifier = MLP_factory(config['mlp_type'][0], self.input_dim, 2) 
        self.init_weights()    
                
    def forward(self, batch_data):

        img_embed, txt_embed, img, txt =self.get_features(batch_data)

        img_logits = self.img_classifier(img_embed)# \hat{Z}^t
        txt_logits = self.txt_classifier(txt_embed)# \hat{Z}^t
        logits = (img_logits + txt_logits)/2
            
        if batch_data['is_train']:
            loss_fct = CrossEntropyLoss(reduce=False)
            ce_loss = loss_fct(logits, batch_data['itm_labels'].to(logits.device)).mean() #
            ce_loss_img = loss_fct(img_logits, batch_data['itm_img_labels'].to(logits.device)).mean() #
            ce_loss_txt = loss_fct(txt_logits, batch_data['itm_text_labels'].to(logits.device)).mean() #
            loss_tot = ce_loss + ce_loss_img + ce_loss_txt

            outputs={
                'train/loss_tot': loss_tot,
                "train/ce_loss": ce_loss,
                "train/ce_loss_img": ce_loss_img,
                "train/ce_loss_txt": ce_loss_txt,
                'logits_real_fake': logits
            }
            return outputs 
        
        else:
            outputs={
                'logits_real_fake': logits,
                'img_pred': [],
                'txt_pred': [],
                "Zi": self.img_classifier[:-2](img_embed),
                "Zt": self.txt_classifier[:-2](txt_embed),
                "fusion_z": [],
                'HZi': [] ,
                'HZt': [],
            }
            return  outputs
        
#SETUP5
class VLMS_WMTL(BaseModel):
    def __init__(self, args = None, config = None, **kwargs ):
        super().__init__(args, config, **kwargs)  # 直接调用父类的初始化方法

        if config['vib']:
            # alignment VIB layer
            self.img_vib = VIB_model_factory(config['vib_ver_MSL'][0])(args, config, self.input_dim , self.input_dim//config['vib_dim'] , sample_size=config['sample_size'])
            self.txt_vib = VIB_model_factory(config['vib_ver_MSL'][1])(args, config, self.input_dim, self.input_dim//config['vib_dim'], sample_size=config['sample_size'])
            # Fusion Layer
            if config['fusion_type']=="CA":
                self.fusion_layer=CrossAttentionFusion(self.input_dim//config['vib_dim'])
                fusion_input_dim = self.input_dim//config['vib_dim'] 
            else:
                self.fusion_layer=ConcatFusion()
                fusion_input_dim = (self.input_dim//config['vib_dim']) * 2

            # Fusion VIB
            self.fusion_vib = VIB_model_factory(config['vib_ver_MCL'])(args, config, fusion_input_dim , self.input_dim//config['vib_dim'], sample_size=config['sample_size'])

    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        img_embed, txt_embed, img, txt =self.get_features(batch_data)

        if batch_data['is_train']:
            # align vib
            img_output = self.img_vib(img_embed, batch_data['itm_img_labels'], epoch=batch_data['epoch']+1) # \hat{Z}^i
            txt_output= self.txt_vib(txt_embed, batch_data['itm_text_labels'], epoch=batch_data['epoch']+1)# \hat{Z}^t
            z = self.fusion_layer( img_output['z'], txt_output['z'])
            fusion_output= self.fusion_vib(z, batch_data['itm_labels'], fusion=True, epoch=batch_data['epoch']+1)  #\hat{z}^u

            loss_tot = self.config['loss_BIC_wgt']*fusion_output['loss_tot'] + self.config['vib_lammbda']*img_output['kl_loss'] + self.config['vib_lammbda']*txt_output['kl_loss'] 

            outputs={
                'train/loss_tot': loss_tot,
                "train/fusion_BIC": fusion_output['ce_loss'],
                "train/img_KL": img_output['kl_loss'],
                "train/txt_KL": txt_output['kl_loss'],
                "train/fusion_KL": fusion_output['kl_loss'],
                "train/beta": fusion_output['kl_beta'],
                'logits_real_fake': fusion_output['pred']
            }
            return outputs
        else:
            img_output = self.img_vib(img_embed)
            txt_output= self.txt_vib(txt_embed)
            z = torch.concat((img_output['z'], txt_output['z']), dim=-1) #特征融合
            fusion_output=  self.fusion_vib(z, fusion=True, testing=True)
            
            outputs={
                'logits_real_fake':  fusion_output['pred'],
                'fusion_z': fusion_output['z'].mean(dim=0),
                'img_pred': img_output['pred'],
                'txt_pred': txt_output['pred'],
                "Zi": img_embed,
                "Zt": txt_embed,
                'HZi': img_output['z'].mean(dim=0),
                'HZt': txt_output['z'].mean(dim=0),
            }
            return  outputs
 
# Ours
class VLMS_MFND(BaseModel):
    def __init__(self, args = None, config = None, **kwargs, ):
        super().__init__(args, config, **kwargs)  # 直接调用父类的初始化方法
        
        self.input_dim 

        if config['vib']:
            # alignment VIB layer
            self.img_vib = VIB_model_factory(config['vib_ver_MSL'][0])(args, config, self.input_dim , self.input_dim//config['vib_dim'] , sample_size=config['sample_size'])
            self.txt_vib = VIB_model_factory(config['vib_ver_MSL'][1])(args, config, self.input_dim, self.input_dim//config['vib_dim'], sample_size=config['sample_size'])
            # Fusion Layer
            if config['fusion_type']=="CA":
                self.fusion_layer=CrossAttentionFusion(self.input_dim//config['vib_dim'])
                fusion_input_dim = self.input_dim//config['vib_dim'] 
            else:
                self.fusion_layer=ConcatFusion()
                fusion_input_dim = (self.input_dim//config['vib_dim']) * 2

            # Fusion VIB
            self.fusion_vib = VIB_model_factory(config['vib_ver_MCL'])(args, config, fusion_input_dim , self.input_dim//config['vib_dim'], sample_size=config['sample_size'])
        
        if  self.config['align_loss']: #额外的对齐损失
            self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.01))


    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        img_embed, txt_embed, img, txt =self.get_features(batch_data)

        if batch_data['is_train']:
            # align vib
            img_output = self.img_vib(img_embed, batch_data['itm_img_labels'], epoch=batch_data['epoch']+1) # \hat{Z}^i
            txt_output= self.txt_vib(txt_embed, batch_data['itm_text_labels'], epoch=batch_data['epoch']+1)# \hat{Z}^t

            z = self.fusion_layer( img_output['z'], txt_output['z'])
            fusion_output= self.fusion_vib(z, batch_data['itm_labels'], fusion=True, epoch=batch_data['epoch']+1)  #\hat{z}^u
            if self.config['align_loss']:
                align_loss = ALign_Loss(img_output['z'], txt_output['z'], self.logit_scale.exp())
                # gamma=1.0
                loss_tot = self.config['loss_BIC_wgt']*fusion_output['loss_tot'] +  (img_output['loss_tot'] + txt_output['loss_tot']) / 2.0 + align_loss
            else:
                loss_tot = self.config['loss_BIC_wgt']*fusion_output['loss_tot'] +  (img_output['loss_tot'] + txt_output['loss_tot']) / 2.0

            outputs={
                'train/loss_tot': loss_tot,
                "train/img_BIC": img_output['ce_loss'],
                "train/txt_BIC": txt_output['ce_loss'],
                "train/fusion_BIC": fusion_output['ce_loss'],
                "train/img_KL": img_output['kl_loss'],
                "train/txt_KL": txt_output['kl_loss'],
                "train/fusion_KL": fusion_output['kl_loss'],
                "train/beta": fusion_output['kl_beta'],
                'logits_real_fake': fusion_output['pred'],
                'train/align_Loss': align_loss if self.config['align_loss'] else 0, # align losss

            }
            return outputs
        else:

            img_output = self.img_vib(img_embed, testing=True)
            txt_output= self.txt_vib(txt_embed, testing=True)
            z = self.fusion_layer( img_output['z'], txt_output['z'])
            fusion_output= self.fusion_vib(z, fusion=True, testing=True)
            
            outputs={
                'logits_real_fake':  fusion_output['pred'],
                'fusion_z': fusion_output['z'].mean(dim=0) if len(fusion_output['z'].shape)>2 else fusion_output['z'],
                'img_pred': img_output['pred'],
                'txt_pred': txt_output['pred'],
                "Zi": img_embed,
                "Zt": txt_embed,
                'HZi': img_output['z'].mean(dim=0) if len(fusion_output['z'].shape)>2 else img_output['z'],
                'HZt': txt_output['z'].mean(dim=0) if len(fusion_output['z'].shape)>2 else txt_output['z'],
                "img": img,
                'txt': txt,                
                'probs': fusion_output['probs'],
                'entropys': fusion_output['entropys'],
                }
            print(fusion_output['probs'])
            return  outputs
        
class VLMS_MFND_ALIGNLOSS(BaseModel):
    def __init__(self, args = None, config = None, **kwargs, ):
        super().__init__(args, config, **kwargs)  # 直接调用父类的初始化方法
        
        self.input_dim 

        if config['vib']:
            # alignment VIB layer
            self.img_vib = VIB_model_factory(config['vib_ver_MSL'][0])(args, config, self.input_dim , self.input_dim//config['vib_dim'] , sample_size=config['sample_size'])
            self.txt_vib = VIB_model_factory(config['vib_ver_MSL'][1])(args, config, self.input_dim, self.input_dim//config['vib_dim'], sample_size=config['sample_size'])
            # Fusion Layer
            if config['fusion_type']=="CA":
                self.fusion_layer=CrossAttentionFusion(self.input_dim//config['vib_dim'])
                fusion_input_dim = self.input_dim//config['vib_dim'] 
            else:
                self.fusion_layer=ConcatFusion()
                fusion_input_dim = (self.input_dim//config['vib_dim']) * 2

            # Fusion VIB
            self.fusion_vib = VIB_model_factory(config['vib_ver_MCL'])(args, config, fusion_input_dim , self.input_dim//config['vib_dim'], sample_size=config['sample_size'])


    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        img_embed, txt_embed, img, txt =self.get_features(batch_data)


        if batch_data['is_train']:
            # align vib
            img_output = self.img_vib(img_embed, batch_data['itm_img_labels'], epoch=batch_data['epoch']+1) # \hat{Z}^i
            txt_output= self.txt_vib(txt_embed, batch_data['itm_text_labels'], epoch=batch_data['epoch']+1)# \hat{Z}^t

            z = self.fusion_layer( img_output['z'], txt_output['z'])
            
            fusion_output= self.fusion_vib(z, batch_data['itm_labels'], fusion=True, epoch=batch_data['epoch']+1)  #\hat{z}^u
            align_loss =  F.mse_loss(img_output['z'], txt_output['z'])  # shape: (S, B, D)

            loss_tot = self.config['loss_BIC_wgt']*fusion_output['loss_tot'] + self.config['vib_lammbda']*img_output['loss_tot'] + self.config['vib_lammbda']*txt_output['loss_tot'] 
            
            outputs={
                'train/loss_tot': loss_tot,
                "train/img_BIC": img_output['ce_loss'],
                "train/txt_BIC": txt_output['ce_loss'],
                "train/fusion_BIC": fusion_output['ce_loss'],
                "train/img_KL": img_output['kl_loss'],
                "train/txt_KL": txt_output['kl_loss'],
                "train/fusion_KL": fusion_output['kl_loss'],
                "train/beta": fusion_output['kl_beta'],
                'logits_real_fake': fusion_output['pred']
            }
            return outputs
        else:

            img_output = self.img_vib(img_embed)
            txt_output= self.txt_vib(txt_embed)
            z = torch.concat((img_output['z'], txt_output['z']), dim=-1) #特征融合
            fusion_output= self.fusion_vib(z, fusion=True)
            
            outputs={
                'logits_real_fake':  fusion_output['pred'],
                'fusion_z': fusion_output['z'].mean(dim=0) if len(fusion_output['z'].shape)>2 else fusion_output['z'],
                'img_pred': img_output['pred'],
                'txt_pred': txt_output['pred'],
                "Zi": img_embed,
                "Zt": txt_embed,
                'HZi': img_output['z'].mean(dim=0) if len(fusion_output['z'].shape)>2 else img_output['z'],
                'HZt': txt_output['z'].mean(dim=0) if len(fusion_output['z'].shape)>2 else txt_output['z'],
                "img": img,
                'txt': txt,
            }
            return  outputs
        

 
