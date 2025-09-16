import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoProcessor, CLIPModel, AutoModel, ChineseCLIPModel
# from models import VIB
from models.VIB.VIB import MLP_factory
from models.VIB.VIB import VIB_model_factory
# from .CLIP_Head import build_mlp

# Define Cross-Attention module
class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        
        self.q_linear = nn.Linear(dim, dim)
        self.k_linear = nn.Linear(dim, dim)
        self.v_linear = nn.Linear(dim, dim)
        self.out_linear = nn.Linear(dim, dim)
        
    def forward(self, q, k, v):
        batch_size = q.shape[0]
        
        # Linear transformations
        q = self.q_linear(q)
        k = self.k_linear(k)
        v = self.v_linear(v)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, -1, self.num_heads, q.size(-1) // self.num_heads).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, k.size(-1) // self.num_heads).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, v.size(-1) // self.num_heads).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)
        
        # Reshape and final linear transformation
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, context.size(-1) * self.num_heads)
        z = self.out_linear(context)
        
        return z

class ConcatFusion(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, X, Y):
        if len(X.shape)<3:
            return torch.concat((X,Y), dim=1)
        else:
            return torch.concat((X,Y), dim=2)

class CLIP_VIB_V1(nn.Module):
    def __init__(self, 
                 args = None, 
                 config = None,
                 **kwargs,
                 ):
        super().__init__()

        self.args = args
        self.beta = config['vib_beta']
        self.config = config
        
        if "chinese" in args.txt_encoder:
            self.encoder_model = ChineseCLIPModel.from_pretrained(args.txt_encoder)        
        elif 'clip' in args.txt_encoder:
            self.encoder_model = CLIPModel.from_pretrained(args.txt_encoder)

        self.mm_processor = AutoProcessor.from_pretrained(args.txt_encoder)
        self.dropout = nn.Dropout(config['drop_rate']) # 默认的dropout 是一个0.5的丢弃率

        # 注意，这里有一个加载输入dim 不一样，CLIP base =512， Large =768
        if 'base' in args.txt_encoder:
            self.input_dim = 512
        else:
            self.input_dim = 768
        
        self.fusion=ConcatFusion()

        if config['vib']:
            self.img_vib    = VIB_model_factory(config['vib_ver_MSL'][0])(args, config, self.input_dim , self.input_dim//config['vib_dim'])
            self.txt_vib    = VIB_model_factory(config['vib_ver_MSL'][1])(args, config, self.input_dim, self.input_dim//config['vib_dim'])
            self.fusion_vib = VIB_model_factory(config['vib_ver_MCL'])(args, config, (self.input_dim//config['vib_dim']) * 2 , self.input_dim//config['vib_dim'])

        self.model_pairs = [[self.encoder_model]]
        if config['frozen_params']:
            self.frozen_params() # 冻结预训练模型权重

    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        device = batch_data['image'].device

        mm_inputs = self.mm_processor(text=batch_data['text'], images=batch_data['image'], return_tensors="pt", padding="max_length", do_rescale=False, truncation=True, max_length=70).to(device)
        mm_output = self.encoder_model(**mm_inputs)

        if batch_data['is_train']:

            img_output = self.img_vib(self.dropout(mm_output.image_embeds), batch_data['itm_img_labels'], epoch=batch_data['epoch']+1)
            txt_output = self.txt_vib(self.dropout(mm_output.text_embeds), batch_data['itm_text_labels'], epoch=batch_data['epoch']+1)

            z = self.fusion(img_output['z'], txt_output['z']) #特征融合 这里到时候也可以试试
            # print(z.shape)
            fusion_output= self.fusion_vib(z, batch_data['itm_labels'], fusion=True, epoch=batch_data['epoch']+1)
            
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
                'logits_real_fake': fusion_output['pred'],
            }
            return outputs
        else:
            # 测试阶段
            img_output = self.img_vib(self.dropout(mm_output.image_embeds), onlyUseZ=True)
            txt_output= self.txt_vib(self.dropout(mm_output.text_embeds), onlyUseZ=True)
            z = torch.concat((img_output['z'], txt_output['z']), dim=-1) #特征融合
            fusion_output= self.fusion_vib(z, fusion=True)
            
            outputs={
                'Zi': mm_output.image_embeds,
                'Zt': mm_output.text_embeds,
                'HZi': img_output['z'].mean(dim=0),
                'HZt': txt_output['z'].mean(dim=0),
                'fusion_z': fusion_output['z'].mean(dim=0),
                'logits_real_fake':  fusion_output['pred'],
                'probs': fusion_output['probs'],
                'entropys': fusion_output['entropys'],
                }
            print(fusion_output['probs'])
            return  outputs
        
    @torch.no_grad()     
    def frozen_params(self):
        for model_pair in self.model_pairs:           
            for param in model_pair[0].parameters():
                param.requires_grad=False

class SIGLIPVIB_V1(nn.Module):
    def __init__(self, 
                 args = None, 
                 config = None,
                 **kwargs,
                 ):
        super().__init__()

        self.args = args
        self.beta = config['vib_beta']
        self.config = config
        
        self.encoder_model = AutoModel.from_pretrained(args.txt_encoder)
        self.mm_processor = AutoProcessor.from_pretrained(args.txt_encoder)
        self.dropout = nn.Dropout(config['drop_rate']) # 默认的dropout 是一个0.5的丢弃率

        # 注意，这里有一个加载输入dim 不一样，CLIP base =512， Large =768

        self.input_dim = 768
        
        self.fusion=ConcatFusion()

        if config['vib']:
            self.img_vib    = VIB_model_factory(config['vib_ver_MSL'][0])(args, config, self.input_dim , self.input_dim//config['vib_dim'])
            self.txt_vib    = VIB_model_factory(config['vib_ver_MSL'][1])(args, config, self.input_dim, self.input_dim//config['vib_dim'])
            self.fusion_vib = VIB_model_factory(config['vib_ver_MCL'])(args, config, (self.input_dim//config['vib_dim']) * 2 , self.input_dim//config['vib_dim'])

        self.model_pairs = [[self.encoder_model]]
        if config['frozen_params']:
            self.frozen_params() # 冻结预训练模型权重

    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        device = batch_data['image'].device

        mm_inputs = self.mm_processor(text=batch_data['text'], images=batch_data['image'], return_tensors="pt", padding="max_length",  truncation=True, max_length=64).to(device)
        mm_output = self.encoder_model(**mm_inputs)

        if batch_data['is_train']:

            img_output = self.img_vib(self.dropout(mm_output.image_embeds), batch_data['itm_img_labels'], epoch=batch_data['epoch']+1)
            txt_output = self.txt_vib(self.dropout(mm_output.text_embeds), batch_data['itm_text_labels'], epoch=batch_data['epoch']+1)

            z = self.fusion(img_output['z'], txt_output['z']) #特征融合 这里到时候也可以试试
            # print(z.shape)
            fusion_output= self.fusion_vib(z, batch_data['itm_labels'], fusion=True, epoch=batch_data['epoch']+1)
            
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
            # 测试阶段
            img_output = self.img_vib(self.dropout(mm_output.image_embeds), onlyUseZ=True)
            txt_output= self.txt_vib(self.dropout(mm_output.text_embeds), onlyUseZ=True)
            z = torch.concat((img_output['z'], txt_output['z']), dim=-1) #特征融合
            fusion_output= self.fusion_vib(z, fusion=True)
            
            outputs={
                'Zi': mm_output.image_embeds,
                'Zt': mm_output.text_embeds,
                'HZi': img_output['z'].mean(dim=0),
                'HZt': txt_output['z'].mean(dim=0),
                'fusion_z': fusion_output['z'].mean(dim=0),
                'logits_real_fake':  fusion_output['pred']
            }
            return  outputs
        
    @torch.no_grad()     
    def frozen_params(self):
        for model_pair in self.model_pairs:           
            for param in model_pair[0].parameters():
                param.requires_grad=False

class CLIP_MLP(nn.Module):
    def __init__(self, 
                 args = None, 
                 config = None,
                 **kwargs,
                 ):
        super().__init__()

        self.args = args
        self.beta = config['vib_beta']
        self.config = config
        
        self.encoder_model = CLIPModel.from_pretrained(config['text_encoder'])
        self.mm_processor = AutoProcessor.from_pretrained(config['text_encoder'])
        self.dropout = nn.Dropout(config['drop_rate']) # 默认的dropout 是一个0.5的丢弃率

        # 注意，这里有一个加载输入dim 不一样，CLIP base =512， Large =768
        if 'base' in config['img_encoder']:
            self.input_dim = 512
        else:
            self.input_dim = 768
        
        self.fusion=ConcatFusion()

        self.itm_head = MLP_factory(args, config, self.input_dim*2, 2)
        
        self.model_pairs = [[self.encoder_model]]
        if config['frozen_params']:
            self.frozen_params() # 冻结预训练模型权重

    def forward(self, batch_data):
        #================ pretrained feature extract =================#
        device = batch_data['image'].device

        mm_inputs = self.mm_processor(text=batch_data['text'], images=batch_data['image'], return_tensors="pt", padding=True, do_rescale=False).to(device)
        mm_output = self.encoder_model(**mm_inputs)

        z = self.fusion(self.dropout(mm_output.image_embeds),  self.dropout(mm_output.text_embeds)) #特征融合 这里到时候也可以试试
        logits_real_fake = self.itm_head(z)
        

        if batch_data['is_train']:
            itm_labels = torch.tensor([ 0 if "orig" in i else 1 for i in batch_data['label']   ], dtype=torch.long).to(device)
            ce_loss = F.cross_entropy(itm_labels, itm_labels) 
            outputs={
                'train/loss_tot':ce_loss ,
                'train/loss_BIC': ce_loss,
                'logits_real_fake': logits_real_fake
            }
            return outputs, 
        else:
            # 测试阶段
            probs = F.softmax(logits_real_fake, dim=1)
            entropys =  -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
            outputs={
                'fusion_z': z['z'],
                'logits_real_fake':  logits_real_fake,
                'probs':  probs,
                'entropys':  entropys,
            }
            return  outputs
        
    @torch.no_grad()     
    def frozen_params(self):
        for model_pair in self.model_pairs:           
            for param in model_pair[0].parameters():
                param.requires_grad=False
