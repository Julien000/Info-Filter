import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, MSELoss
import numpy as np

from models.MLP_layer_factory import MLP_factory

class BCEV2(nn.Module):
    def __init__(self, sample_size):
        super().__init__()
        self.sample_size = sample_size
        self.loss_fct = CrossEntropyLoss(reduce=False)

    def forward(self, sampled_logits, labels):
        bs, d, ss = sampled_logits.shape
        labels=labels.to(sampled_logits.device)
        ce_loss =  self.loss_fct(sampled_logits, labels.unsqueeze(1).expand(-1, ss)).mean() # 
        return ce_loss
    
def VIB_model_factory(vib_ver):
    model_map = {
        "VIBertV6PE": VIBertV6PE,
    }
    if vib_ver not in model_map:
        raise ValueError(f"Unknown model name: {vib_ver}")
    model_class = model_map[vib_ver]
    return model_class



class VIBertV6PE(nn.Module):

    def __init__(self, my_args,  configs, input_size, ib_dim, num_labels=2,**kargs):
        super().__init__()

        self.num_labels = num_labels

        # IB config 
        self.sample_size=configs['sample_size']
        self.kl_annealing = configs['kl_annealing'] # 线性loss 权重机制
        self.beta = configs['vib_beta']
        self.input_size= input_size
        hidden_dim = input_size // 2
        self.ib_dim = ib_dim

        # encoder
        self.encoder = MLP_factory(configs['mlp_type'][0], input_size, hidden_dim)
        self.emb2mu = nn.Linear(hidden_dim, self.ib_dim)
        self.emb2std = nn.Linear(hidden_dim, self.ib_dim)
        self.mu_p = nn.Parameter(torch.randn(self.ib_dim))
        self.std_p = nn.Parameter(torch.randn(self.ib_dim))
        #解码器-也是分类head
        self.classifier = MLP_factory(configs['mlp_type'][1], self.ib_dim, self.num_labels) 
        
        self.criterion = CrossEntropyLoss(reduce=False)
        self.init_weights()    

    def init_weights(self):
        """Initialize weights for the model."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)  # 使用 Xavier 初始化
                if m.bias is not None:
                    nn.init.zeros_(m.bias)  # 将偏置初始化为零

    def estimate(self, emb, emb2mu, emb2std):
        """Estimates mu and std from the given input embeddings."""
        mean = emb2mu(emb)
        std = torch.nn.functional.softplus(emb2std(emb))
        return mean, std

    def kl_div(self, mu_q, std_q, mu_p, std_p):
        """Computes the KL divergence between the two given variational distribution.\
           This computes KL(q||p), which is not symmetric. It quantifies how far is\
           The estimated distribution q from the true distribution of p."""
        k = mu_q.size(1)
        mu_diff = mu_p - mu_q
        mu_diff_sq = torch.mul(mu_diff, mu_diff)
        logdet_std_q = torch.sum(2 * torch.log(torch.clamp(std_q, min=1e-8)), dim=1)
        logdet_std_p = torch.sum(2 * torch.log(torch.clamp(std_p, min=1e-8)), dim=1)
        fs = torch.sum(torch.div(std_q ** 2, std_p ** 2), dim=1) + torch.sum(torch.div(mu_diff_sq, std_p ** 2), dim=1)
        kl_divergence = (fs - k + logdet_std_p - logdet_std_q)*0.5
        return kl_divergence.mean()

    def reparameterize(self, mu, std, testing=False):
        batch_size = mu.shape[0]
        if  testing:
            z = torch.randn(batch_size, mu.shape[1]).cuda()
        else:
            z = torch.randn(self.sample_size, batch_size, mu.shape[1]).cuda()
        return mu + std * z
    
    def get_logits(self, z, testing=False):
        if testing:
            logits = self.classifier(z)
            return logits
        else:
            logits = self.classifier(z)
            mean_logits = logits.mean(dim=0)
            logits = logits.permute(1, 2, 0)
            return logits, mean_logits

    def forward(self, x, labels=[], fusion=False, testing=False, epoch=1):

        # =======  encoder 部分 ========== #
        encoder_out = self.encoder(x) 
        if fusion and len(x.shape) > 2:
            encoder_out=encoder_out.mean(dim=0)
        mu, std = self.estimate(encoder_out, self.emb2mu, self.emb2std) # 估计标准值 和方差

        if  labels != [] and testing==False:

            batch_size = encoder_out.shape[0]
  
            mu_p = self.mu_p.view(1, -1).expand(batch_size, -1)
            std_p = torch.nn.functional.softplus(self.std_p.view(1, -1).expand(batch_size, -1))

            z = self.reparameterize(mu, std)
            sampled_logits, pred = self.get_logits(z)

            # ==============  VIB loss
            kl_loss = self.kl_div(mu, std, mu_p, std_p)

            beta = min(1.0, epoch*self.beta) if self.kl_annealing else self.beta

            #=============== task-related Loss ========================#

            ce_loss = self.criterion(sampled_logits, labels.to(sampled_logits.device).unsqueeze(1).expand(-1, self.sample_size)).mean()

            loss_tot = ce_loss + beta * kl_loss     

            return {'z': z, 'pred': pred, 'kl_loss': beta * kl_loss, "ce_loss": ce_loss, "loss_tot": loss_tot, "kl_beta": beta}
        
        else: 
            z = self.reparameterize(mu, std, testing=testing)
            pred = self.get_logits(z, testing=testing)

            # return {'z': z, 'pred': pred}
            probs = F.softmax(pred, dim=1)
            entropys =  -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

            return {'z': z, 'pred': pred, 'probs': probs, 'entropys':  entropys }

