import json
import logging
import os
from types import MethodType
import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve, f1_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import swanlab
import torch

def swanlabinit( config, args, val_stats, datasetsinfo, exp_name, projectname="my-info-Master"):
    if exp_name:
        swanlab.init(
            project=projectname,
            experiment_name=exp_name,
            config={
                **vars(args),
                **config,
                **val_stats,
                **datasetsinfo,
            },
        )
    else:
        swanlab.init(
            project=projectname,
            config={
                **vars(args),
                **config,
                **val_stats,
                **datasetsinfo,
            },
        )
    return None

def eval_metrics(y_true, y_pred, cls_acc_all , cls_nums_all):
    '''
        eval_metrics(y_true, y_pred, cls_acc_all , cls_nums_all)
    '''

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    ACC_cls = cls_acc_all / cls_nums_all
    y_pred[y_pred>0.5]=1
    y_pred[y_pred<0.5]=0
    f1_sc = f1_score(y_true, y_pred)  # 计算 F1 分数

    real_idx =[idx for idx, data in enumerate(y_true) if data==0]
    fake_idx =[idx for idx, data in enumerate(y_true) if data==1]

    real_acc = np.sum(y_pred[real_idx]==y_true[real_idx]) / len(y_true[real_idx])
    fake_acc = np.sum(y_pred[fake_idx]==y_true[fake_idx]) / len(y_true[fake_idx])

    real_y_pred=y_pred[real_idx]
    real_f1_sc = f1_score(y_true[real_idx], real_y_pred)

    fake_y_pred=y_pred[fake_idx]
    fake_f1_sc = f1_score(y_true[fake_idx], fake_y_pred)

    # return precision_cls, recall_cls,  f1_sc,  AUC_cls, ACC_cls, EER_cls
    return ACC_cls, f1_sc, real_acc, real_f1_sc, fake_acc, fake_f1_sc

def text_input_adjust_mcan(text_input, fake_word_pos, device):
    # input_ids adaptation
    input_ids_remove_SEP = [x[:-1] for x in text_input.input_ids]
    maxlen = max([len(x) for x in text_input.input_ids])-1
    input_ids_remove_SEP_pad = [x + [0] * (maxlen - len(x)) for x in input_ids_remove_SEP] # only remove SEP as HAMMER is conducted with text with CLS
    text_input.input_ids = torch.LongTensor(input_ids_remove_SEP_pad).to(device) 

    # attention_mask adaptation
    attention_mask_remove_SEP = [x[:-1] for x in text_input.attention_mask]
    attention_mask_remove_SEP_pad = [x + [0] * (maxlen - len(x)) for x in attention_mask_remove_SEP]
    text_input.attention_mask = torch.LongTensor(attention_mask_remove_SEP_pad).to(device)
    
    if text_input.token_type_ids:
        # token_type_ids adaptation
        token_type_ids_remove_SEP = [x[:-1] for x in text_input.token_type_ids]
        token_type_ids_remove_SEP_pad = [x + [0] * (maxlen - len(x)) for x in token_type_ids_remove_SEP]
        text_input.token_type_ids = torch.LongTensor(token_type_ids_remove_SEP_pad).to(device)

    # fake_token_pos adaptation
    fake_token_pos_batch = []
    for i in range(len(fake_word_pos)):
        fake_token_pos = []

        fake_word_pos_decimal = np.where(fake_word_pos[i].numpy() == 1)[0].tolist() # transfer fake_word_pos into numbers

        subword_idx = text_input.word_ids(i)
        subword_idx_rm_CLSSEP = subword_idx[1:-1]
        subword_idx_rm_CLSSEP_array = np.array(subword_idx_rm_CLSSEP) # get the sub-word position (token position)

        # transfer the fake word position into fake token position
        for i in fake_word_pos_decimal: 
            fake_token_pos.extend(np.where(subword_idx_rm_CLSSEP_array == i)[0].tolist())
        fake_token_pos_batch.append(fake_token_pos)

    return text_input, fake_token_pos_batch

def text_input_adjust(text_input, fake_word_pos, device):
    # input_ids adaptation
    input_ids_remove_SEP = [x[:-1] for x in text_input.input_ids]
    maxlen = max([len(x) for x in text_input.input_ids])-1
    input_ids_remove_SEP_pad = [x + [0] * (maxlen - len(x)) for x in input_ids_remove_SEP] # only remove SEP as HAMMER is conducted with text with CLS
    text_input.input_ids = torch.LongTensor(input_ids_remove_SEP_pad).to(device) 

    # attention_mask adaptation
    attention_mask_remove_SEP = [x[:-1] for x in text_input.attention_mask]
    attention_mask_remove_SEP_pad = [x + [0] * (maxlen - len(x)) for x in attention_mask_remove_SEP]
    text_input.attention_mask = torch.LongTensor(attention_mask_remove_SEP_pad).to(device)

    # fake_token_pos adaptation
    fake_token_pos_batch = []
    for i in range(len(fake_word_pos)):
        fake_token_pos = []

        fake_word_pos_decimal = np.where(fake_word_pos[i].numpy() == 1)[0].tolist() # transfer fake_word_pos into numbers

        subword_idx = text_input.word_ids(i)
        subword_idx_rm_CLSSEP = subword_idx[1:-1]
        subword_idx_rm_CLSSEP_array = np.array(subword_idx_rm_CLSSEP) # get the sub-word position (token position)

        # transfer the fake word position into fake token position
        for i in fake_word_pos_decimal: 
            fake_token_pos.extend(np.where(subword_idx_rm_CLSSEP_array == i)[0].tolist())
        fake_token_pos_batch.append(fake_token_pos)

    return text_input, fake_token_pos_batch

def setlogger(log_file):
    filehandler = logging.FileHandler(log_file)
    streamhandler = logging.StreamHandler()

    logger = logging.getLogger('')
    logger.setLevel(logging.INFO)
    logger.addHandler(filehandler)
    logger.addHandler(streamhandler)

    def epochInfo(self, set, idx, loss, acc):
        self.info('{set}-{idx:d} epoch | loss:{loss:.8f} | auc:{acc:.4f}%'.format(
            set=set,
            idx=idx,
            loss=loss,
            acc=acc
        ))

    logger.epochInfo = MethodType(epochInfo, logger)
    return logger

def count_parameters(model, log_dir=None):
    total_params = sum(p.numel() for p in model.parameters())
    total_params += sum(p.numel() for p in model.buffers())
    print(f'{total_params:,} total parameters.')
    print(f'{total_params/(1024*1024):.2f}M total parameters.')

    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f'{frozen_params:,} frozen parameters.')
    print(f'{frozen_params/(1024*1024):.2f}M frozen parameters.')

    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{total_trainable_params:,} training parameters.')
    print(f'{total_trainable_params/(1024*1024):.2f}M training parameters.')

    val_stats ={
        " total parameters":  f'{total_params/(1024*1024):.2f}',
         "frozen parameters":  f'{frozen_params/(1024*1024):.2f}',
        " training parameters": f'{total_trainable_params/(1024*1024):.2f}',
    }
    with open(os.path.join(log_dir, 'log.json'), 'a') as log_file:
        json.dump(str(model), log_file)
        log_file.write('\n') 
        json.dump(val_stats, log_file)
        log_file.write('\n')
    return val_stats