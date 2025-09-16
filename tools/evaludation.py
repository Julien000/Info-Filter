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

def eval_metrics(y_true, y_pred, cls_acc_all , cls_nums_all):
    '''
        eval_metrics(y_true, y_pred, cls_acc_all , cls_nums_all)
    '''

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    
    AUC_cls = 0 if len(set(y_true)) == 1 else roc_auc_score(y_true, y_pred)
    ACC_cls = cls_acc_all / cls_nums_all
    fpr, tpr, thresholds = roc_curve(y_true, y_pred, pos_label=1)
    EER_cls = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)

    y_pred[y_pred>0.5]=1
    y_pred[y_pred<0.5]=0
    f1_sc = f1_score(y_true, y_pred)  # 计算 F1 分数

    return  f1_sc, ACC_cls,  AUC_cls, EER_cls

def eval_metricsV2(y_true, y_pred, cls_acc_all , cls_nums_all):

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    
    overall_ACC_cls = cls_acc_all / cls_nums_all

    y_pred[ y_pred>0.5]=1
    y_pred[ y_pred<0.5]=0

    # 计算整体的F1
    overall_f1 = f1_score( y_true, y_pred, average='weighted')  #加权F1分数

    # 计算类别0的ACC和F1
    real_ACC = (y_true == 0).sum() / len(y_true)  # 类别0的准确率
    real_f1 = f1_score(y_true, y_pred, pos_label=0)  # 类别0的F1分数

    # 计算类别0的ACC和F1
    fake_ACC = (y_true == 1).sum() / len(y_true)  # 类别1的准确率
    fake_f1 = f1_score(y_true, y_pred, pos_label=1)  # 类别1的F1分数

    return overall_ACC_cls, overall_f1, real_ACC, real_f1, fake_ACC, fake_f1