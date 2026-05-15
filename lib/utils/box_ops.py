import torch
from torchvision.ops.boxes import box_area
import numpy as np
# from pytorchltr.loss import LambdaARPLoss2

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xywh_to_xyxy(x):
    x1, y1, w, h = x.unbind(-1)
    b = [x1, y1, x1 + w, y1 + h]
    return torch.stack(b, dim=-1)


def box_xyxy_to_xywh(x):
    x1, y1, x2, y2 = x.unbind(-1)
    b = [x1, y1, x2 - x1, y2 - y1]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)

def box_cxcywh_to_xywh(x):
    x_c, y_c, w, h = x.unbind(-1)
    x1 = x_c - 0.5 * w
    y1 = y_c - 0.5 * h
    b = [x1, y1, w, h]
    return torch.stack(b, dim=-1)
# modified from torchvision to also return the union
'''Note that this function only supports shape (N,4)'''


def box_iou(boxes1, boxes2):
    """

    :param boxes1: (N, 4) (x1,y1,x2,y2)
    :param boxes2: (N, 4) (x1,y1,x2,y2)
    :return:
    """
    area1 = box_area(boxes1) # (N,)
    area2 = box_area(boxes2) # (N,)

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])  # (N,2)
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])  # (N,2)

    wh = (rb - lt).clamp(min=0)  # (N,2)
    inter = wh[:, 0] * wh[:, 1]  # (N,)

    union = area1 + area2 - inter

    iou = inter / union
    return iou, union


'''Note that this implementation is different from DETR's'''


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    boxes1: (N, 4)
    boxes2: (N, 4)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    # try:
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    iou, union = box_iou(boxes1, boxes2) # (N,)

    lt = torch.min(boxes1[:, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # (N,2)
    area = wh[:, 0] * wh[:, 1] # (N,)

    return iou - (area - union) / area, iou


def giou_loss(boxes1, boxes2):
    """

    :param boxes1: (N, 4) (x1,y1,x2,y2)
    :param boxes2: (N, 4) (x1,y1,x2,y2)
    :return:
    """
    giou, iou = generalized_box_iou(boxes1, boxes2)
    return (1 - giou).mean(), iou


def clip_box(box: list, H, W, margin=0):
    x1, y1, w, h = box
    x2, y2 = x1 + w, y1 + h
    x1 = min(max(0, x1), W-margin)
    x2 = min(max(margin, x2), W)
    y1 = min(max(0, y1), H-margin)
    y2 = min(max(margin, y2), H)
    w = max(margin, x2-x1)
    h = max(margin, y2-y1)
    return [x1, y1, w, h]

def filter_and_select_topk(target_attention_score, attention_scores, topk=20):
    # 假设 target_attention_score 和 attention_scores 的形状是 [bs, n]
    bs, n = target_attention_score.shape

    # 1. 创建一个存储过滤结果的列表
    filtered_target = []
    filtered_attention = []

    # 2. 对每个样本应用过滤条件
    for i in range(bs):
        # 获取当前样本的 target_attention_score 和 attention_scores
        target_sample = target_attention_score[i]
        attention_sample = attention_scores[i]
        
        # 找到符合条件的位置
        valid_mask = (target_sample > 0) & (target_sample < 21) & (attention_sample != 0)
        
        # 提取符合条件的元素
        filtered_target_sample = target_sample[valid_mask]
        filtered_attention_sample = attention_sample[valid_mask]
        
        # 取前 topk 个元素（如果不足 topk，则返回全部）
        filtered_target_sample = filtered_target_sample[:topk]
        filtered_attention_sample = filtered_attention_sample[:topk]

        if filtered_target_sample.shape[0] < 20 or filtered_attention_sample.shape[0] < 20 :
            continue
        # 将每个样本的结果添加到列表中
        filtered_target.append(filtered_target_sample)
        filtered_attention.append(filtered_attention_sample)

    # 3. 将列表转换为 tensor
    filtered_target = torch.stack(filtered_target, dim=0)
    filtered_attention = torch.stack(filtered_attention, dim=0)

    return filtered_target, filtered_attention

def calculate_attention_score_distillation_loss(
         target_attention_score, attention_scores, TOPK=20,
    ):
        bs = target_attention_score.shape[0]
        score_distillation_loss_fn = LambdaARPLoss2()
        loss = 0
        for attention_scores in attention_scores:
            if isinstance(score_distillation_loss_fn, LambdaARPLoss2):
                # target = target_attention_score
                # target_token_rank = target_length - target
                # target_token_rank += 1
                # relevance = target_token_rank.long()
                # topk = target_length-min(TOPK, max_length)+1
                # selection = (relevance >= topk) & (relevance != target_length + 1)
                # relevance = relevance[selection].reshape(-1,min(TOPK, max_length) ).clamp_min(0)
                # scores = attention_scores[selection].reshape(bs,-1)-1
                # scores = scores.float()
                # relevance = relevance - relevance.min(-1, keepdim=True)[0]
                # n = torch.ones(relevance.shape[0], device=relevance.device, dtype=torch.long) * relevance.shape[1]
                ###############################################################
                relevance = target_attention_score.detach().long()
                relevance, scores = filter_and_select_topk(relevance, attention_scores, topk=20)
                relevance = 257 - relevance
                n = torch.ones(relevance.shape[0], device=relevance.device, dtype=torch.long) * relevance.shape[1]
                losses = score_distillation_loss_fn(scores, relevance, n)
                losses /= n**2
                loss += losses.mean()
        return loss