import numpy as np
import torch
import torch.nn.functional as F


def compute_flattened_centerness(image_size=128, p=2, pool_size=16, device=None):
    """
    计算图片的centerness map，并进行average pooling后展平成向量。

    参数:
    - image_size: 图片的尺寸 (默认128)
    - p: 控制聚焦程度的参数，值越大，越聚焦于中心 (默认2)
    - pool_size: average pooling的大小 (默认16)

    返回:
    - flattened_centerness: 经过average pooling并展平后的centerness向量
    """
    # 初始化权值矩阵
    centerness_map = torch.zeros([image_size, image_size], device=device)

    # 遍历每一个像素，计算其到边界的距离 l, t, r, b
    for i in range(image_size):
        for j in range(image_size):
            # 计算到图片边界的距离 l, r, t, b
            l = i  # 到左边界的距离
            r = image_size - i - 1  # 到右边界的距离
            t = j  # 到上边界的距离
            b = image_size - j - 1  # 到下边界的距离
            l = torch.tensor(float(l), dtype=torch.float32)
            r = torch.tensor(float(r), dtype=torch.float32)
            t = torch.tensor(float(t), dtype=torch.float32)
            b = torch.tensor(float(b), dtype=torch.float32)

            # FCOS的centerness公式，加入幂次p
            centerness = (torch.sqrt((min(l, r) / max(l, r)) * (min(t, b) / max(t, b)))) ** p
            centerness_map[i, j] = centerness

    # 对 centerness_map 进行 average pooling
    pooled_centerness_map = F.avg_pool2d(centerness_map.unsqueeze(0).unsqueeze(0), kernel_size=pool_size, stride=pool_size)

    # 将池化后的结果展平为向量
    flattened_centerness = pooled_centerness_map.flatten()

    return flattened_centerness

def calculate_iou(tokens,target_tokens):
    iou_list = []
    for i in range(tokens.shape[0]):
        length = min(30,min(len(tokens[i]),len(target_tokens[i])))
        p_set = set(tokens[i].tolist()[:length])
        t_set = set(target_tokens[i].tolist()[:length])
        intersection = len(p_set.intersection(t_set))
        union = len(p_set.union(t_set))
        iou = intersection/(union+1e-6)
        iou_list.append(iou)
        iou_avg = np.mean(iou_list)
    return iou_avg