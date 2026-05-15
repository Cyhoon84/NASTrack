import math

import torch
import torch.nn.functional as F


def combine_tokens(template_tokens, search_tokens, mode='direct', return_res=False):
    # [B, HW, C]
    len_t = template_tokens.shape[1]
    len_s = search_tokens.shape[1]

    if mode == 'direct':
        merged_feature = torch.cat((template_tokens, search_tokens), dim=1)
    elif mode == 'template_central':
        central_pivot = len_s // 2
        first_half = search_tokens[:, :central_pivot, :]
        second_half = search_tokens[:, central_pivot:, :]
        merged_feature = torch.cat((first_half, template_tokens, second_half), dim=1)
    elif mode == 'partition':
        feat_size_s = int(math.sqrt(len_s))
        feat_size_t = int(math.sqrt(len_t))
        window_size = math.ceil(feat_size_t / 2.)
        # pad feature maps to multiples of window size
        B, _, C = template_tokens.shape
        H = W = feat_size_t
        template_tokens = template_tokens.view(B, H, W, C)
        pad_l = pad_b = pad_r = 0
        # pad_r = (window_size - W % window_size) % window_size
        pad_t = (window_size - H % window_size) % window_size
        template_tokens = F.pad(template_tokens, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = template_tokens.shape
        template_tokens = template_tokens.view(B, Hp // window_size, window_size, W, C)
        template_tokens = torch.cat([template_tokens[:, 0, ...], template_tokens[:, 1, ...]], dim=2)
        _, Hc, Wc, _ = template_tokens.shape
        template_tokens = template_tokens.view(B, -1, C)
        merged_feature = torch.cat([template_tokens, search_tokens], dim=1)

        # calculate new h and w, which may be useful for SwinT or others
        merged_h, merged_w = feat_size_s + Hc, feat_size_s
        if return_res:
            return merged_feature, merged_h, merged_w

    else:
        raise NotImplementedError

    return merged_feature


def recover_tokens(merged_tokens, len_template_token, len_search_token, mode='direct'):
    if mode == 'direct':
        recovered_tokens = merged_tokens
    elif mode == 'template_central':
        central_pivot = len_search_token // 2
        len_remain = len_search_token - central_pivot
        len_half_and_t = central_pivot + len_template_token

        first_half = merged_tokens[:, :central_pivot, :]
        second_half = merged_tokens[:, -len_remain:, :]
        template_tokens = merged_tokens[:, central_pivot:len_half_and_t, :]

        recovered_tokens = torch.cat((template_tokens, first_half, second_half), dim=1)
    elif mode == 'partition':
        recovered_tokens = merged_tokens
    else:
        raise NotImplementedError

    return recovered_tokens

def recover_index(global_index_s):
    bs , n= global_index_s.shape
    rank_tensor = torch.zeros((bs, 256), dtype=torch.long,device=global_index_s[0].device)

    # 计算 global_index 的排名，从 1 开始
    rank_values = torch.arange(1,  n+ 1, dtype=torch.int64,device=global_index_s[0].device).repeat(bs, 1)
    # 按照 global_index 位置填入排名
    rank_tensor.scatter_(dim=1, index=global_index_s.long(), src=rank_values)

    # 输出最终结果
    return rank_tensor

def window_partition(x, window_size: int):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size: int, H: int, W: int):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

def get_orthogonal_token(x, num_landmarks=64):
    """
    从输入张量 x 中选择最正交的 num_landmarks 个向量。
    输入张量 x 的形状为 (B, N, D)，返回形状为 (B, M, D) 的正交向量。
    """
    B, N, D = x.shape

    # 归一化输入张量
    x_normalized = F.normalize(x, p=2, dim=-1)  # (B, N, D)

    # 初始化选择的地标张量
    selected_landmarks = torch.empty((B, num_landmarks, D), device=x.device)

    # 记录已选择地标的掩码
    selected_mask = torch.zeros((B, N), device=x.device, dtype=torch.bool)

    # 随机选择第一个地标
    random_idx = torch.randint(N, (B, 1), device=x.device)
    selected_landmarks[:, 0, :] = x_normalized[torch.arange(B), random_idx.view(-1), :]
    selected_mask.scatter_(-1, random_idx, torch.tensor(True, device=x.device))

    for m in range(1, num_landmarks):
        # 计算当前选择的地标与所有输入向量之间的余弦相似度
        cos_sim = torch.einsum('bnd,bmd->bn', x_normalized, selected_landmarks[:, :m, :])  # (B, N, m)

        # 将已选择的地标的相似度设为较大的值，以避免再次选择
        cos_sim[selected_mask] = 10.0

        # 选择与已选择地标最正交的向量
        selected_landmark_idx = cos_sim.argmin(dim=-1)  # (B,)

        # 选择新的地标
        selected_landmarks[:, m, :] = x_normalized[torch.arange(B), selected_landmark_idx, :]

        # 更新掩码
        selected_mask.scatter_(-1, selected_landmark_idx.unsqueeze(-1), torch.tensor(True, device=x.device))

    return selected_landmarks  # 形状为 (B, M, D)


def merge(x, score, ratio):
    global_index_x = torch.linspace(0, x.shape[1] - 1, x.shape[1]).to(x.device)
    global_index_x = global_index_x.repeat(x.shape[0], 1)

    score_zx = score[:, :64, 64:]
    lens_keep = math.ceil(ratio * score_zx.shape[1])
    # calculate the importance score
    score_zx = score_zx.softmax(dim=-2).mean(dim=2).mean(dim=1)

    sorted_attn, indices = torch.sort(score_zx, dim=1, descending=True)
    topk_attn, topk_idx = sorted_attn[:, :lens_keep], indices[:, :lens_keep]

    non_topk_attn, non_topk_idx = sorted_attn[:, lens_keep:], indices[:, lens_keep:]

    # merge the inattentive template tokens
    non_topk_x = x.gather(1, non_topk_idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))
    weighted_token = non_topk_x * non_topk_attn.unsqueeze(-1)
    merge_token = weighted_token.sum(dim=1)
    #
    _, token_idx = torch.sort(topk_idx, dim=1, descending=False)
    x_topk = x.gather(1, token_idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))
    x = torch.cat([x, merge_token], dim=1)
    return x