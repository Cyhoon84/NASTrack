import math
import torch
import torch.nn as nn
from timm.models.layers import  DropPath, trunc_normal_, lecun_normal_
from lib.model.module.MlpSP import Mlp
from lib.model.module.Linear_super import LinearSuper
from lib.model.module.layernorm_super import LayerNormSuper
from lib.model.module.multihead_super import AttentionSuper
from lib.model.module.embedding_super import PatchembedSuper
from lib.model.module.MlpSP import MLPSuper

from lib.models.layers.attn import AttentionSP


def candidate_elimination(attn: torch.Tensor, tokens: torch.Tensor, lens_t: int, keep_ratio: float, global_index: torch.Tensor, attn_t):
    """
    Eliminate potential background candidates for computation reduction and noise cancellation.
    Args:
        attn (torch.Tensor): [B, num_heads, L_t + L_s, L_t + L_s], attention weights
        tokens (torch.Tensor):  [B, L_t + L_s, C], template and search region tokens
        lens_t (int): length of template
        keep_ratio (float): keep ratio of search region tokens (candidates)
        global_index (torch.Tensor): global index of search region tokens
        box_mask_z (torch.Tensor): template mask used to accumulate attention weights

    Returns:
        tokens_new (torch.Tensor): tokens after candidate elimination
        keep_index (torch.Tensor): indices of kept search region tokens
        removed_index (torch.Tensor): indices of removed search region tokens
    """
    lens_s = attn.shape[-1] - lens_t
    bs, hn, _, _ = attn.shape

    lens_keep = math.ceil(keep_ratio * lens_s)
   
    # attn_t = attn[:, :, :lens_t, lens_t:]

    # if box_mask_z is not None:
    #     box_mask_z = box_mask_z.unsqueeze(1).unsqueeze(-1).expand(-1, attn_t.shape[1], -1, attn_t.shape[-1])
    #     # attn_t = attn_t[:, :, box_mask_z, :]
    #     attn_t = attn_t[box_mask_z]
    #     attn_t = attn_t.view(bs, hn, -1, lens_s)
    #     attn_t = attn_t.mean(dim=2).mean(dim=1)  # B, H, L-T, L_s --> B, L_s

    #     # attn_t = [attn_t[i, :, box_mask_z[i, :], :] for i in range(attn_t.size(0))]
    #     # attn_t = [attn_t[i].mean(dim=1).mean(dim=0) for i in range(len(attn_t))]
    #     # attn_t = torch.stack(attn_t, dim=0)
    # else:
    #     attn_t = attn_t.mean(dim=2).mean(dim=1)  # B, H, L-T, L_s --> B, L_s

    if lens_keep == lens_s:
        return tokens, global_index, None

    # use sort instead of topk, due to the speed issue
    # https://github.com/pytorch/pytorch/issues/22812
    sorted_attn, indices = torch.sort(attn_t, dim=1, descending=True)

    topk_attn, topk_idx = sorted_attn[:, :lens_keep], indices[:, :lens_keep]
    non_topk_attn, non_topk_idx = sorted_attn[:, lens_keep:], indices[:, lens_keep:]

    keep_index = global_index.gather(dim=1, index=topk_idx)
    removed_index = global_index.gather(dim=1, index=non_topk_idx)

    # separate template and search tokens
    tokens_t = tokens[:, :lens_t]
    tokens_s = tokens[:, lens_t:]

    # obtain the attentive and inattentive tokens
    B, L, C = tokens_s.shape
    # topk_idx_ = topk_idx.unsqueeze(-1).expand(B, lens_keep, C)
    attentive_tokens = tokens_s.gather(dim=1, index=topk_idx.unsqueeze(-1).expand(B, -1, C))
    
    inattentive_tokens = tokens_s.gather(dim=1, index=non_topk_idx.unsqueeze(-1).expand(B, -1, C))
    #-----------nastrack--------------------------------------------
    tokens_new = torch.cat([tokens_t, attentive_tokens], dim=1)
    #----------evit-------------------------------------------------
    # fused_token = non_topk_attn @ inattentive_tokens
    # fused_token_global_index = non_topk_idx[:, 0:1]
    # keep_index = torch.cat([keep_index, fused_token_global_index], dim=1)
    # removed_index = removed_index[:, 1:]
    # # concatenate these tokens
    # tokens_new = torch.cat([tokens_t, attentive_tokens, fused_token], dim=1)
    #-------------------------------------------------------------
    return tokens_new, keep_index, removed_index


class CEBlockSP(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=LayerNormSuper, keep_ratio_search=1.0,change_qkv=False):
        super().__init__()
    # ---------------------super---------------------------
        self.super_embed_dim = dim
        self.super_mlp_ratio = mlp_ratio
        self.super_ffn_embed_dim_this_layer = int(mlp_ratio * dim)
        self.super_num_heads = num_heads
    # ------------------search space ----------------------
        self.sample_embed_dim = None
        self.sample_mlp_ratio = None
        self.sample_ffn_embed_dim_this_layer = None
        self.sample_num_heads_this_layer = None
        self.sample_scale = None
        self.sample_dropout = None
        self.sample_attn_dropout = None
        self.sample_pruning_ratio = None
        self.drop = nn.Dropout(drop)
    # ---------------------------------------------------
    
        self.attn = AttentionSP(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,change_qkv=change_qkv)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.mlp = MLPSuper(in_features=dim,hidden_features=self.super_ffn_embed_dim_this_layer,act_layer=act_layer,drop=drop)
        
        # self.attn_layer_norm = LayerNormSuper(self.super_embed_dim)
        # self.ffn_layer_norm = LayerNormSuper(self.super_embed_dim)
        # self.fc1 = LinearSuper(super_in_dim=self.super_embed_dim, super_out_dim=self.super_ffn_embed_dim_this_layer)
        # self.fc2 = LinearSuper(super_in_dim=self.super_ffn_embed_dim_this_layer, super_out_dim=self.super_embed_dim)

        self.keep_ratio_search = keep_ratio_search
    # -------------------------------------------------------------------------------------------
    def set_sample_config(self, is_identity_layer, sample_embed_dim=None, sample_mlp_ratio=None, sample_num_heads=None,
                          sample_dropout=None, sample_attn_dropout=None, sample_out_dim=None, sample_pruning_ratio = None):

        if is_identity_layer:
            self.is_identity = True
            return

        self.is_identity = False

        self.sample_embed_dim = sample_embed_dim
        self.sample_out_dim = sample_out_dim
        self.sample_mlp_ratio = sample_mlp_ratio
        self.sample_ffn_embed_dim_this_layer = int(sample_embed_dim*sample_mlp_ratio)
        self.sample_num_heads_this_layer = sample_num_heads
        self.sample_pruning_ratio = sample_pruning_ratio


        self.activate_fn = nn.GELU()

        # self.attn_layer_norm.set_sample_config(sample_embed_dim=self.sample_embed_dim)
        self.norm1.set_sample_config(sample_embed_dim=self.sample_embed_dim)
        self.norm2.set_sample_config(sample_embed_dim=self.sample_embed_dim)
        self.attn.set_sample_config(sample_q_embed_dim=self.sample_num_heads_this_layer*64, sample_num_heads=self.sample_num_heads_this_layer, sample_in_embed_dim=self.sample_embed_dim)
        self.mlp.set_sample_config(in_out_c = sample_embed_dim, sample_hid_dim=self.sample_ffn_embed_dim_this_layer)
        # self.fc1.set_sample_config(sample_in_dim=self.sample_embed_dim, sample_out_dim=self.sample_ffn_embed_dim_this_layer)
        # self.fc2.set_sample_config(sample_in_dim=self.sample_ffn_embed_dim_this_layer, sample_out_dim=self.sample_out_dim)

        # self.ffn_layer_norm.set_sample_config(sample_embed_dim=self.sample_embed_dim)
        
        

    def forward(self, x, global_index_template, global_index_search, mask=None, ce_template_mask=None, keep_ratio_search=None,rank_index=None,center_map=None):
        if self.is_identity:
            return x
        global_index = 0
        # x_attn, attn = self.attn(self.attn_layer_norm(x), mask, True)
        x_attn, attn = self.attn(self.norm1(x), mask, True)

        x = x + self.drop_path(x_attn)

        lens_t = global_index_template.shape[1]
        lens_s = attn.shape[-1] - lens_t
    
        removed_index_search = None
        bs, hn, _, _ = attn.shape
        attn_t = attn[:, :, :lens_t, lens_t:]
        flattened_centerness = center_map.reshape(1, 1, lens_t, 1)
        attn_t = flattened_centerness * attn_t
        attn_t = RMS(attn_t)
        attn_t = attn_t.mean(dim=1)

        # if ce_template_mask is not None:
        #     ce_template_mask = ce_template_mask.unsqueeze(1).unsqueeze(-1).expand(-1, attn_t.shape[1], -1, attn_t.shape[-1])
        #     # attn_t = attn_t[:, :, box_mask_z, :]
        #     attn_t = attn_t[ce_template_mask]
        #     attn_t = attn_t.view(bs, hn, -1, lens_s)
        #     attn_t = attn_t.mean(dim=2).mean(dim=1)  # B, H, L-T, L_s --> B, L_s

        #     # attn_t = [attn_t[i, :, box_mask_z[i, :], :] for i in range(attn_t.size(0))]
        #     # attn_t = [attn_t[i].mean(dim=1).mean(dim=0) for i in range(len(attn_t))]
        #     # attn_t = torch.stack(attn_t, dim=0)
        # else:
        #     attn_t = attn_t.mean(dim=2).mean(dim=1)
        attentive_scores = attn_t
        if self.sample_pruning_ratio < 1 and (keep_ratio_search is None or keep_ratio_search < 1):
                keep_ratio_search = self.sample_pruning_ratio if keep_ratio_search is None or (keep_ratio_search <self.sample_pruning_ratio) else keep_ratio_search
                x, global_index_search, removed_index_search = candidate_elimination(attn, x, lens_t, keep_ratio_search, global_index_search, attentive_scores)
                global_index = global_index_search
        elif rank_index :
            topk_attn, indices = torch.sort(attn_t, dim=1, descending=True)
            global_index = global_index_search.gather(dim=1, index=indices)
        #     tokens_t = x[:, :lens_t]
        #     tokens_s = x[:, lens_t:]
        #     B, L, C = tokens_s.shape
        #     attentive_tokens = tokens_s.gather(dim=1, index=indices.unsqueeze(-1).expand(B, -1, C))
        #     x = torch.cat([tokens_t, attentive_tokens], dim=1)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        attn_list = []
        return x, global_index_template, global_index_search, removed_index_search, attn , attentive_scores ,attn_list, global_index

    def get_complexity(self, L_z,L_x):
        total_flops = 0
        if self.is_identity:
            return total_flops
        total_flops += self.norm1.get_complexity(L_z+L_x)
        total_flops += self.attn.get_complexity(L_z+L_x)
        total_flops += self.norm1.get_complexity(L_z+math.ceil(self.sample_pruning_ratio*L_x))
        total_flops += self.mlp.fc1.get_complexity(L_z+math.ceil(self.sample_pruning_ratio*L_x))
        total_flops += self.mlp.fc2.get_complexity(L_z+math.ceil(self.sample_pruning_ratio*L_x))
        return total_flops


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = AttentionSP(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

def RMS(attn_t):
    
    # 计算平方和并沿 h 维求和 (dim=1)
    sum_squares = torch.sum(attn_t ** 2, dim=1)  # [bs, 64, 256]
    
    # 计算 N_h，即 h 的维度大小
    N_h = attn_t.shape[1]
    
    # 计算最终结果
    result = torch.sqrt(sum_squares / N_h)  # [bs, 64, 256]
    
    return result