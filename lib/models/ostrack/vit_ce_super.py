import math
import logging
from functools import partial
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.model.module.Linear_super import LinearSuper
from lib.model.module.layernorm_super import LayerNormSuper
from lib.model.module.multihead_super import AttentionSuper
from lib.model.module.embedding_super import PatchembedSuper
from lib.model.utils import trunc_normal_
from lib.model.utils import DropPath

from timm.models.layers import to_2tuple

from lib.models.layers.patch_embed import PatchEmbed
from .utils import combine_tokens, recover_tokens,recover_index
from .vit import VisionTransformer
from ..layers.attn_blocks import CEBlockSP

import re
_logger = logging.getLogger(__name__)


class VisionTransformerCESP(VisionTransformer):
    """ Vision Transformer with candidate elimination (CE) module

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0, attn_drop_rate=0, drop_path_rate=0., embed_layer=PatchembedSuper, norm_layer=None,
                 act_layer=None, weight_init='',
                 ce_loc=None, ce_keep_ratio=None,change_qkv=False,cfg = None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
        """
        # super().__init__()
        super().__init__()
        if isinstance(img_size, tuple):
            self.img_size = img_size
        else:
            self.img_size = to_2tuple(img_size)

        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(LayerNormSuper, eps=1e-6)
        act_layer = act_layer or nn.GELU

        # the configs of super arch
        self.super_embed_dim = embed_dim
        # self.super_embed_dim = args.embed_dim
        self.super_mlp_ratio = mlp_ratio
        self.super_layer_num = depth
        self.super_num_heads = num_heads
        self.super_dropout = drop_rate
        self.super_attn_dropout = attn_drop_rate

        # configs for the sampled subTransformer
        self.sample_embed_dim = None
        self.sample_mlp_ratio = None
        self.sample_layer_num = None
        self.sample_num_heads = None
        self.sample_dropout = None
        self.sample_output_dim = None
#-------------------------------------------------------------------

        # self.patch_embed = embed_layer(
        #     img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)

        # 超网络第一步划分成16*16的patch，其中embed_dim可调，输入为最大embed_dim
        # self.patch_embed_super = PatchembedSuper(img_size=img_size, patch_size=patch_size,
        #                                          in_chans=in_chans, embed_dim=embed_dim)
        self.patch_embed = PatchembedSuper(img_size=img_size, patch_size=patch_size,
                                                 in_chans=in_chans, embed_dim=embed_dim)        

        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        ce_index = 0
        blocks = []
        self.ce_loc = ce_loc
        for i in range(depth):
            ce_keep_ratio_i = 1.0
            # if ce_loc is not None and i in ce_loc:
            #     ce_keep_ratio_i = ce_keep_ratio[ce_index]
            #     ce_index += 1

            blocks.append(
                CEBlockSP(
                    dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                    attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer,
                    keep_ratio_search=ce_keep_ratio_i,change_qkv=change_qkv)
            )
        self.blocks = nn.Sequential(*blocks)
        self.norm = norm_layer(embed_dim)

        self.init_weights(weight_init)

    def set_sample_config(self, config: dict):
        self.sample_embed_dim = config['embed_dim']
        self.sample_mlp_ratio = config['mlp_ratio']
        self.sample_layer_num = config['layer_num']
        self.sample_num_heads = config['num_heads']
        self.sample_pruning_ratio = config['pruning_ratio']
        self.patch_embed.set_sample_config(self.sample_embed_dim[0])
        self.sample_output_dim = [out_dim for out_dim in self.sample_embed_dim[1:]] + [self.sample_embed_dim[-1]]
        for i, blocks in enumerate(self.blocks):
            # not exceed sample layer number
            if i < self.sample_layer_num:
                blocks.set_sample_config(is_identity_layer=False,
                                         sample_embed_dim=self.sample_embed_dim[i],
                                         sample_mlp_ratio=self.sample_mlp_ratio[i],
                                         sample_num_heads=self.sample_num_heads[i],
                                         sample_out_dim=self.sample_output_dim[i],
                                         sample_pruning_ratio = self.sample_pruning_ratio[i])
            # exceeds sample layer number
            else:
                blocks.set_sample_config(is_identity_layer=True)

        self.norm.set_sample_config(self.sample_embed_dim[-1])

    def _sample_active_subnet(self,choices = None, min_net=False, max_net=False):
        # 定义一个 lambda 函数来决定是选择最小值、最大值，还是随机选择
        sample_cfg = lambda candidates, sample_min, sample_max: \
            min(candidates) if sample_min else (max(candidates))

        # 使用 sample_cfg 函数进行每个配置的选择
        self.sample_layer_num = sample_cfg(choices['depth'], min_net, max_net)
        self.sample_embed_dim = [sample_cfg(choices['embed_dim'], min_net, max_net)] * self.sample_layer_num
        self.sample_mlp_ratio = [sample_cfg(choices['mlp_ratio'], min_net, max_net)] * self.sample_layer_num
        self.sample_num_heads = [sample_cfg(choices['num_heads'], min_net, max_net)] * self.sample_layer_num
        self.sample_pruning_ratio = [1] * self.sample_layer_num  
        self.patch_embed.set_sample_config(self.sample_embed_dim[0])
        self.sample_output_dim = [out_dim for out_dim in self.sample_embed_dim[1:]] + [self.sample_embed_dim[-1]]
        for i, blocks in enumerate(self.blocks):
            # not exceed sample layer number
            if i < self.sample_layer_num:
                blocks.set_sample_config(is_identity_layer=False,
                                         sample_embed_dim=self.sample_embed_dim[i],
                                         sample_mlp_ratio=self.sample_mlp_ratio[i],
                                         sample_num_heads=self.sample_num_heads[i],
                                         sample_out_dim=self.sample_output_dim[i],
                                         sample_pruning_ratio=self.sample_pruning_ratio[i])
            # exceeds sample layer number
            else:
                blocks.set_sample_config(is_identity_layer=True)

        self.norm.set_sample_config(self.sample_embed_dim[-1])

    def sample_max_subnet(self,choices):
        return self._sample_active_subnet(choices = choices, max_net=True)

    def sample_min_subnet(self,choices):
        return self._sample_active_subnet(choices = choices,min_net=True)


    def get_sampled_params_numel(self, config):
        self.set_sample_config(config)
        numels = []
        # 子模块的名称（name）：是模块在其父模块中的名称。
        # 子模块对象（module）：是模块的实际对象。
        for name, module in self.named_modules():
            if hasattr(module, 'calc_sampled_param_num'):
                if name.split('.')[0] == 'blocks' and int(name.split('.')[1]) >= config['layer_num']:
                    continue
                numels.append(module.calc_sampled_param_num())

        return sum(numels) + self.sample_embed_dim[0]* (2 +self.patch_embed.num_patches)

    def get_complexity(self,depth):
        total_flops = 0
        patch_number = self.pos_embed_z.shape[1]+self.pos_embed_x.shape[1]
        patch_number_x = self.pos_embed_x.shape[1]
        total_flops += self.patch_embed.get_complexity(patch_number)
        # total_flops += np.prod(self.pos_embed[..., :self.sample_embed_dim[0]].size()) / 2.0
        depth1 = 0
        for blk in self.blocks:
            if blk.is_identity:
                break
            total_flops += blk.get_complexity(L_z=self.pos_embed_z.shape[1],L_x=patch_number_x)
            patch_number_x = math.ceil(blk.sample_pruning_ratio*patch_number_x)
            depth1 +=1
            if depth1 == depth:
                break

        return total_flops



    def forward_features(self, z, x, mask_z=None, mask_x=None,
                         ce_template_mask=None, ce_keep_rate=None,
                         return_last_attn=False,center_map = None):
        B, H, W = x.shape[0], x.shape[2], x.shape[3]

        x = self.patch_embed(x)
        z = self.patch_embed(z)
        pred_score = []
        # attention mask handling
        # B, H, W
        if mask_z is not None and mask_x is not None:
            mask_z = F.interpolate(mask_z[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_z = mask_z.flatten(1).unsqueeze(-1)

            mask_x = F.interpolate(mask_x[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_x = mask_x.flatten(1).unsqueeze(-1)

            mask_x = combine_tokens(mask_z, mask_x, mode=self.cat_mode)
            mask_x = mask_x.squeeze(-1)

        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            cls_tokens = cls_tokens + self.cls_pos_embed

        z += self.pos_embed_z[...,:self.sample_embed_dim[0]]
        x += self.pos_embed_x[...,:self.sample_embed_dim[0]]

        if self.add_sep_seg:
            x += self.search_segment_pos_embed
            z += self.template_segment_pos_embed

        x = combine_tokens(z, x, mode=self.cat_mode)
        if self.add_cls_token:
            x = torch.cat([cls_tokens, x], dim=1)

        x = self.pos_drop(x)

        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]

        global_index_t = torch.linspace(0, lens_z - 1, lens_z).to(x.device)
        global_index_t = global_index_t.repeat(B, 1)

        global_index_s = torch.linspace(0, lens_x - 1, lens_x).to(x.device)
        global_index_s = global_index_s.repeat(B, 1)
        removed_indexes_s = []
        rank_index = False
        for i, blk in enumerate(self.blocks):
            if blk.is_identity:
                break
            if i == self.sample_layer_num -1:
                rank_index = True
            x, global_index_t, global_index_s, removed_index_s, attn ,attentive_scores,attn_list, global_index= \
                blk(x, global_index_t, global_index_s, mask_x, ce_template_mask, ce_keep_rate,rank_index,center_map = center_map)
     
            if removed_index_s is not None:
                removed_indexes_s.append(removed_index_s)

        x = self.norm(x)
        lens_x_new = global_index_s.shape[1]
        lens_z_new = global_index_t.shape[1]

        z = x[:, :lens_z_new]
        x = x[:, lens_z_new:]
        if removed_indexes_s and removed_indexes_s[0] is not None:
            removed_indexes_cat = torch.cat(removed_indexes_s, dim=1)

            pruned_lens_x = lens_x - lens_x_new
            pad_x = torch.zeros([B, pruned_lens_x, x.shape[2]], device=x.device)
            x = torch.cat([x, pad_x], dim=1)
            index_all = torch.cat([global_index_s, removed_indexes_cat], dim=1)
            # recover original token order
            C = x.shape[-1]
            # x = x.gather(1, index_all.unsqueeze(-1).expand(B, -1, C).argsort(1))
            x = torch.zeros_like(x).scatter_(dim=1, index=index_all.unsqueeze(-1).expand(B, -1, C).to(torch.int64),
                                             src=x)

        # x = recover_tokens(x, lens_z_new, lens_x, mode=self.cat_mode)
        # rank_index =  recover_index(global_index_s)
        # re-concatenate with the template, which may be further used by other modules
        x = torch.cat([z, x], dim=1)
        # x_map = (x @ x.transpose(-2, -1))/x.shape[2]
        aux_dict = {
            "attn": attn,
            "removed_indexes_s": removed_indexes_s,  # used for visualization
            "reserved_indexes_s": global_index,

            # "pred_score": pred_score,
            # "student_attn_list":attn_list,
            # "student_map":x_map
        }


        return x, aux_dict

    def forward(self, z, x, template_anno_list = None,ce_template_mask=None, ce_keep_rate=None,
                tnc_keep_rate=None,
                return_last_attn=False,search_arc = False,center_map = None):


        result = self.forward_features(z, x, ce_template_mask=ce_template_mask,
                                                              ce_keep_rate=ce_keep_rate,center_map =center_map)
        return result 
def calc_dropout(dropout, sample_embed_dim, super_embed_dim):
    return dropout * 1.0 * sample_embed_dim / super_embed_dim

def _create_vision_transformer(pretrained=False, **kwargs):
    model = VisionTransformerCESP(**kwargs)

    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")
            # if 'mae' in pretrained:
            #     updated_state_dict = rename_keys_with_mae_check(checkpoint["model"])
            #     missing_keys, unexpected_keys = model.load_state_dict(updated_state_dict, strict=True)
            # else:
            if 'small' in pretrained:
                missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=True)
            else:
                missing_keys, unexpected_keys = model.load_state_dict(checkpoint["model"], strict=True)
            print('Load pretrained model from: ' + pretrained)

    return model


def vit_base_patch16_224_ce_super(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    # model_kwargs = dict(
    #     patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model_kwargs = dict(
        patch_size=16, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model


# def vit_large_patch16_224_ce(pretrained=False, **kwargs):
#     """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
#     """
#     model_kwargs = dict(
#         patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
#     model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
#     return model

def rename_keys_with_mae_check(state_dict):
    updated_state_dict = {}
    for key, value in state_dict.items():
        # Only rename keys if "mae" is in the key
        
        # key = key.replace('norm1', 'attn_layer_norm')  # Replace norm1
        # key = key.replace('norm2', 'ffn_layer_norm')  # Replace norm2
        # key = key.replace('patch_embed', 'patch_embed_super')  # Replace patch_embed
        # key = re.sub(r'\.mlp\.fc1', '.fc1', key)  # Replace .mlp.fc1
        # key = re.sub(r'\.mlp\.fc2', '.fc2', key)  # Replace .mlp.fc2

        # Add the updated key-value pair to the new state dictionary
        updated_state_dict[key] = value
    return updated_state_dict