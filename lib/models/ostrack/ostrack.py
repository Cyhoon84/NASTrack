"""
Basic OSTrack model.
"""
import math
import os
from typing import List

import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones
from lib.models.ostrack.vit_ce import fast_itpn_small_1600e_1k_super,fast_itpn_tiny_1600e_1k_super,fast_itpn_base_1600e_1k_super
from lib.models.layers.head import build_box_head
from lib.models.ostrack.vit import vit_base_patch16_224
from lib.models.ostrack.vit_ce import vit_large_patch16_224_ce, vit_base_patch16_224_ce
from lib.models.ostrack.vit_ce_super import vit_base_patch16_224_ce_super
from lib.utils.box_ops import box_xyxy_to_cxcywh
from lib.models.ostrack.utils import get_orthogonal_token, merge

class OSTrack(nn.Module):
    """ This is the base class for OSTrack """

    def __init__(self, transformer, box_head, aux_loss=False, head_type="CORNER"):
        """ Initializes the model.
        Parameters:
            transformer: torch module of the transformer architecture.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.backbone = transformer
        self.box_head = box_head


        self.aux_loss = aux_loss
        self.head_type = head_type

        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)
        
        

    def forward(self, template: torch.Tensor,
                search: torch.Tensor,template_anno_list=None,
                ce_template_mask=None,
                ce_keep_rate=None,
                return_last_attn=False,center_map = None):
        result = self.backbone(template, search,template_anno_list = template_anno_list,
                               ce_template_mask=ce_template_mask,
                               ce_keep_rate=ce_keep_rate,
                               return_last_attn=return_last_attn,center_map = center_map)

        # Forward head
        # feat_last = x
        # if template_anno_list is not None :
        #     x = result[0]
        #     feat_last = x
        #     if isinstance(x, list):
        #         feat_last = x[-1]
        #     out = self.forward_head(feat_last, None)
        #     out["rank_index"] = result[1]
            
        
        x = result[0]
        aux_dict = result[1]
        feat_last = x
        if isinstance(x, list):
            feat_last = x[-1]
        out = self.forward_head(feat_last, None)

        out.update(aux_dict)
        out['backbone_feat'] = x
        return out

    def forward_head(self, cat_feature, gt_score_map=None):
        """
        cat_feature: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        enc_opt = cat_feature[:, -self.feat_len_s:]  # encoder output for the search region (B, HW, C)
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)

        if self.head_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            # outputs_coord = box_xyxy_to_cxcywh(bbox)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map}
            return out
        else:
            raise NotImplementedError


def build_ostrack(cfg, settings, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))  # This is your Project Root
    pretrained_path = os.path.join(current_dir, '../../../pretrained_models')
    if cfg.MODEL.PRETRAIN_FILE and ('OSTrack' not in cfg.MODEL.PRETRAIN_FILE) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
    else:
        pretrained = ''
    # ------------------no pretrained mode-------------------
    # pretrained = ''

    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224':
        backbone = vit_base_patch16_224(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce_super':
        # backbone = vit_base_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
        #                                    ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
        #                                    ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
        #                                    )
        backbone = vit_base_patch16_224_ce_super(pretrained, embed_dim=cfg.SUPERNET.EMBED_DIM,
                                                 depth=cfg.SUPERNET.DEPTH, num_heads=cfg.SUPERNET.NUM_HEADS,
                                                 mlp_ratio=cfg.SUPERNET.MLP_RATIO,
                                                 drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                                 ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                                 ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                                 change_qkv=settings.change_qkv,cfg=cfg
                                                 )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce':

        backbone = vit_base_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_large_patch16_224_ce':
        backbone = vit_large_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                            ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                            ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                            )

        hidden_dim = 1
        patch_start_index = 1
    elif cfg.MODEL.BACKBONE.TYPE == 'fastitpns':
        
        backbone = fast_itpn_small_1600e_1k_super(pretrained,cfg.MODEL.BACKBONE.TYPE,pos_type='index',
                                                 drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                                 search_size=256,
                                                 template_size=128,
                                                 drop_rate = 0.0,
                                                 ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                                 ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                                 change_qkv=settings.change_qkv,cfg=cfg,
                                                 init_values=0.1,drop_block_rate=None,
                                                use_mean_pooling=True,grad_ckpt=True,
                                                token_type_indicate=True
                                                 )
        hidden_dim = backbone.embed_dim
        # patch_start_index = 1
    
    elif cfg.MODEL.BACKBONE.TYPE == 'fastitpnt':
        
        backbone = fast_itpn_tiny_1600e_1k_super(pretrained,cfg.MODEL.BACKBONE.TYPE,pos_type='index',
                                                 drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                                 search_size=256,
                                                 template_size=128,
                                                 drop_rate = 0.0,
                                                 ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                                 ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                                 change_qkv=settings.change_qkv,cfg=cfg,
                                                 init_values=0.1,drop_block_rate=None,
                                                use_mean_pooling=True,grad_ckpt=True,
                                                token_type_indicate=True
                                                 )
        hidden_dim = backbone.embed_dim
        # patch_start_index = 1
    
    elif cfg.MODEL.BACKBONE.TYPE == 'fastitpnb':
        
        backbone = fast_itpn_base_1600e_1k_super(pretrained,cfg.MODEL.BACKBONE.TYPE,pos_type='index',
                                                 drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                                 search_size=256,
                                                 template_size=128,
                                                 drop_rate = 0.0,
                                                 ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                                 ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                                 change_qkv=settings.change_qkv,cfg=cfg,
                                                 init_values=0.1,drop_block_rate=None,
                                                use_mean_pooling=True,grad_ckpt=True,
                                                token_type_indicate=True
                                                 )
        hidden_dim = backbone.embed_dim

    else:
        raise NotImplementedError
    if cfg.MODEL.BACKBONE.TYPE != 'fastitpnb':
        backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)

    model = OSTrack(
        backbone,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
    )


    return model
