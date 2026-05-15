from . import BaseActor
from lib.utils.misc import NestedTensor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy,box_cxcywh_to_xywh
import torch
from lib.utils.merge import merge_template_search
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from lib.utils.utils import cross_entropy_loss_with_soft_target
from lib.utils.box_ops import calculate_attention_score_distillation_loss
from torch.nn import  MSELoss
from ...utils.centermap import compute_flattened_centerness
loss_mse = MSELoss()
class OSTrackDistillActor(BaseActor):
    """ Actor for training OSTrack models """

    def __init__(self, net, objective, loss_weight, settings,net_teacher,cfg=None,evolution=False):
        super().__init__(net,objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg
        self.evolution=evolution
        self.net_teacher = net_teacher.eval()
        self.center_map = compute_flattened_centerness(image_size=self.cfg.DATA.TEMPLATE.SIZE,
                                                  device=settings.device)
    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        # forward pass
        out_dict= self.forward_pass(data)
        with torch.no_grad():
            out_dict_teacher = self.forward_pass_teacher(data)
        # compute losses
        loss, status = self.compute_losses(out_dict,data,out_dict_teacher)

        return loss, status, out_dict

    def forward_pass_teacher(self, data):
        # assert len(data['template_images']) == 1 # [1, 8, 3, 128, 128]
        # assert len(data['search_images']) == 1 # [1, 8, 3, 256, 256]

        # template_list = []
        # for i in range(self.settings.num_template):
        #     template_img_i = data['template_images'][i].view(-1,
        #                                                      *data['template_images'].shape[2:])  # (batch, 3, 128, 128)
        #     # template_att_i = data['template_att'][i].view(-1, *data['template_att'].shape[2:])  # (batch, 128, 128)
        #     template_list.append(template_img_i)

        # search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 3, 320, 320)
        # # search_att = data['search_att'][0].view(-1, *data['search_att'].shape[2:])  # (batch, 320, 320)

        # box_mask_z = None
        # ce_keep_rate = None

        # if len(template_list) == 1:
        #     template_list = template_list[0]

        # out_dict = self.net_teacher(template=template_list,
        #                     search=search_img,
        #                     ce_template_mask=box_mask_z,
        #                     ce_keep_rate=ce_keep_rate,
        #                     return_last_attn=False)
        # currently only support 1 template and 1 search region
        assert len(data['template_images']) == 1 # [1, 8, 3, 128, 128]
        assert len(data['search_images']) == 1 # [1, 8, 3, 256, 256]

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])  # (batch, 3, 128, 128)
            # template_att_i = data['template_att'][i].view(-1, *data['template_att'].shape[2:])  # (batch, 128, 128)
            template_list.append(template_img_i)
        
        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 3, 320, 320)
        # search_att = data['search_att'][0].view(-1, *data['search_att'].shape[2:])  # (batch, 320, 320)

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                            data['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            # 从20开始到70逐渐升到0.7 过了70 全是0.7
            # supernet 怎么修改？？？？
            if self.evolution:
                ce_keep_rate = None

            else:
                ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=0.6)
            # ce_keep_rate=None

        if len(template_list) == 1:
            template_list = template_list[0]
        template_anno_list = data['template_anno']
        out_dict = self.net_teacher(template=template_list,
                            search=search_img,
                            template_anno_list = template_anno_list,
                            ce_template_mask=box_mask_z,
                            ce_keep_rate=ce_keep_rate,
                            return_last_attn=False)

        return out_dict
    
    def forward_pass(self, data):
        # currently only support 1 template and 1 search region
        assert len(data['template_images']) == 1 # [1, 8, 3, 128, 128]
        assert len(data['search_images']) == 1 # [1, 8, 3, 256, 256]

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])  # (batch, 3, 128, 128)
            # template_att_i = data['template_att'][i].view(-1, *data['template_att'].shape[2:])  # (batch, 128, 128)
            template_list.append(template_img_i)
        # center_map = compute_flattened_centerness(image_size=self.cfg.DATA.TEMPLATE.SIZE,
        #                                           device=template_list[0].device)
        
        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 3, 320, 320)
        # search_att = data['search_att'][0].view(-1, *data['search_att'].shape[2:])  # (batch, 320, 320)
        
        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                            data['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            # 从20开始到70逐渐升到0.7 过了70 全是0.7
            # supernet 怎么修改？？？？
            if self.evolution:
                ce_keep_rate = None

            else:
                ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=0.6)
            # ce_keep_rate=None

        if len(template_list) == 1:
            template_list = template_list[0]

        out_dict = self.net(template=template_list,
                            search=search_img,
                            template_anno_list = None,
                            ce_template_mask=box_mask_z,
                            ce_keep_rate=ce_keep_rate,
                            return_last_attn=False,center_map =self.center_map)

        return out_dict

    def compute_losses(self, pred_dict, gt_dict, pred_dict_teacher = None,return_status=True):
        # gt gaussian map
        gt_bbox = gt_dict['search_anno'][-1]  # (Ns, batch, 4) (x1,y1,w,h) -> (batch, 4)
        gt_gaussian_maps = generate_heatmap(gt_dict['search_anno'], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)
        
        # Get boxes   
        pred_boxes = pred_dict['pred_boxes']
        pred_boxes_teacher = pred_dict_teacher['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)  # (B,N,4) --> (BN,4) (x1,y1,x2,y2)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0,
                                                                                                           max=1.0)  # (B,4) --> (B,1,4) --> (BN,4)
        pred_boxes_vec_teacher = box_cxcywh_to_xyxy(pred_boxes_teacher).view(-1, 4)                                                                                            
        # compute giou and iou
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        try:
            _, iou_teacher = self.objective['giou'](pred_boxes_vec_teacher, gt_boxes_vec)  # (BN,4) (BN,4)
        except:
            iou_teacher = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        # compute l1 loss
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        # compute location loss
        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)
        # weighted sum
        if pred_dict_teacher is not None:
            distill_loss = self.distill_losses(pred_dict_teacher,pred_dict)
        else :
            distill_loss = torch.tensor(0.0, device=l1_loss.device)
        loss = self.loss_weight['giou'] * giou_loss + self.loss_weight['l1'] * l1_loss + self.loss_weight['focal'] * location_loss \
                    + distill_loss
        if return_status:
            # status for log
            mean_iou = iou.detach().mean()
            mean_iou_teacher = iou_teacher.detach().mean()
            status = {"Loss/total": loss.item(),
                      "Loss/giou": giou_loss.item(),
                      "Loss/l1": l1_loss.item(),
                      "Loss/location": location_loss.item(),
                      "distill_loss": distill_loss.item() ,
                      "IoU": mean_iou,
                      "IoU_teacher": mean_iou_teacher.item()}
            return loss, status
        else:
            return loss

    # def compute_distill_losses(self,pred_dict_teacher,pred_dict,return_status=True):
    #     # gt gaussian map  xywh
    #     # pred_dict_teacher  cxcywh
    #     teacher_bbox = box_cxcywh_to_xywh(pred_dict_teacher['pred_boxes']).permute(1,0,2)
    #     teacher_gaussian_maps = generate_heatmap(teacher_bbox, self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
    #     teacher_gaussian_maps = teacher_gaussian_maps[-1].unsqueeze(1)
    #     # Get boxes
    #     pred_boxes = pred_dict['pred_boxes']
    #     pred_boxes_teacher = pred_dict_teacher['pred_boxes']

    #     if torch.isnan(pred_boxes).any():
    #         raise ValueError("Network outputs is NAN! Stop Training")
    #     pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)  # (B,N,4) --> (BN,4) (x1,y1,x2,y2)
    #     pred_boxes_vec_teacher = box_cxcywh_to_xyxy(pred_boxes_teacher).view(-1, 4)

    #     # compute giou and iou
    #     try:
    #         giou_loss, iou = self.objective['giou'](pred_boxes_vec, pred_boxes_vec_teacher)  # (BN,4) (BN,4)
    #     except:
    #         giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
    #     # compute l1 loss
    #     distill_loss_logits = self.objective['l1'](pred_boxes_vec,pred_boxes_vec_teacher)
    #     # compute location loss
    #     if 'score_map' in pred_dict:
    #         location_loss = self.objective['focal'](pred_dict['score_map'], teacher_gaussian_maps)
    #     else:
    #         location_loss = torch.tensor(0.0, device=distill_loss_logits.device)
    #     # weighted sum
    #     loss = self.loss_weight['giou'] * giou_loss + self.loss_weight['l1'] * distill_loss_logits + self.loss_weight['focal'] * location_loss
    #     if return_status:
    #         # status for log
    #         mean_iou = iou.detach().mean()
    #         status = {"Loss/total": loss.item(),
    #                   "Loss/giou": giou_loss.item(),
    #                   "Loss/l1": distill_loss_logits.item(),
    #                   "Loss/location": location_loss.item(),
    #                   "IoU": mean_iou}
    #         return loss, status
    #     else:
    #         return loss

    def distill_losses(self, pred_dict_teacher, pred_dict, ):

        # Get boxes
        pred_boxes = pred_dict['pred_boxes']
        # student_map = pred_dict["student_map"]
        # attention_scores = pred_dict['pred_score']
        # student_attn_list = pred_dict['student_attn_list']
        pred_boxes_teacher = pred_dict_teacher['pred_boxes']
        # teacher_map  = pred_dict_teacher["teacher_map"]
        # target_attention_score = pred_dict_teacher['rank_index']
        # teacher_attn_list = pred_dict_teacher["teacher_attn_list"]
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)  # (B,N,4) --> (BN,4) (x1,y1,x2,y2)
        pred_boxes_vec_teacher = box_cxcywh_to_xyxy(pred_boxes_teacher).view(-1, 4)

        # compute giou and iou
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, pred_boxes_vec_teacher)  # (BN,4) (BN,4)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        # compute l1 loss
        distill_loss_logits = self.objective['l1'](pred_boxes_vec, pred_boxes_vec_teacher)
        # # compute location loss
        # rank_distill = calculate_attention_score_distillation_loss(target_attention_score,attention_scores)
        # deep_atten_distill = loss_mse(student_attn_list[0].mean(dim=1), teacher_attn_list[0].mean(dim=1).detach()) + loss_mse(student_attn_list[1].mean(dim=1), teacher_attn_list[1].mean(dim=1).detach()) + loss_mse(student_attn_list[2].mean(dim=1), teacher_attn_list[2].mean(dim=1).detach())
        head_distill = loss_mse(pred_dict["score_map"],pred_dict_teacher["score_map"])+loss_mse(pred_dict["size_map"],pred_dict_teacher["size_map"])+\
            loss_mse(pred_dict["offset_map"],pred_dict_teacher["offset_map"])
        # loss_mse(pred_dict["score_map"],pred_dict_teacher["score_map"])+

        # loss =  10 * loss_mse(student_map,teacher_map.detach())
        distill_loss = self.loss_weight['giou']* giou_loss + self.loss_weight['l1']* distill_loss_logits
        return distill_loss