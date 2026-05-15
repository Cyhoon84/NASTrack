import os
# loss function related
from lib.utils.box_ops import giou_loss,calculate_attention_score_distillation_loss
from torch.nn.functional import l1_loss
from torch.nn import BCEWithLogitsLoss
# train pipeline related
from lib.train.trainers import LTRTrainer
# distributed training related
from torch.nn.parallel import DistributedDataParallel as DDP
# some more advanced functions
from .base_functions import *
# network related
from lib.models.ostrack import build_ostrack
# forward propagation related
from lib.train.actors import OSTrackDistillActor
# for import modules
import importlib
from lib.supernet.elitepool import PrioritizedBoard
from ..utils.focal_loss import FocalLoss
# from lib.models.seqtrack import build_seqtrack


def run(settings):
    settings.description = 'Training script for STARK-S, STARK-ST stage1, and STARK-ST stage2'

    # update the default configs with config file
    if not os.path.exists(settings.cfg_file):
        raise ValueError("%s doesn't exist." % settings.cfg_file)
    config_module = importlib.import_module("lib.config.%s.config" % settings.script_name)
    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file)
    if settings.mode == "retrain":
        config_module.update_config_from_file(settings.retrain_file)
    if settings.local_rank in [-1, 0]:
        print("New configuration is shown below.")
        for key in cfg.keys():
            print("%s configuration:" % key, cfg[key])
            print('\n')
    
    # update the default teacher configs with teacher config file
    if not os.path.exists(settings.cfg_file_teacher):
        raise ValueError("%s doesn't exist." % settings.cfg_file_teacher)
    config_module_teacher = importlib.import_module("lib.config.%s.config" % settings.script_teacher)
    # cfg_teacher = config_module_teacher.cfg
    cfg_teacher = config_module_teacher.update_config_from_file(settings.cfg_file_teacher)
    if settings.local_rank in [-1, 0]:
        print("New teacher configuration is shown below.")
        for key in cfg_teacher.keys():
            print("%s configuration:" % key, cfg_teacher[key])
            print('\n')

    assert cfg is not cfg_teacher
    # update settings based on cfg
    update_settings(settings, cfg)

    # Record the training log
    log_dir = os.path.join(settings.save_dir, 'logs')
    if settings.local_rank in [-1, 0]:
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
    settings.log_file = os.path.join(log_dir, "%s-%s.log" % (settings.script_name, settings.config_name))

    # Build dataloaders
    loader_train, loader_val = build_dataloaders(cfg, settings)

    cfg.TRAIN.DISTILL = True
    cfg_teacher.TRAIN.DISTILL = True

    # Create network
    if settings.script_name == "ostrack":
        net = build_ostrack(cfg, settings)
        choices = {'num_heads': cfg.SEARCH_SPACE.NUM_HEADS, 'mlp_ratio': cfg.SEARCH_SPACE.MLP_RATIO,
                   'embed_dim': cfg.SEARCH_SPACE.EMBED_DIM, 'depth': cfg.SEARCH_SPACE.DEPTH,
                   'pruning_ratio':cfg.SEARCH_SPACE.PRUNING_RATIO}
    else:
        raise ValueError("illegal script name")
    if settings.script_teacher == "ostrack_teacher":
        net_teacher = build_ostrack(cfg_teacher, settings,training=False)
    # elif settings.script_teacher == "seqtrack_teacher":
    #     net_teacher = build_seqtrack(cfg)  
    
    else:
        raise ValueError("illegal script teacher name")
    # wrap networks to distributed one
    net.cuda()
    net_teacher.cuda()
    net_teacher.eval()
    if settings.local_rank != -1:
        '''torch.nn.SyncBatchNorm.convert_sync_batchnorm是为了BN层同步，在单机多卡下模拟单机单卡，必要性依赖于单卡batchsize大小'''
        # net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)  # add syncBN converter
        '''完成模型封装，将模型复制到GPU上'''
        net = DDP(net, device_ids=[settings.local_rank], find_unused_parameters=True)
        net_teacher = DDP(net_teacher, device_ids=[settings.local_rank])
        settings.device = torch.device("cuda:%d" % settings.local_rank)
    else:
        settings.device = torch.device("cuda:0")
    settings.deep_sup = getattr(cfg.TRAIN, "DEEP_SUPERVISION", False)
    settings.distill = getattr(cfg.TRAIN, "DISTILL", False)
    settings.distill_loss_type = getattr(cfg.TRAIN, "DISTILL_LOSS_TYPE", "KL")
    # Loss functions and Actors
    if settings.script_name == "ostrack":
        focal_loss = FocalLoss()
        objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': focal_loss, 'cls': BCEWithLogitsLoss(),'rank':calculate_attention_score_distillation_loss}
        loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1., 'cls': 1.0}
        # 可以返回backbone输出和loss的对象
        if settings.script_teacher == "ostrack_teacher":
            actor = OSTrackDistillActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings,net_teacher=net_teacher, cfg=cfg)
    else:
        raise ValueError("illegal script name")
    if settings.mode == "retrain":
        settings.retrain_choices = {'num_heads': cfg.RETRAIN.NUM_HEADS, 'mlp_ratio': cfg.RETRAIN.MLP_RATIO,
                                    'embed_dim': [cfg.RETRAIN.EMBED_DIM] * cfg.RETRAIN.DEPTH,
                                    'layer_num': cfg.RETRAIN.DEPTH,'pruning_ratio':cfg.RETRAIN.PRUNING_RATIO}

    # if cfg.TRAIN.DEEP_SUPERVISION:
    #     raise ValueError("Deep supervision is not supported now.")

    # Optimizer, parameters, and learning rates
    optimizer, lr_scheduler = get_optimizer_scheduler(net, cfg)
    use_amp = getattr(cfg.TRAIN, "AMP", False)
    prioritized_board = PrioritizedBoard(cfg)
    trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler, use_amp=use_amp,
                         choices=choices,prioritized_board = prioritized_board)


    # train process
    trainer.train(cfg.TRAIN.EPOCH, load_latest=True, fail_safe=True,distill=True)
