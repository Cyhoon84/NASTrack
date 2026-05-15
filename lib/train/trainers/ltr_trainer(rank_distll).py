import os
import datetime
import random
from collections import OrderedDict
import pickle
import glob
import numpy as np
from copy import deepcopy
from lib.train.admin import multigpu
from lib.train.data.wandb_logger import WandbWriter
from lib.train.trainers import BaseTrainer
from lib.train.admin import AverageMeter, StatValue
from lib.train.admin import TensorboardWriter
import torch
import time
from lib.utils.box_ops import calculate_attention_score_distillation_loss
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler
import torch.distributed as dist
from lib.utils.misc import get_world_size
from lib.utils.centermap import calculate_iou
from lib.utils.utils import reduce_status
from lib.utils.focal_loss import cross_entropy_loss_with_soft_target
class LTRTrainer(BaseTrainer):
    def __init__(self, actor, loaders, optimizer, settings, lr_scheduler=None, use_amp=False, choices=None,prioritized_board = None):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        super().__init__(actor, loaders, optimizer, settings, lr_scheduler)

        self._set_default_settings()
        self.last_iou = 0
        # Initialize statistics variables
        self.stats = OrderedDict({loader.name: None for loader in self.loaders})
        self.Prioritized_board = prioritized_board
        # Initialize tensorboard and wandb
        self.wandb_writer = None
        if settings.local_rank in [-1, 0]:
            tensorboard_writer_dir = os.path.join(self.settings.env.tensorboard_dir, self.settings.project_path)
            if not os.path.exists(tensorboard_writer_dir):
                os.makedirs(tensorboard_writer_dir)
            self.tensorboard_writer = TensorboardWriter(tensorboard_writer_dir, [l.name for l in loaders])

            if settings.use_wandb:
                world_size = get_world_size()
                cur_train_samples = self.loaders[0].dataset.samples_per_epoch * max(0, self.epoch - 1)
                interval = (world_size * settings.batchsize)  # * interval
                self.wandb_writer = WandbWriter(settings.project_path[6:], {}, tensorboard_writer_dir,
                                                cur_train_samples, interval)

        self.move_data_to_gpu = getattr(settings, 'move_data_to_gpu', True)
        self.settings = settings
        self.use_amp = use_amp
        self.choices = choices
        if use_amp:
            self.scaler = GradScaler()


    def validate_on_validation_set(self, config, val_loader, num_batches=5):
        """在验证集上验证并计算平均损失."""
        self.actor.net.eval()  # 切换到评估模式
        depth, mlp_ratio, num_heads, embed_dim, pruning_ratio = decode_cand_tuple(config)
        sampled_config = {}
        sampled_config['layer_num'] = depth
        sampled_config['mlp_ratio'] = mlp_ratio
        sampled_config['num_heads'] = num_heads
        sampled_config['embed_dim'] = [embed_dim] * depth
        sampled_config['pruning_ratio'] = pruning_ratio
        net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net
        net.backbone.set_sample_config(config=sampled_config)
        net.box_head.set_sample_config(config=sampled_config)
        total_iou = 0
        count = 0
        
        with torch.no_grad():
            for i, data in enumerate(val_loader, 1):
                
                if i >= num_batches:
                    break
                if self.move_data_to_gpu:
                    data = data.to(self.device)
                
                data['epoch'] = self.epoch
                data['settings'] = self.settings

                # 计算损失
                _, stats, _ = self.actor(data)
                stats = reduce_status(stats,dist.get_world_size()) 
                iou = stats.get('IoU', None)
                total_iou += iou
                count += 1
        avg_iou = total_iou / count if count > 0 else float('inf')
        if dist.get_rank() == 0 :
            print(f'RANK:{dist.get_rank()} validation done. config:{sampled_config["pruning_ratio"]}！IoU:{avg_iou}')
        return avg_iou

    def save_bad_configs(self, epoch, filename_prefix="../../../bad_configs/bad_configs_epoch"):
        """Save self.bad_configs to a unique pickle file for each epoch."""
        filename = f"{filename_prefix}_{epoch}.pkl"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "wb") as f:
            pickle.dump(self.bad_configs, f)

    def load_bad_configs(self, epoch, filename_prefix="bad_configs/bad_configs_epoch"):
        """Load bad_configs from a specific epoch file if it exists, otherwise initialize as an empty list."""
        filename = f"{filename_prefix}_{epoch}.pkl"
        if os.path.exists(filename):
            with open(filename, "rb") as f:
                self.bad_configs = pickle.load(f)
        else:
            self.bad_configs = []

    def _set_default_settings(self):
        # Dict of all default values
        default = {'print_interval': 10,
                   'print_stats': None,
                   'description': ''}

        for param, default_value in default.items():
            if getattr(self.settings, param, None) is None:
                setattr(self.settings, param, default_value)

    def sample_configs(self, choices):
        cand_list = list()
        config = {}
        dimensions = ['mlp_ratio', 'num_heads']
        depth = random.choice(choices['depth'])
        cand_list.append(depth)
        for dimension in dimensions:
            config[dimension] = [random.choice(choices[dimension]) for _ in range(depth)]
            cand_list.extend(config[dimension])
            # 采样时排除黑名单中的 pruning_ratio 配置
        while True:
            pruning_ratio = [1 if i < 3 else random.choice(choices['pruning_ratio']) for i in range(depth)]
            # print(f'Epoch:{self.epoch}/Rank:{dist.get_rank()}:search for pruning not in {self.bad_configs}')
            if pruning_ratio not in self.bad_configs:  # 检查是否在黑名单中
                config['pruning_ratio'] = pruning_ratio
                break  # 找到有效的配置，退出循环

        # 然后将其重复 depth 次。每个元素都是从 choices['embed_dim'] 中随机选择的一个值。
        # while True:
        #     config['pruning_ratio'] = [1 if i < 3 else random.choice(choices['pruning_ratio']) for i in range(depth)]
        #
        #     # Calculate the product of the values in config['pruning_ratio']
        #     product = np.prod(config['pruning_ratio'])
        #
        #     # If the product is >= 0.14, break the loop
        #     if product >= 0.14:
        #         break

        config['embed_dim'] = [random.choice(choices['embed_dim'])] * depth
        cand_list.append(config['embed_dim'][0])
        cand_list.extend(config['pruning_ratio'])
        config['layer_num'] = depth
        return config, cand_list

    # torch.autograd.set_detect_anomaly(True)

    # def gather_and_deduplicate(self, local_bad_configs):
    #     # 创建一个空的列表用于汇总 bad_configs
        
    #     local_tensors = [torch.tensor(config, dtype=torch.float32) for config in local_bad_configs]
    #     gathered_configs = [None for _ in range(dist.get_world_size())]
    #     print(f"Process {dist.get_rank()} before all_gather")
    #     dist.all_gather_object(gathered_configs, local_tensors)
    #     print(f"Process {dist.get_rank()} after all_gather")
    #     # 将张量合并为单一列表并去重
    #     unique_configs = set()

    #     for process_configs in gathered_configs:
    #         if process_configs:
    #             for config_tensor in process_configs:
    #                 config_list = tuple(config_tensor.tolist())  # 转换为 tuple，使其可哈希
    #                 unique_configs.add(config_list)

    #     # 转换为最终列表
    #     combined_unique_configs = [[round(element, 1) for element in config] for config in unique_configs]
    #     return combined_unique_configs
    def gather_and_deduplicate(self, local_bad_configs):

        # 创建一个空的列表用于汇总 bad_configs
        gathered_configs = [None for _ in range(dist.get_world_size())]
        
        # 打印当前进程的状态，查看是否成功收集数据
        
        dist.all_gather_object(gathered_configs, local_bad_configs)
        
        
        # 将配置和参数合并为一个列表并去重
        unique_configs = set()

        for process_configs in gathered_configs:
            if process_configs:  # 确保进程有数据
                for config, n_parameters in process_configs:
                    # 将每个配置转换为 tuple，使其可哈希，参数也是配置的一部分
                    config_list = tuple(config)  # 假设 config 已经是一个合适的可哈希结构
                    unique_configs.add((config_list, n_parameters))  # 添加整个元组（config, n_parameters）

        # 打印汇总结果
        
        # 转换为最终列表
        combined_unique_configs = [
            (list(config[:-8])+[round(element, 1) for element in config[-8:]], n_parameters)  # 四舍五入配置元素，保留 n_parameters
            for config, n_parameters in unique_configs
        ]
        
        return combined_unique_configs
    def cycle_dataset(self, loader):
        """Do a cycle of training or validation."""
        # 设置为训练模式
        self.actor.train(loader.training)
        # 是否计算梯度
        torch.set_grad_enabled(loader.training)
        # 初始化时间
        self._init_timing()
        # enumerate(loader, 1)起始索引为1
        prev_iou = self.last_iou
        local_bad_pr = []
        local_bad_configs = []
        all_bad_configs = []
        
        world_size = dist.get_world_size() if self.settings.local_rank != -1 else 1
        
        # world_size = 1

        for i, data in enumerate(loader, 1):
            self.data_read_done_time = time.time()
            # get inputs 放到GPU上
            if self.move_data_to_gpu:
                data = data.to(self.device)
            # if i%10 == 0:
                
            #     print(f'RANK: {dist.get_rank()}, {data["search_anno"][0,25]}')
            self.data_to_gpu_time = time.time()
            token_indexes = []
            frame_ious = []
            elite_indexes = []
            rand_iou = 0
            rand_cand = None
            elite_prec = None
            elite_indice = None
            cand_flops = 0
            data['epoch'] = self.epoch
            data['settings'] = self.settings
            # forward pass
            net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net
            rand_elites = self.Prioritized_board.get_elite_with_prob()
            
            if not self.use_amp :
                if loader.training:
                    self.optimizer.zero_grad()
                    if self.settings.mode == "retrain":
                        config = self.settings.retrain_choices
                        net.backbone.set_sample_config(config=config)
                        net.box_head.set_sample_config(config=config)
                        loss, stats1, _ = self.actor(data)
                        loss.backward()

                    elif rand_elites:
                        with torch.no_grad():
                            for index, elite in rand_elites.items():
                                net.backbone.set_sample_config(config=elite[2])
                                net.box_head.set_sample_config(config=elite[2])
                                # loss, stats, reserved_tokens = self.actor(data)
                                output = self.actor.forward_pass(data)
                                token_indexes.append(output['reserved_indexes_s'])
                                elite_indexes.append(index)
                            # randomly select an arch from search space
                            config, config_list = self.sample_configs(choices=self.choices)
                            net.backbone.set_sample_config(config=config)
                            net.box_head.set_sample_config(config=config)
                            n_parameters = net.backbone.get_sampled_params_numel(config) \
                                        + net.box_head.calc_sampled_param_num(config)
                            output = self.actor.forward_pass(data)
                    
                            
                            #self.add2blacklist(iou, config, config_list, n_parameters, data['epoch'], prev_iou, local_bad_configs)
                        
                        # record config, reserved tokens
                        # rand_iou = iou
                        rand_cand = config
                        cand_flops = net.backbone.get_complexity(config['layer_num'])

                        token_indexes.append(output['reserved_indexes_s'])
                        target_token = token_indexes[-1]

                        for prev_tokens in token_indexes[:-1]:
                            iou = calculate_iou(prev_tokens,target_token)
                            frame_ious.append(iou)

                        # select the best match arch pair. jointly training
                        best_index = frame_ious.index(max(frame_ious)) if frame_ious else -1
                        
                        if best_index >=0 :
                            with torch.no_grad():
                            # selected_loss = loss_list[best_index]
                                elite_indice = elite_indexes[best_index]
                                net.backbone.set_sample_config(config=rand_elites[elite_indice][2])
                                net.box_head.set_sample_config(config=rand_elites[elite_indice][2])
                                output = self.actor.forward_pass(data)
                                soft_output =  clone_and_detach_dict(output)

                            net.backbone.set_sample_config(config)
                            net.box_head.set_sample_config(config)
                            output = self.actor.forward_pass(data)
                            rank_loss = calculate_attention_score_distillation_loss(soft_output["rank_index"],output["rank_index"])
                            loss, stats = self.actor.compute_losses(output,data,soft_output)
                            loss.backward()
                            loss, stats1,_ = self.actor(data)
                            loss.backward()
                            stats1 = reduce_status(stats1,world_size)
                            iou = stats1.get('IoU', None)
                            rand_iou = iou
                            self.add2blacklist(iou, config, config_list, n_parameters, data['epoch'], prev_iou, local_bad_configs)
                    else:
                        net.backbone.sample_max_subnet(self.choices)
                        net.box_head.sample_max_subnet(self.choices)
                        loss, stats, _ = self.actor(data)  
                        loss.backward()
                        for arch_id in range (1,3):
                            if arch_id == 3 :
                                net.backbone.sample_min_subnet(self.choices)
                                net.box_head.sample_min_subnet(self.choices)
                                loss, _ , _ = self.actor(data)
                                loss.backward()
                            else:
                                config, config_list = self.sample_configs(choices=self.choices)
                                net.backbone.set_sample_config(config=config)
                                net.box_head.set_sample_config(config=config)
                                n_parameters = net.backbone.get_sampled_params_numel(config) \
                                            + net.box_head.calc_sampled_param_num(config)
                                rand_cand = config
                                cand_flops = net.backbone.get_complexity(config['layer_num'])
                                loss, stats1, _ = self.actor(data)
                                loss.backward()
                                stats1 = reduce_status(stats1,world_size)
                                iou = stats1.get('IoU', None)
                                rand_iou = iou
                                # 判断 IoU 是否低于阈值,若是则加入备选黑名单
                                self.add2blacklist(iou, config, config_list, n_parameters, data['epoch'], prev_iou,
                                            local_bad_configs)
                            

                    
                elif not loader.training :
                    if self.settings.mode == "retrain":
                        config = self.settings.retrain_choices
                    else:
                        config, _ = self.sample_configs(choices=self.choices)
                    net.backbone.set_sample_config(config=config)
                    net.box_head.set_sample_config(config=config)
                    loss, stats1, _ = self.actor(data)
                    stats1 = reduce_status(stats1,world_size)

            else:
                '''混合精度训练'''
                with autocast():
                    loss, stats1, _ = self.actor(data)

            # backward pass and update weights
            if loader.training:
                self.Prioritized_board.update_prioritized_board(data['epoch'], rand_iou, cand_flops,
                                                                rand_cand,elite_prec, elite_indice, self.settings.local_rank)
            
            
                # if self.settings.local_rank == 0 and rand_elites:
                # if rand_elites:
                #     print(f"RANK:{self.settings.local_rank}:best arch in elite pool:arch:{self.Prioritized_board.prioritized_board[0][2]}, IoU:{self.Prioritized_board.prioritized_board[0][0]}, flops:{self.Prioritized_board.prioritized_board[0][1]}")
                
                if not self.use_amp:
                    if self.settings.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self.actor.net.parameters(), self.settings.grad_clip_norm)
                    self.optimizer.step()
                    # print('start optimizer')
                else:
                    '''避免精度变化带来的负面影响，对梯度进行缩放'''
                    self.scaler.scale(loss).backward()
                    if self.settings.grad_clip_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.actor.net.parameters(), self.settings.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            # update statistics
            batch_size = data['template_images'].shape[loader.stack_dim]
            self._update_stats(stats1, batch_size, loader)

            # print statistics
            self._print_stats(i, loader, batch_size)
            if loader.training and i % 50 == 0:
                prev_iou = self.stats[loader.name]["IoU"].avg

            # update wandb status
            # if self.wandb_writer is not None and i % self.settings.print_interval == 0:
            #     if self.settings.local_rank in [-1, 0]:
            #         self.wandb_writer.write_log(self.stats, self.epoch)

        # all_bad_pr = self.gather_and_deduplicate(local_bad_pr)
        # all_bad_configs = self.gather_and_deduplicate(local_bad_configs)

        ref_ious=[]
        config_iou_pairs = []
        ref_params = []
        # self.actor.net.eval()

        # all_bad_configs = self.gather_and_deduplicate(local_bad_configs) 
        if local_bad_configs:
            for config, n_parameters in local_bad_configs:
                iou = self.validate_on_validation_set(config, val_loader=self.loaders[1])
                ref_ious.append(iou)
                ref_params.append(n_parameters)
                config_iou_pairs.append((config,iou,n_parameters))
            # print(f'cofig_iou_pairs:{config_iou_pairs}')
        #-----------------------------------------------------------------------------------------------
            # 计算平均iou
            ref_iou = np.mean(ref_ious)
            ref_param = np.mean(ref_params)
            if dist.get_rank() == 0:
                print(f'RANK: {dist.get_rank()},reference iou:{ref_iou},reference param:{ref_param}')
            # 如果参数量差的不是很多的情况下还会有较低的IoU,则抛弃这个pruning ratio
            for config, iou, n_parameters in config_iou_pairs:
                if (iou < ref_iou) and (n_parameters >= ref_param) :
                    layer = config[0]
                    local_bad_pr.append(list(config[-layer:]))
                    if dist.get_rank() == 0 :
                        print(f'iou{iou} in val data is low and param:{n_parameters} is adequate,discard{list(config[-layer:])}')

        # all_bad_pr = self.gather_and_deduplicate(local_bad_pr) 
        self.bad_configs.extend(local_bad_pr)
        
            # 打印所有唯一的 bad_configs
            
        if self.settings.local_rank == 0:
            print(f'there are {len(self.bad_configs)} bad_configs already')
            # print(f'汇总所有 bad_configs: {self.bad_configs}')

        # calculate ETA after every epoch
        if self.settings.local_rank == 0:
            epoch_time = self.prev_time - self.start_time
            print("Epoch Time: " + str(datetime.timedelta(seconds=epoch_time)))
            print("Avg Data Time: %.5f" % (self.avg_date_time / self.num_frames * batch_size))
            print("Avg GPU Trans Time: %.5f" % (self.avg_gpu_trans_time / self.num_frames * batch_size))
            print("Avg Forward Time: %.5f" % (self.avg_forward_time / self.num_frames * batch_size))
        if loader.training:
            self.last_iou = self.stats[loader.name]["IoU"].avg

    # 一个epoch内做的循环
    def train_epoch(self):
        """Do one epoch for each loader."""
        for loader in self.loaders:
            if self.epoch % loader.epoch_interval == 0:
                # 2021.1.10 Set epoch
                if isinstance(loader.sampler, DistributedSampler):
                    # 保证训练的随机性，保证每次sampling的顺序不同
                    loader.sampler.set_epoch(self.epoch)
                self.cycle_dataset(loader)

        self._stats_new_epoch()
        if self.settings.local_rank in [-1, 0]:
            self._write_tensorboard()

    def _init_timing(self):
        self.num_frames = 0
        self.start_time = time.time()
        self.prev_time = self.start_time
        self.avg_date_time = 0
        self.avg_gpu_trans_time = 0
        self.avg_forward_time = 0

    def _update_stats(self, new_stats: OrderedDict, batch_size, loader):
        # Initialize stats if not initialized yet
        if loader.name not in self.stats.keys() or self.stats[loader.name] is None:
            self.stats[loader.name] = OrderedDict({name: AverageMeter() for name in new_stats.keys()})

        # add lr state
        if loader.training:
            # for cosinelr
            # lr_list = self.lr_scheduler.get_epoch_values(self.epoch)
            lr_list = self.lr_scheduler.get_last_lr()
            for i, lr in enumerate(lr_list):
                var_name = 'LearningRate/group{}'.format(i)
                if var_name not in self.stats[loader.name].keys():
                    self.stats[loader.name][var_name] = StatValue()
                self.stats[loader.name][var_name].update(lr)

        for name, val in new_stats.items():
            if name not in self.stats[loader.name].keys():
                self.stats[loader.name][name] = AverageMeter()
            self.stats[loader.name][name].update(val, batch_size)

    def _print_stats(self, i, loader, batch_size):
        self.num_frames += batch_size
        current_time = time.time()
        batch_fps = batch_size / (current_time - self.prev_time)
        average_fps = self.num_frames / (current_time - self.start_time)
        prev_frame_time_backup = self.prev_time
        self.prev_time = current_time

        self.avg_date_time += (self.data_read_done_time - prev_frame_time_backup)
        self.avg_gpu_trans_time += (self.data_to_gpu_time - self.data_read_done_time)
        self.avg_forward_time += current_time - self.data_to_gpu_time

        if i % self.settings.print_interval == 0 or i == loader.__len__():
            print_str = '[%s: %d, %d / %d] ' % (loader.name, self.epoch, i, loader.__len__())
            print_str += 'FPS: %.1f (%.1f)  ,  ' % (average_fps, batch_fps)

            # 2021.12.14 add data time print
            print_str += 'DataTime: %.3f (%.3f)  ,  ' % (
                self.avg_date_time / self.num_frames * batch_size,
                self.avg_gpu_trans_time / self.num_frames * batch_size)
            print_str += 'ForwardTime: %.3f  ,  ' % (self.avg_forward_time / self.num_frames * batch_size)
            print_str += 'TotalTime: %.3f  ,  ' % ((current_time - self.start_time) / self.num_frames * batch_size)
            # print_str += 'DataTime: %.3f (%.3f)  ,  ' % (self.data_read_done_time - prev_frame_time_backup, self.data_to_gpu_time - self.data_read_done_time)
            # print_str += 'ForwardTime: %.3f  ,  ' % (current_time - self.data_to_gpu_time)
            # print_str += 'TotalTime: %.3f  ,  ' % (current_time - prev_frame_time_backup)

            for name, val in self.stats[loader.name].items():
                if (self.settings.print_stats is None or name in self.settings.print_stats):
                    if hasattr(val, 'avg'):
                        print_str += '%s: %.5f  ,  ' % (name, val.avg)
                    # else:
                    #     print_str += '%s: %r  ,  ' % (name, val)

            print(print_str[:-5])
            log_str = print_str[:-5] + '\n'
            with open(self.settings.log_file, 'a') as f:
                f.write(log_str)

    def _stats_new_epoch(self):
        # Record learning rate
        for loader in self.loaders:
            if loader.training:
                try:
                    #lr_list = self.lr_scheduler.get_epoch_values(self.epoch)
                    lr_list = self.lr_scheduler.get_last_lr()
                except:
                    lr_list = self.lr_scheduler._get_lr(self.epoch)
                for i, lr in enumerate(lr_list):
                    var_name = 'LearningRate/group{}'.format(i)
                    if var_name not in self.stats[loader.name].keys():
                        self.stats[loader.name][var_name] = StatValue()
                    self.stats[loader.name][var_name].update(lr)

        for loader_stats in self.stats.values():
            if loader_stats is None:
                continue
            for stat_value in loader_stats.values():
                if hasattr(stat_value, 'new_epoch'):
                    stat_value.new_epoch()

    def _write_tensorboard(self):
        if self.epoch == 1:
            self.tensorboard_writer.write_info(self.settings.script_name, self.settings.description)

        self.tensorboard_writer.write_epoch(self.stats, self.epoch)

    def add2blacklist(self,iou, config, config_list, n_parameters, data_epoch, prev_iou, local_bad_configs):
        if len(self.bad_configs) >512:
            return False
        if 30 < data_epoch < 200 and iou is not None and iou < prev_iou-0.01 :
            # avg_iou = 0.75
            if dist.get_rank() == 0:
                print(f'RANK:{dist.get_rank()}: IoU {iou} is abnormal,config is {config["pruning_ratio"]}')
            # local_bad_pr.append(config['pruning_ratio'])
            local_bad_configs.append((config_list, n_parameters))

def decode_cand_tuple(cand_tuple):
    depth = cand_tuple[0]
    # return depth, list(cand_tuple[1:depth + 1]), list(cand_tuple[depth + 1: 2 * depth + 1]), cand_tuple[-2], list(cand_tuple[-1])
    return depth, list(cand_tuple[1:depth + 1]), list(cand_tuple[depth + 1: 2 * depth + 1]), cand_tuple[
        2 * depth + 1], list(cand_tuple[-depth:])



def clone_and_detach_dict(output):
    cloned_output = {}
    for key, value in output.items():
        # 检查是否为 Tensor
        if isinstance(value, torch.Tensor):
            cloned_output[key] = value.clone().detach()
        
    return cloned_output
