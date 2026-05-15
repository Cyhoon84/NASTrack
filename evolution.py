import random
from collections import OrderedDict
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
from pathlib import Path
# network related
from lib.models.ostrack import build_ostrack
# forward propagation related
from lib.train.actors import OSTrackActor
from lib.utils import utils
import argparse
import os
import yaml
from lib.train.admin.utils import SmoothedValue
from lib.config.ostrack.config import cfg, update_config_from_file
from lib.train.base_functions import *
import lib.train.admin.settings as ws_settings
from lib.utils.box_ops import giou_loss
from torch.nn.functional import l1_loss
from torch.nn import BCEWithLogitsLoss
from lib.utils.focal_loss import FocalLoss
import importlib
from lib.train.admin import AverageMeter


def decode_cand_tuple(cand_tuple):
    depth = cand_tuple[0]
    return depth, list(cand_tuple[1:depth + 1]), list(cand_tuple[depth + 1: 2 * depth + 1]), cand_tuple[-2], list(
        cand_tuple[-1])


class EvolutionSearcher(object):

    def __init__(self, args, device, actor, model, model_without_ddp, choices, val_loader, output_dir):
        self.device = device
        self.model = model
        self.actor = actor
        self.model_without_ddp = model_without_ddp
        self.args = args
        self.max_epochs = args.max_epochs
        self.select_num = args.select_num
        self.population_num = args.population_num
        self.m_prob = args.m_prob
        self.crossover_num = args.crossover_num
        self.mutation_num = args.mutation_num
        self.parameters_limits = args.param_limits
        self.min_parameters_limits = args.min_param_limits
        self.val_loader = val_loader
        # self.test_loader = test_loader
        self.output_dir = output_dir
        self.s_prob = args.s_prob
        self.memory = []
        self.vis_dict = {}
        self.keep_top_k = {self.select_num: [], 50: []}
        self.epoch = 0
        self.checkpoint_path = os.path.join(args.output_dir, "checkpoint-19.pth.tar")
        self.candidates = []
        self.top_accuracies = []
        self.cand_params = []
        self.choices = choices

    def save_checkpoint(self):

        info = {}
        info['top_accuracies'] = self.top_accuracies
        info['memory'] = self.memory
        info['candidates'] = self.candidates
        info['vis_dict'] = self.vis_dict
        info['keep_top_k'] = self.keep_top_k
        info['epoch'] = self.epoch
        checkpoint_path = os.path.join(self.output_dir, "checkpoint-{}.pth.tar".format(self.epoch))
        torch.save(info, checkpoint_path)
        print('save checkpoint to', checkpoint_path)

    def load_checkpoint(self):
        if not os.path.exists(self.checkpoint_path):
            return False
        info = torch.load(self.checkpoint_path)
        self.memory = info['memory']
        self.candidates = info['candidates']
        self.vis_dict = info['vis_dict']
        self.keep_top_k = info['keep_top_k']
        self.epoch = info['epoch']

        print('load checkpoint from', self.checkpoint_path)
        return True

    def is_legal(self, cand):
        assert isinstance(cand, tuple)
        if cand not in self.vis_dict:
            self.vis_dict[cand] = {}
        info = self.vis_dict[cand]
        if 'visited' in info:
            return False
        depth, mlp_ratio, num_heads, embed_dim, pruning_ratio = decode_cand_tuple(cand)
        sampled_config = {}
        sampled_config['layer_num'] = depth
        sampled_config['mlp_ratio'] = mlp_ratio
        sampled_config['num_heads'] = num_heads
        sampled_config['embed_dim'] = [embed_dim] * depth
        sampled_config['pruning_ratio'] = pruning_ratio
        # 计算模型参数数量
        n_parameters = self.model_without_ddp.backbone.get_sampled_params_numel(sampled_config) \
                       + self.model_without_ddp.box_head.calc_sampled_param_num(sampled_config)
        flops = self.model_without_ddp.backbone.get_complexity(depth)
        info['params'] = n_parameters / 10. ** 6
        info['Flops'] = flops / 1e9

        if info['Flops'] > self.parameters_limits:
            print('parameters limit exceed')
            return False

        if info['Flops'] < self.min_parameters_limits:
            print('under minimum parameters limit')
            return False

        eval_stats = evaluate(self.val_loader, self.device, self.actor, self.model_without_ddp,
                              retrain_config=sampled_config)
        print("rank:", utils.get_rank(), cand, info['Flops'], eval_stats)
        # test_stats = evaluate(self.test_loader, self.model, self.device, amp=self.args.amp, mode='retrain',
        #                       retrain_config=sampled_config)

        info['acc'] = eval_stats

        # info['test_acc'] = test_stats['acc1']

        info['visited'] = True

        return True

    def update_top_k(self, candidates, *, k, key, reverse=True):
        assert k in self.keep_top_k
        print('select ......')
        t = self.keep_top_k[k]
        t += candidates
        # 取前k放入self.keep_top_k[k]中
        t.sort(key=key, reverse=reverse)
        self.keep_top_k[k] = t[:k]

    def stack_random_cand(self, random_func, *, batchsize=10):
        while True:
            cands = [random_func() for _ in range(batchsize)]
            for cand in cands:
                if cand not in self.vis_dict:
                    self.vis_dict[cand] = {}
                info = self.vis_dict[cand]
            for cand in cands:
                yield cand

    def get_random_cand(self):

        cand_tuple = list()
        pruning_list = list()
        dimensions = ['mlp_ratio', 'num_heads']
        depth = random.choice(self.choices['depth'])
        cand_tuple.append(depth)
        for dimension in dimensions:
            for i in range(depth):
                cand_tuple.append(random.choice(self.choices[dimension]))
        while True:
            pruning_list = [1 if i < 3 else random.choice(self.choices['pruning_ratio']) for i in range(depth)]

            # Calculate the product of the values in config['pruning_ratio']
            product = np.prod(pruning_list)

            # If the product is >= 0.14, break the loop
            if product >= 0.14:
                break

        cand_tuple.append(random.choice(self.choices['embed_dim']))
        cand_tuple.append(tuple(pruning_list))
        return tuple(cand_tuple)

    def get_random(self, num):
        print('random select ........')
        cand_iter = self.stack_random_cand(self.get_random_cand)
        while len(self.candidates) < num:
            cand = next(cand_iter)
            # 查看是否符合参数数量要求
            if not self.is_legal(cand):
                continue
            self.candidates.append(cand)
            print('random {}/{}'.format(len(self.candidates), num))
        print('random_num = {}'.format(len(self.candidates)))

    def get_mutation(self, k, mutation_num, m_prob, s_prob, epoch):
        assert k in self.keep_top_k
        print('mutation ......')
        res = []
        iter = 0
        max_iters = mutation_num * 10

        # 选随机选择前10准确率的一个变异
        def random_func():

            cand = list(random.choice(self.keep_top_k[k]))
            depth, mlp_ratio, num_heads, embed_dim, pruning_ratio = decode_cand_tuple(cand)
            random_s = random.random()

            # depth
            if random_s < s_prob:
                # 随机生成一个depth，概率为s_prob
                new_depth = random.choice(self.choices['depth'])
                # 若超出变异前的depth，为多的depth选新的mlp_ratio和num_heads
                if new_depth > depth:
                    mlp_ratio = mlp_ratio + [random.choice(self.choices['mlp_ratio']) for _ in range(new_depth - depth)]
                    num_heads = num_heads + [random.choice(self.choices['num_heads']) for _ in range(new_depth - depth)]
                    pruning_ratio = pruning_ratio + [random.choice(self.choices['pruning_ratio']) for _ in
                                                     range(new_depth - depth)]
                else:
                    mlp_ratio = mlp_ratio[:new_depth]
                    num_heads = num_heads[:new_depth]
                    pruning_ratio = pruning_ratio[:new_depth]

                depth = new_depth
            # mlp_ratio
            for i in range(depth):
                # 为每一层变异mlp_ratio
                random_s = random.random()
                if random_s < m_prob:
                    mlp_ratio[i] = random.choice(self.choices['mlp_ratio'])

            # num_heads

            for i in range(depth):
                random_s = random.random()
                if random_s < m_prob:
                    num_heads[i] = random.choice(self.choices['num_heads'])

            # embed_dim
            random_s = random.random()
            if random_s < s_prob:
                embed_dim = random.choice(self.choices['embed_dim'])

            # pruning_ratio

            for i in range(3, depth):
                random_s = random.random()
                if epoch < 10:
                    m_prob_pr = m_prob + 0.2
                else:
                    m_prob_pr = m_prob
                if random_s < m_prob_pr:
                    pruning_ratio[i] = random.choice(self.choices['pruning_ratio'])

            result_cand = [depth] + mlp_ratio + num_heads + [embed_dim]
            result_cand.append(tuple(pruning_ratio))

            return tuple(result_cand)

        cand_iter = self.stack_random_cand(random_func)
        # 变异并筛选（参数数量），直到选了25条放入res中
        while len(res) < mutation_num and max_iters > 0:
            max_iters -= 1
            cand = next(cand_iter)
            if not self.is_legal(cand):
                continue
            res.append(cand)
            print('mutation {}/{}'.format(len(res), mutation_num))

        print('mutation_num = {}'.format(len(res)))
        return res

    def get_crossover(self, k, crossover_num):
        assert k in self.keep_top_k
        print('crossover ......')
        res = []
        iter = 0
        max_iters = 10 * crossover_num

        def random_func():
            # 随机在前10的candidates选两个
            p1 = random.choice(self.keep_top_k[k])
            p2 = random.choice(self.keep_top_k[k])
            max_iters_tmp = 50
            # 选两个层数相同的
            while len(p1) != len(p2) and max_iters_tmp > 0:
                max_iters_tmp -= 1
                p1 = random.choice(self.keep_top_k[k])
                p2 = random.choice(self.keep_top_k[k])
            # 在两个candidates之中随机交换
            return tuple(random.choice([i, j]) for i, j in zip(p1, p2))

        cand_iter = self.stack_random_cand(random_func)
        # 生成25个
        while len(res) < crossover_num and max_iters > 0:
            max_iters -= 1
            cand = next(cand_iter)
            if not self.is_legal(cand):
                continue
            res.append(cand)
            print('crossover {}/{}'.format(len(res), crossover_num))

        print('crossover_num = {}'.format(len(res)))
        return res

    def search(self):
        print(
            'population_num = {} select_num = {} mutation_num = {} crossover_num = {} random_num = {} max_epochs = {}'.format(
                self.population_num, self.select_num, self.mutation_num, self.crossover_num,
                self.population_num - self.mutation_num - self.crossover_num, self.max_epochs))

        self.load_checkpoint()

        self.get_random(self.population_num)

        while self.epoch < self.max_epochs:
            print('epoch = {}'.format(self.epoch))

            self.memory.append([])
            # 将每轮选的candidates放入self.memory
            for cand in self.candidates:
                self.memory[-1].append(cand)
            # 将原先的前10和后选的50放在一起取前10放入self.keep_top_k[10]
            self.update_top_k(
                self.candidates, k=self.select_num, key=lambda x: self.vis_dict[x]['acc'])
            # 取前50放入self.keep_top_k[50]
            self.update_top_k(
                self.candidates, k=50, key=lambda x: self.vis_dict[x]['acc'])

            print('epoch = {} : top {} result'.format(
                self.epoch, len(self.keep_top_k[50])))
            # 每一个epoch的准确度记录
            tmp_accuracy = []
            for i, cand in enumerate(self.keep_top_k[50]):
                print('No.{} {} Top-1 val acc = {}, params = {}, flops = {}'.format(
                    i + 1, cand, self.vis_dict[cand]['acc'],
                    self.vis_dict[cand]['params'], self.vis_dict[cand]['Flops']))
                tmp_accuracy.append(self.vis_dict[cand]['acc'])
            # 所有epoch准确度记录
            self.top_accuracies.append(tmp_accuracy)
            # mutation为25个变异后的candidates的结构
            mutation = self.get_mutation(
                self.select_num, self.mutation_num, self.m_prob, self.s_prob, self.epoch)
            # crossover为25个交换后的candidates的结构
            crossover = self.get_crossover(self.select_num, self.crossover_num)
            # 新的50个candidates
            self.candidates = mutation + crossover
            # 变异和交叉操作后得到的候选解数量可能不足50个，生成一些新的随机候选解来填补种群，以维持种群的数量。
            self.get_random(self.population_num)

            self.epoch += 1

            self.save_checkpoint()


def get_args_parser():
    parser = argparse.ArgumentParser('Autotrack training and evaluation script', add_help=False)
    parser.add_argument('--batch-size', default=32, type=int)

    # evolution search parameters
    parser.add_argument('--max-epochs', type=int, default=20)
    parser.add_argument('--select-num', type=int, default=10)
    parser.add_argument('--population-num', type=int, default=50)
    parser.add_argument('--m_prob', type=float, default=0.2)
    parser.add_argument('--s_prob', type=float, default=0.4)
    parser.add_argument('--crossover-num', type=int, default=25)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--mutation-num', type=int, default=25)
    parser.add_argument('--param-limits', type=float, default=30)
    parser.add_argument('--min-param-limits', type=float, default=0)

    # config file required=False表示必須再命令行輸入
    parser.add_argument('--cfg', default='./experiments/ostrack/vitb_256_mae_ce_32x4_ep300_pr.yaml',
                        help='experiment configure file name', required=False, type=str)

    # custom parameters
    parser.add_argument('--platform', default='pai', type=str, choices=['itp', 'pai', 'aml'],
                        help='Name of model to train')
    parser.add_argument('--teacher_model', default='', type=str,
                        help='Name of teacher model to train')
    parser.add_argument('--relative_position', action='store_true')
    # parser.add_argument('--max_relative_position', type=int, default=14, help='max distance in relative position embedding')
    parser.add_argument('--scale', action='store_true')
    parser.add_argument('--gp', action='store_true')
    parser.add_argument('--change_qkv', default=True, action='store_true')

    # Model parameters
    parser.add_argument('--model', default='', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input-size', default=224, type=int)
    parser.add_argument('--patch_size', default=16, type=int)

    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                        help='Dropout rate (default: 0.)')
    parser.add_argument('--drop-path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')
    parser.add_argument('--drop-block', type=float, default=None, metavar='PCT',
                        help='Drop block rate (default: None)')

    # parser.add_argument('--model-ema', action='store_true')
    # parser.add_argument('--no-model-ema', action='store_false', dest='model_ema')
    # # parser.set_defaults(model_ema=True)
    # parser.add_argument('--model-ema-decay', type=float, default=0.99996, help='')
    # parser.add_argument('--model-ema-force-cpu', action='store_true', default=False, help='')

    # custom model argument
    parser.add_argument('--rpe_type', type=str, default='bias', choices=['bias', 'direct'])
    parser.add_argument('--post_norm', action='store_true')
    parser.add_argument('--no_abs_pos', action='store_true')

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip-grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight-decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    # Learning rate schedule parameters
    parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER',
                        help='LR scheduler (default: "cosine"')
    parser.add_argument('--lr', type=float, default=5e-4, metavar='LR',
                        help='learning rate (default: 5e-4)')
    parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct',
                        help='learning rate noise on/off epoch percentages')
    parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT',
                        help='learning rate noise limit percent (default: 0.67)')
    parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV',
                        help='learning rate noise std-dev (default: 1.0)')
    parser.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR',
                        help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min-lr', type=float, default=1e-5, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')
    parser.add_argument('--lr-power', type=float, default=1.0,
                        help='power of the polynomial lr scheduler')

    parser.add_argument('--decay-epochs', type=float, default=30, metavar='N',
                        help='epoch interval to decay LR')
    parser.add_argument('--warmup-epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N',
                        help='epochs to cooldown LR at min_lr, after cyclic schedule ends')
    parser.add_argument('--patience-epochs', type=int, default=10, metavar='N',
                        help='patience epochs for Plateau LR scheduler (default: 10')
    parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE',
                        help='LR decay rate (default: 0.1)')

    # Augmentation parameters
    parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT',
                        help='Color jitter factor (default: 0.4)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + \
                             "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1, help='Label smoothing (default: 0.1)')
    parser.add_argument('--train-interpolation', type=str, default='bicubic',
                        help='Training interpolation (random, bilinear, bicubic default: "bicubic")')

    parser.add_argument('--repeated-aug', action='store_true')
    parser.add_argument('--no-repeated-aug', action='store_false', dest='repeated_aug')
    parser.set_defaults(repeated_aug=True)

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0.8,
                        help='mixup alpha, mixup enabled if > 0. (default: 0.8)')
    parser.add_argument('--cutmix', type=float, default=1.0,
                        help='cutmix alpha, cutmix enabled if > 0. (default: 1.0)')
    parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup-prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup-switch-prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup-mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # Dataset parameters
    parser.add_argument('--data-path', default='/datasets01_101/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    # parser.add_argument('--data-set', default='IMNET', choices=['CIFAR', 'IMNET', 'INAT', 'INAT19', 'EVO_IMNET'],
    #                     type=str, help='Image Net dataset path')
    parser.add_argument('--inat-category', default='name',
                        choices=['kingdom', 'phylum', 'class', 'order', 'supercategory', 'family', 'genus', 'name'],
                        type=str, help='semantic granularity')
    parser.add_argument('--no-prefetcher', action='store_true', default=False,
                        help='disable fast prefetcher')
    parser.add_argument('--output_dir', default='./output/evolution/12_ptrn_pr_trail',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume',
                        default='./output/checkpoints/train/ostrack/vitb_256_mae_ce_32x4_ep300_pr/OSTrack_ep0300.pth.tar',
                        help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--dist-eval', action='store_true', default=True, help='Enabling distributed evaluation')
    parser.add_argument('--pin-mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem',
                        help='')
    parser.set_defaults(pin_mem=True)

    #distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--no-amp', action='store_false', dest='amp')
    parser.set_defaults(amp=True)

    return parser


def main(args):
    print(args)
    settings = ws_settings.Settings()
    settings.cfg_file = args.cfg
    settings.script_name = 'ostrack'
    settings.use_lmdb = False
    config_module = importlib.import_module("lib.config.%s.config" % settings.script_name)
    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file)
    settings.change_qkv = args.change_qkv

    update_settings(settings, cfg)

    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    # args.__dict__ 是一个字典，其中包含了 args 对象的所有属性和它们的值
    # 将args.__dict__ 保存为yaml格式
    args_text = yaml.safe_dump(args.__dict__, default_flow_style=False)
    # save config for later experiments
    with open(os.path.join(args.output_dir, "config.yaml"), 'w') as f:
        f.write(args_text)
    # fix the seed for reproducibility

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(args.seed)
    cudnn.benchmark = True

    args.prefetcher = not args.no_prefetcher
    #-----------------------------creating dataset-------------------------------------
    transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                    tfm.RandomHorizontalFlip(probability=0.5))
    transform_val = tfm.Transform(tfm.ToTensor(),
                                  tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD))
    output_sz = settings.output_sz
    search_area_factor = settings.search_area_factor
    data_processing_val = processing.STARKProcessing(search_area_factor=search_area_factor,
                                                     output_sz=output_sz,
                                                     center_jitter_factor=settings.center_jitter_factor,
                                                     scale_jitter_factor=settings.scale_jitter_factor,
                                                     mode='sequence',
                                                     transform=transform_val,
                                                     joint_transform=transform_joint,
                                                     settings=settings)
    settings.num_template = getattr(cfg.DATA.TEMPLATE, "NUMBER", 1)
    settings.num_search = getattr(cfg.DATA.SEARCH, "NUMBER", 1)
    sampler_mode = getattr(cfg.DATA, "SAMPLER_MODE", "causal")
    train_cls = getattr(cfg.TRAIN, "TRAIN_CLS", False)
    print("sampler_mode", sampler_mode)
    dataset_val = sampler.TrackingSampler(datasets=names2datasets(cfg.DATA.VAL.DATASETS_NAME, settings, opencv_loader),
                                          p_datasets=cfg.DATA.VAL.DATASETS_RATIO,
                                          samples_per_epoch=cfg.DATA.VAL.SAMPLE_PER_EPOCH,
                                          max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL, num_search_frames=settings.num_search,
                                          num_template_frames=settings.num_template, processing=data_processing_val,
                                          frame_sample_mode=sampler_mode, train_cls=train_cls,evolution=True)
    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print(
                    'Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                    'This will slightly alter validation results as extra duplicate entries are added to achieve '
                    'equal num of samples per-process.')
            val_sampler = DistributedSampler(dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            val_sampler = torch.utils.data.SequentialSampler(dataset_val)
    else:
        val_sampler = torch.utils.data.SequentialSampler(dataset_val)
    loader_val = LTRLoader('val', dataset_val, training=False, batch_size=cfg.TRAIN.BATCH_SIZE,
                           num_workers=cfg.TRAIN.NUM_WORKER, drop_last=True, stack_dim=1, sampler=val_sampler,
                           epoch_interval=cfg.TRAIN.VAL_EPOCH_INTERVAL)

    print(f"Creating SuperVisionTransformer")
    print(cfg)

    net = build_ostrack(cfg, settings)
    net.to(device)

    if args.distributed:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[args.gpu],
                                                        find_unused_parameters=True)

    choices = {'num_heads': cfg.SEARCH_SPACE.NUM_HEADS, 'mlp_ratio': cfg.SEARCH_SPACE.MLP_RATIO,
               'embed_dim': cfg.SEARCH_SPACE.EMBED_DIM, 'depth': cfg.SEARCH_SPACE.DEPTH,
               'pruning_ratio': cfg.SEARCH_SPACE.PRUNING_RATIO}
    focal_loss = FocalLoss()
    objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': focal_loss, 'cls': BCEWithLogitsLoss()}
    loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1., 'cls': 1.0}
    # 可以返回backbone输出和loss的对象
    actor = OSTrackActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings, cfg=cfg,
                         evolution=True)
    if args.distributed:
        model_without_ddp = actor.net.module
    else:
        model_without_ddp = actor.net

    n_parameters = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    if args.resume:
        checkpoint_dict = torch.load(args.resume, map_location="cpu")
        fields = checkpoint_dict.keys()
        ignore_fields = ['settings']

        # Never load the scheduler. It exists in older checkpoints.
        ignore_fields.extend(['lr_scheduler', 'constructor', 'net_type', 'actor_type', 'net_info', 'optimizer'])

        # Load all fields
        for key in fields:
            if key in ignore_fields:
                continue
            if key == 'net':
                model_without_ddp.load_state_dict(checkpoint_dict[key], strict=False)
            else:
                setattr(model_without_ddp, key, checkpoint_dict[key])

    t = time.time()
    print(args.distributed)
    val_data = torch.load('val_data.pt')
    # searcher = EvolutionSearcher(args, device, actor, net, model_without_ddp, choices, val_data,
    #                             args.output_dir)
    #
    # searcher.search()

    # retrain_config = {'num_heads': [11, 12, 11, 11, 10, 11, 10, 10, 10, 11, 11, 12],
    #                   'mlp_ratio': [4.0, 3.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.5, 3.5, 3.0, 4.0, 3.0],
    #                   'embed_dim': [704] * 12, 'layer_num': 12,
    #                   'pruning_ratio': [1, 1, 1, 0.7, 1, 1, 0.7, 1, 1, 0.7, 1, 1]}
    retrain_config = {'num_heads': [11, 12, 11, 11, 10, 11, 10, 10, 10, 11, 11, 12],
                      'mlp_ratio': [4.0, 3.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.5, 3.5, 3.0, 4.0, 3.0],
                      'embed_dim': [704] * 12, 'layer_num': 12,
                       'pruning_ratio': [1, 1, 1, 0.7, 0.8, 1, 1, 0.8, 1, 0.6, 1, 1]}
    score = evaluate(loader_val, device, actor, model_without_ddp, retrain_config)
    print(score)
    print('total searching time = {:.2f} hours'.format(
        (time.time() - t) / 3600))


def evaluate(data_loader, device, actor, model_without_ddp, retrain_config=None):
    actor.net.eval()
    # val = {"IoU": AverageMeter()}
    val1 = {'IoU': SmoothedValue()}
    # config = retrain_config
    model_without_ddp.backbone.set_sample_config(config=retrain_config)
    model_without_ddp.box_head.set_sample_config(config=retrain_config)
    # if isinstance(data_loader.sampler,DistributedSampler):
    #     data_loader.sampler.set_epoch()
    # enumerate(data_loader, 1) start counting from 1
    for i, data in enumerate(data_loader, 1):
        data = data.to(device)
        loss, stats, _ = actor(data)
        batch_size = data['template_images'].shape[1]
        # val["IoU"].update(stats["IoU"],batch_size)
        val1['IoU'].update(stats['IoU'], n=batch_size)
        val1['IoU'].synchronize_between_processes()
    # iou = val["IoU"].avg
    iou1 = val1['IoU'].global_avg

    return iou1


if __name__ == '__main__':
    parser = argparse.ArgumentParser('AutoFormer evolution search', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
