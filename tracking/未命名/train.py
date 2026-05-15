import os
import argparse
import random

import torch.autograd


def parse_args():
    """
    args for training.
    """
    parser = argparse.ArgumentParser(description='Parse args for training')
    # for train
    parser.add_argument('--script', type=str, default='ostrack', help='training script name')
    parser.add_argument('--config', type=str, default='vitb_256_ce_32x4_ep300', help='yaml configure file name')
    parser.add_argument('--save_dir', type=str, default='./output',
                        help='root directory to save checkpoints, logs, and tensorboard')
    parser.add_argument('--mode', type=str, default='single', choices=["single", "multiple", "multi_node"],
                        help="train on single gpu or multiple gpus")
    parser.add_argument('--change_qkv', action='store_true')
    parser.add_argument('--nproc_per_node', type=int, help="number of GPUs per node")  # specify when mode is multiple
    parser.add_argument('--use_lmdb', type=int, choices=[0, 1], default=0)  # whether datasets are in lmdb format
    parser.add_argument('--script_prv', type=str, help='training script name')
    parser.add_argument('--config_prv', type=str, default='baseline', help='yaml configure file name')
    parser.add_argument('--use_wandb', type=int, choices=[0, 1], default=0)  # whether to use wandb
    parser.add_argument('--train_mode', type=str, help='training mode')  # retrain the chosen net
    parser.add_argument('--retrain_net', type=str, help='retrain net')
    # for knowledge distillation
    parser.add_argument('--distill', type=int, choices=[0, 1], default=1)  # whether to use knowledge distillation
    parser.add_argument('--script_teacher', type=str, default='ostrack_teacher',help='teacher script name')
    parser.add_argument('--config_teacher', type=str, default='vitb_256_mae_ce_32x4_ep300',help='teacher yaml configure file name')
    parser.add_argument('--checkpoint_teacher_path', type=str, default='./pretrained_models/OSTrack_ep0300.pth.tar',help='teacher model checkpoint path')

    # for multiple machines
    parser.add_argument('--rank', type=int, help='Rank of the current process.')
    parser.add_argument('--world-size', type=int, help='Number of processes participating in the job.')
    parser.add_argument('--ip', type=str, default='127.0.0.1', help='IP of the current rank 0.')
    parser.add_argument('--port', type=int, default='20000', help='Port of the current rank 0.')

    args = parser.parse_args()

    return args


def main():
    args = parse_args()
    if args.mode == "single":
        train_cmd = "python /media/user/新加卷/cyh/Auto-OSTrack/lib/train/run_training.py --script %s --config %s --save_dir %s --use_lmdb %d " \
                    "--script_prv %s --config_prv %s --distill %d --script_teacher %s --config_teacher %s --use_wandb %d --change_qkv" \
                    % (args.script, args.config, args.save_dir, args.use_lmdb, args.script_prv, args.config_prv,
                       args.distill, args.script_teacher, args.config_teacher, args.use_wandb)
    elif args.mode == "multiple":
        train_cmd = "python -m torch.distributed.launch --nproc_per_node %d --master_port %d lib/train/run_training.py " \
                    "--script %s --config %s --save_dir %s --use_lmdb %d --script_prv %s --config_prv %s --use_wandb %d " \
                    "--distill %d --script_teacher %s --config_teacher %s --change_qkv --train_mode %s --retrain_net %s" \
                    % (args.nproc_per_node, random.randint(10000, 50000), args.script, args.config, args.save_dir,
                       args.use_lmdb, args.script_prv, args.config_prv, args.use_wandb,
                       args.distill, args.script_teacher, args.config_teacher, args.train_mode, args.retrain_net)
    elif args.mode == "multi_node":
        train_cmd = "python -m torch.distributed.launch --nproc_per_node %d --master_addr %s --master_port %d --nnodes %d --node_rank %d lib/train/run_training.py " \
                    "--script %s --config %s --save_dir %s --use_lmdb %d --script_prv %s --config_prv %s --use_wandb %d --change_qkv" \
                    "--distill %d --script_teacher %s --config_teacher %s" \
                    % (args.nproc_per_node, args.ip, args.port, args.world_size, args.rank, args.script, args.config,
                       args.save_dir, args.use_lmdb, args.script_prv, args.config_prv, args.use_wandb,
                       args.distill, args.script_teacher, args.config_teacher)
    else:
        raise ValueError("mode should be 'single' or 'multiple'.")
    os.system(train_cmd)
torch.autograd.set_detect_anomaly(True)
if __name__ == "__main__":
    main()
