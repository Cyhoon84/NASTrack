# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# Written by Hao Du and Houwen Peng
# email: haodu8-c@my.cityu.edu.hk and houwen.peng@microsoft.com
import json
import os
import pickle
import random

import torch
import numpy as np
import torch.nn.functional as F
import torch.distributed as dist
from copy import deepcopy

# Prioritized Path Board
class PrioritizedBoard():
    def __init__(self, cfg,acc_gap=0.02):
        self.cfg = cfg
        self.prioritized_board = []
        # self.choice_num = CHOICE_NUM
        # self.sta_num = sta_num
        self.acc_gap = acc_gap
        self.history_boards = {} 

    def board_size(self):
        return len(self.prioritized_board)


    # sample random  elite architecture
    def get_elite_with_prob(self, prob=None):
        if len(self.prioritized_board) < 5:
            return False

        random_indices = random.sample(range(len(self.prioritized_board)),5)
        get_random_cand = [self.prioritized_board[i] for i in random_indices]
        random_elites = {random_indices[i]: get_random_cand[i] for i in range(5)}
        return random_elites


    def isUpdate(self, current_epoch, prec1, flops):
        if current_epoch <= self.cfg.SUPERNET.Elite_EPOCH:
            return False

        if len(self.prioritized_board) < self.cfg.SUPERNET.POOL_SIZE:
            return True

        if prec1 > self.prioritized_board[-1][0] + self.acc_gap:
            return True

        if prec1 > self.prioritized_board[-1][0] and flops < self.prioritized_board[-1][1]:
            return True

        return False

    def update_prioritized_board(self, current_epoch,IoU, flops, cand,elite_prec,elite_indice,rank):
        if self.isUpdate(current_epoch, IoU, flops):
            val_prec1 = IoU
            self.prioritized_board.append(
                (val_prec1,
                 flops,
                 cand
                ))
        if elite_prec is not None :
            self.prioritized_board[elite_indice] = (elite_prec,*self.prioritized_board[elite_indice][1:])
            # if rank == 0 and elite_indice == 0 :
            #     print(f'RANK {rank}: first one has changed')

        self.prioritized_board = sorted(self.prioritized_board, reverse=True)
        if len(self.prioritized_board) > self.cfg.SUPERNET.POOL_SIZE:
            del self.prioritized_board[-1]

        if current_epoch > self.cfg.SUPERNET.Elite_EPOCH:
            self.history_boards[current_epoch] = deepcopy(self.prioritized_board)
        
        if current_epoch == 300 and dist.get_rank() == 0:
            save_dir = "/data/cyh/matchNtrainv2.2.3"
    
        
            os.makedirs(save_dir, exist_ok=True)
            
            save_path = os.path.join(save_dir, "history2.2.4.pkl")
            with open(save_path, "wb") as f:
                pickle.dump(self.history_boards, f)
            


