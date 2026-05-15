import os
import torch
from evolution2 import decode_cand_tuple
import yaml


def load_checkpoint(checkpoint_path, rank):
    if not os.path.exists(checkpoint_path):
        return False
    info = torch.load(checkpoint_path)
    history = info['history']
    depth, mlp_ratio, num_heads, embed_dim, pruning_ratio = decode_cand_tuple(history[rank])
    data = {
        'SUPERNET': {
            'MLP_RATIO': 4.0,
            'NUM_HEADS': 12,
            'EMBED_DIM': 768,
            'DEPTH': 12},
        'SEARCH_SPACE': {
            'MLP_RATIO': [3.0, 3.5, 4.0],
            'NUM_HEADS': [10, 11, 12],
            'DEPTH': [8, 10, 12],
            'EMBED_DIM': [640, 704, 768],
            'PRUNING_RATIO': [1, 0.8, 0.7, 0.6]
        },
        'RETRAIN': {
            "MLP_RATIO": mlp_ratio,
            "NUM_HEADS": num_heads,
            'PRUNING_RATIO': pruning_ratio,
            'DEPTH': depth,
            'EMBED_DIM': embed_dim
        }
    }
    with open(f'./experiments/ostrack/Autoformer_OS_ptrn_pr_rank{rank}.yaml', "w") as file:
        yaml.dump(data, file, default_flow_style=False,sort_keys=False)


load_checkpoint('output/evolution/matchNtrainNsandwich/checkpoint-20.pth.tar', 3)
