import os, sys
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
import numpy as np

from lib.model.module.Linear_super import LinearSuper
from lib.model.module.embedding_super import PatchembedSuper
from lib.model.module.qkv_super import qkv_super


def compute_nas_score(val_loader, actor, model, device, trainloader, resolution, batch_size):
    model.eval()  # eval mode
    info = {}
    one_batch = next(iter(val_loader))
    data = one_batch
    data = data.to(device)

    if trainloader == None:
        loss, stats, out_dict, res_features = actor(data)
    else:
        input_ = next(iter(trainloader))[0]
        input_ = input_.to(device)

    ################ expressivity score ################
    expressivity_scores = []
    for i in range(len(res_features)):
        feat = res_features[i].detach().clone()
        b, n, c = feat.size()
        feat = feat.view(b * n, c)
        m = feat.mean(dim=0, keepdim=True)
        feat = feat - m
        sigma = torch.mm(feat.transpose(1, 0), feat) / (feat.size(0))
        # s = torch.linalg.eigvalsh(
        #     sigma)  # faster version for computing eignevalues, can be adopted since sigma is symmetric
        # l1-normalize
        s, _ = torch.symeig(sigma, eigenvectors=False)
        prob_s = s / s.sum()
        # entropy value
        score = (-prob_s) * torch.log(prob_s + 1e-8)
        # aggregate every channel's entropy value
        score = score.sum().item()
        expressivity_scores.append(score)
    expressivity_scores = np.array(expressivity_scores)
    # aggregate every block's value
    expressivity = np.sum(expressivity_scores)
    #################################################

    ################ trainability score ##############
    scores = []
    n = 2
    for i in reversed(range(1, len(res_features))):
        f_out = res_features[i]
        f_in = res_features[i - 1]
        # if f_out.size(1) != f_in.size(1):
        #     f_in = torch.cat([f_in[:,:64,:],f_in[:, 64:, :].gather(dim=1,
        #                                   index=out_dict["topk_idx"][2].unsqueeze(-1).expand(f_in.shape[0], -1,
        #                                                                                                 f_in.shape[2]))],dim=1)
        #
        #     n-=1
        if f_out.grad is not None:
            f_out.grad.zero_()
        if f_in.grad is not None:
            f_in.grad.zero_()

        g_out = torch.ones_like(f_out) * 0.5
        g_out = (torch.bernoulli(g_out) - 0.5) * 2 # it creates a random tensor with values -1 and 1
        # Computes the gradient of f_out with respect to f_in, using g_out as the gradient of the output
        g_in = torch.autograd.grad(outputs=f_out, inputs=f_in, grad_outputs=g_out, retain_graph=False)[0]
        if g_out.size() == g_in.size() and torch.all(g_in == g_out):
            continue
        else:
            if g_out.size(1) != g_in.size(1) or g_out.size(1) != g_in.size(1):
                raise NotImplementedError
            bo, no, co = g_out.size()
            bi, ni, ci = g_in.size()
            g_out = g_out.view(bo * no, co)
            g_in = g_in.view(bi * ni, ci)
            mat = torch.mm(g_in.transpose(1, 0), g_out) / (bo * no)
            ### make faster on cpu
            if mat.size(0) < mat.size(1):
                mat = mat.transpose(0, 1) # Ensures that the matrix mat has more rows than columns,
                # which can be beneficial for computational efficiency on CPU??
            ###

            _, s, _ = torch.svd(mat)
            scores.append(-s.max().item() - 1 / (s.max().item() + 1e-6) + 2)
    trainability = np.mean(scores)
    #################################################
    model.box_head.get_complexity(model.backbone.patch_embed_super.num_patches)

    info['expressivity'] = float(expressivity) if not np.isnan(expressivity) else -np.inf
    info['trainability'] = float(trainability) if not np.isnan(trainability) else -np.inf
    info['complexity'] = float(model.backbone.get_complexity(model.backbone.patch_embed_super.num_patches)) \
    + float(model.box_head.get_complexity(model.backbone.patch_embed_super.num_patches))

    return info
