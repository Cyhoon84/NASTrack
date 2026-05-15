import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from lib.models.layers.frozen_bn import FrozenBatchNorm2d

class convsp(nn.Module):
    def __init__(self, inplanes, embed_dim, kernel_size=3, stride=1, padding=1, dilation=1,
                 scale=False):
        super(convsp, self).__init__()

        self.scale = scale
        self.proj = nn.Conv2d(inplanes, embed_dim, kernel_size=kernel_size, stride=stride, dilation=dilation)

        self.sample_embed_dim = None
        self.sampled_weight = None
        self.sampled_bias = None
        self.sampled_scale = None
        self.norm = nn.BatchNorm2d(embed_dim)
        self.relu = nn.ReLU(inplace=True)

    def set_sample_config(self, sample_embed_dim):
        self.sample_embed_dim = sample_embed_dim
        # self.proj.weight 是一个参数张量，它包含了卷积层 self.proj 的权重。
        # 这个权重张量是一个四维张量，其形状为 (out_channels, in_channels, kernel_height, kernel_width)
        self.sampled_weight = self.proj.weight[:,:sample_embed_dim, ...]  # ... 表示使用省略号表示法，它扩展了切片操作，以便对所有其他维度进行完整切片。
        self.sampled_bias = self.proj.bias

    def forward(self, x):

        x = F.conv2d(x, self.sampled_weight, self.sampled_bias, stride=1, padding=1, dilation=1)
        x = self.norm(x)
        x = self.relu(x)
        return x

    def calc_sampled_param_num(self):
        return self.sampled_weight.numel() + self.sampled_bias.numel()

    def get_complexity(self, sequence_length):
        total_flops = 0
        if self.sampled_bias is not None:
            total_flops += self.sampled_bias.size(0)
        total_flops += sequence_length * np.prod(self.sampled_weight.size())
        return total_flops
