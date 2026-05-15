from torch import nn as nn
from lib.model.module.Linear_super import LinearSuper

from timm.models.layers import to_2tuple
from lib.model.module.Linear_super import LinearSuper

class Mlp(nn.Module):

    def __init__(
            self,
            super_in_dim_1,
            super_in_dim_2,
            super_out_dim_1,
            super_out_dim_2,
            act_layer=nn.GELU,
            norm_layer=None,
            drop=0.,
    ):
        super().__init__()
        drop_probs = to_2tuple(drop)
        self.fc1 = LinearSuper(super_in_dim_1, super_out_dim_1)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(super_in_dim_1) if norm_layer is not None else nn.Identity()
        self.fc2 = LinearSuper(super_in_dim_2,super_out_dim_2)
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

class MLPSuper(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            norm_layer=None,
            bias=True,
            drop=0.,
            use_conv=False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = (bias,bias)
        drop_probs = (drop,drop)
        linear_layer = LinearSuper

        self.fc1 = linear_layer(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = linear_layer(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

    def set_sample_config(self,in_out_c, sample_hid_dim):
        self.fc1.set_sample_config(in_out_c,sample_hid_dim)   #sample_embed_dim --> ratio times sample_embed_dim
        self.fc2.set_sample_config(sample_hid_dim,in_out_c)   #ratio times sample_embed_dim --> sample_embed_dim