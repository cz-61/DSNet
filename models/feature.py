import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, Linear, ModuleList
import pytorch3d.ops
from .utils import *
from models.dynamic_edge_conv import DynamicEdgeConv
from torch_geometric.utils import remove_self_loops
from torch_geometric.nn.inits import reset
from models.blocks import *
#from models.classify import Classify

class FeatureExtraction(Module):
    def __init__(self, d_in=0, d_out=32,
                 n_cls=3, nsample=16, stride_list=[4, 3, 2, 1],
                 architecture=None):  #
        super().__init__()
        architecture = ['startblock',  # 32
                        'downsample',  #
                        'downsample',  #
                        'downsample',  #
                        'downsample',  #
                        'upsample',    #
                        'upsample',    #
                        'upsample',    #
                        'upsample', ]  # 32
        d_in = d_in  # 0
        d_out = d_out  # 第一层输出特征维度
        n_cls = n_cls  # 3
        nsample = nsample  # 16  邻域采样点数
        stride_list = stride_list
        stride_dim_list = [1.5, 1.5, 1.5, 1.5]  # 1.5
        stride = 1
        stride_idx = 0
        d_prev = d_in

        # construct encoder
        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.encoder_skip_dims = []

        for block_name in architecture:
            if 'downsample' in block_name:
                self.encoder_skip_dims.append(d_prev)
                stride = stride_list[stride_idx]
                d_out = int(d_out * stride_dim_list[stride_idx])
                stride_idx += 1
                self.encoder_blocks.append(
                    block_decider(block_name)(d_prev, d_out, nsample, stride)
                )
            elif 'upsample' in block_name:
                stride_idx -= 1
                stride = stride_list[stride_idx]
                skip_dim = self.encoder_skip_dims.pop()
                d_out = skip_dim
                self.decoder_blocks.append(
                    block_decider(block_name)([d_prev, skip_dim], d_out, nsample)
                )
            else:
                self.encoder_blocks.append(
                    block_decider(block_name)(d_prev, d_out, nsample, stride)
                )
            d_prev = d_out

        self.linear0_1 = nn.Linear(d_out, 128, bias=False)
        self.linear0_2 = nn.Linear(128 , 64)
        self.linear0_3 = nn.Linear(64, n_cls)

    def forward(self, p, x, o):

        batch_size = p.size(0)  # B,N,3
        num_points = p.size(1)
        p_from_encoder = []
        x_from_encoder = []
        o_from_encoder = []
        idx_from_encoder = []
        x_out = []


        # encoder
        for block_i, block in enumerate(self.encoder_blocks):

            p, x, o, idx = block(p.view(-1, 3), x, o)
            p_from_encoder.append(p)
            x_from_encoder.append(x)
            o_from_encoder.append(o)
            idx_from_encoder.append(idx)


        x_dense = x_from_encoder.pop()
        p_dense = p_from_encoder.pop()
        o_dense = o_from_encoder.pop()

        for block_i, block in enumerate(self.decoder_blocks):
            x_dense = x_from_encoder.pop()
            p_dense = p_from_encoder.pop()
            o_dense = o_from_encoder.pop()
            idx_dense = idx_from_encoder.pop()

            p_dense_corres = p_dense
            x_dense_corres = x_dense
            o_dense_corres = o_dense
            idx_dense_corres = idx_dense

            p, x, o, _ = block(p_dense_corres, x_dense_corres, o_dense_corres, idx_dense_corres, p.view(-1,3), x, o, o_dense_corres.size(0))


        x = F.relu(self.linear0_1(x))
        x = F.relu(self.linear0_2(x))
        x_out = torch.tanh(self.linear0_3(x))
        x_out = x_out.view(batch_size, num_points, -1)

        return x_out
