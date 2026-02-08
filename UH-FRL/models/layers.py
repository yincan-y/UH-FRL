import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class HGNN_conv(nn.Module):
    def __init__(self, in_ft, out_ft, bias=True):
        super(HGNN_conv, self).__init__()

        self.weight = Parameter(torch.Tensor(in_ft, out_ft))
        if bias:
            self.bias = Parameter(torch.Tensor(out_ft))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, G: torch.Tensor):
        x = x.matmul(self.weight)
        if self.bias is not None:
            x = x + self.bias
        x = G.matmul(x)
        return x

class HGNN_fuzzy(nn.Module):     #100x90x64
    def __init__(self, in_ft, rule_num):#一条规则一个高斯隶属函数，两个高斯隶属函数的参数，k条规则矩阵就是kx2，一张图有90个脑区，每个脑区64个维度的特征
        super(HGNN_fuzzy, self).__init__()
        self.mu = nn.Parameter(torch.randn(in_ft, rule_num))
        self.sigma = nn.Parameter(torch.abs(torch.randn(in_ft, rule_num)))
        self.parameter = nn.Parameter(torch.randn(in_ft, rule_num))

    def forward(self, x: torch.Tensor):
        x_exp = x.unsqueeze(-1)
        mu_exp = self.mu.unsqueeze(0).unsqueeze(1)
        sigma_exp = self.sigma.unsqueeze(0).unsqueeze(1)

        # 计算高斯隶属度
        diff = x_exp - mu_exp
        squared_diff = diff ** 2
        sigma_squared = 2 * (sigma_exp ** 2)
        gmf = torch.exp(-squared_diff / sigma_squared)
        x = torch.mul(x_exp.squeeze(), gmf)
        x = torch.mul(x, self.parameter)

        return torch.sum(x, dim=-1)


class HGNN_fc(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(HGNN_fc, self).__init__()
        self.fc = nn.Linear(in_ch, out_ch)
        self.sg = nn.Sigmoid()

    def forward(self, x):
        return self.sg(self.fc(x))


class HGNN_embedding(nn.Module):
    def __init__(self, in_ch, n_hid, dropout=0.5):
        super(HGNN_embedding, self).__init__()
        self.dropout = dropout
        self.hgc1 = HGNN_conv(in_ch, n_hid)
        self.hgc2 = HGNN_conv(n_hid, n_hid)

    def forward(self, x, G):
        x = F.relu(self.hgc1(x, G))
        x = F.dropout(x, self.dropout)
        x = F.relu(self.hgc2(x, G))
        return x


class HGNN_classifier(nn.Module):
    def __init__(self, n_hid, n_class):
        super(HGNN_classifier, self).__init__()
        self.fc1 = nn.Linear(n_hid, 128)
        self.fc2 = nn.Linear(128, n_class)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x