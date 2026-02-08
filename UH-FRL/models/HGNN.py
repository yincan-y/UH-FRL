from torch import nn ,Tensor
from models import HGNN_conv, HGNN_fc, HGNN_fuzzy, HGNN_classifier
import torch.nn.functional as F
import torch


class HGNN(nn.Module):
    def __init__(self, in_ch, n_class, n_hid, out_ft, rule_num, dropout=0.5):
        super(HGNN, self).__init__()
        self.dropout = dropout
        self.hgc1 = HGNN_conv(in_ch, n_hid)
        self.bn = nn.BatchNorm1d(n_hid)
        self.hgc2 = HGNN_conv(n_hid, out_ft)
        self.hfuzzy = HGNN_fuzzy(out_ft, rule_num)
        self.hfc1 = HGNN_fc(out_ft, out_ft)

        self.out_ft = out_ft

    def forward(self, x, G):
        x = F.relu(self.hgc1(x, G))
        x = self.bn(x.transpose(2, 1))
        x = F.dropout(x.transpose(2, 1), self.dropout)
        x = self.hgc2(x, G)
        x = self.hfuzzy(x)
        self.hfuzzy.sigma.data.clamp_(min=1e-2)
        x = self.hfc1(x)

        return x,


class HGCL(nn.Module):
    def __init__(self, HGNN: HGNN, proj_dim, tau, num_negs = None):
        super(HGCL, self).__init__()
        self.HGNN = HGNN
        self.proj_dim = proj_dim
        self.out_ft = self.HGNN.out_ft
        self.projection = nn.Linear(self.out_ft, self.proj_dim)
        self.tau = tau
        self.num_negs = num_negs




    def forward(self, x, Positive_G, Negative_G):
        Positive_X, gmf, mu,sigma = self.HGNN(x, Positive_G)
        Negative_X,_,_,_ = self.HGNN(x, Negative_G)

        Positive_X = self.projection(Positive_X)
        Negative_X = self.projection(Negative_X)


        return Positive_X, Negative_X, gmf, mu, sigma


    def f(self, x):
        return torch.exp(x / self.tau)

    def cosine_similarity(self, z1: Tensor, z2: Tensor):
        # Normalize over the feature dimension (k) for each ROI and sample
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        return torch.einsum('nri,nrj->nij', z1, z2)  # Compute similarity for each ROI

    def __semi_loss(self, h1: Tensor, h2: Tensor):
        # Flatten ROI and samples to compute similarities across all dimensions
        n, roi, k = h1.shape
        if self.num_negs is None:
            between_sim = self.f(self.cosine_similarity(h1, h2))  # (n, ROI, ROI)
            return -torch.log(between_sim.diagonal(dim1=1, dim2=2).sum(1) / between_sim.sum((1, 2)))
        else:
            pos_sim = self.f(F.cosine_similarity(h1.view(n, -1), h2.view(n, -1), dim=-1))
            negs = []
            for _ in range(self.num_negs):
                negs.append(h2[torch.randperm(n), :, :])
            negs = torch.stack(negs, dim=-1)
            neg_sim = self.f(F.cosine_similarity(h1.unsqueeze(-1).expand(-1, -1, -1, self.num_negs), negs, dim=2))
            return -torch.log(pos_sim / (pos_sim + neg_sim.sum(1)))

    def __loss(self, z1: Tensor, z2: Tensor, mean: bool):
        l1 = self.__semi_loss(z1, z2)
        l2 = self.__semi_loss(z2, z1)
        loss = (l1 + l2) * 0.5
        return loss.mean() if mean else loss.sum()

    def Contrast_loss(self, n1: Tensor, n2: Tensor, mean: bool = True):
        loss = self.__loss(n1, n2, mean)
        return loss

    def group_Contrast_loss(self, n1: Tensor, n2: Tensor,H1: Tensor, H2: Tensor, mean: bool = True):
        loss = self.__group_loss(n1, n2,H1, H2, mean)
        return loss

    def __group_loss(self, n1: Tensor, n2:Tensor, H1: Tensor, H2: Tensor, mean: bool = True):

        hypergraph_feature1 = torch.matmul(H1.transpose(1,2), n1)
        hypergraph_feature2 = torch.matmul(H2.transpose(1,2), n2)

        l1 = self.__semi_loss(hypergraph_feature1, hypergraph_feature2)
        l2 = self.__semi_loss(hypergraph_feature2, hypergraph_feature1)

        loss = (l1 + l2) * 0.5
        return loss.mean() if mean else loss.sum()


    def hypergraph_data(self, data: Tensor, H: Tensor):

        new_data = data.unsqueeze(-2) * H.unsqueeze(-1)
        return new_data.flatten(start_dim=2)


class HGclassifier(nn.Module):
    def __init__(self, in_ft,n_class):
        super(HGclassifier, self).__init__()

        self.classifier = HGNN_classifier(in_ft, n_class)

    def forward(self, x):
        x_shap = self.classifier(x)
        x =x_shap.max(dim=1)[0]

        return x, x_shap
