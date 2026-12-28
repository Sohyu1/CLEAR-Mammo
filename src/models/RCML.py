# — coding: utf-8 –
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConflictCoefficient(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, belief_v, belief_t):
        concat = torch.cat([belief_v, belief_t], dim=-1)
        kappa = self.mlp(concat)
        return kappa.squeeze(-1)


class RCML(nn.Module):
    def __init__(self, num_views, dims, num_classes):
        super(RCML, self).__init__()
        self.num_views = num_views
        self.num_classes = num_classes
        self.EvidenceCollectors = nn.ModuleList([EvidenceCollector(dims[i], self.num_classes) for i in range(self.num_views)])

    def forward(self, X):
        target_device = X[0].device
        evidences = dict()
        for v in range(self.num_views):
            ec = self.EvidenceCollectors[v]
            ec = ec.to(target_device)
            self.EvidenceCollectors[v] = ec
            evidences[v] = ec(X[v]).to(target_device)
        evidence_a = evidences[0]
        for i in range(1, self.num_views):
            evidence_a = (evidences[i] + evidence_a) / 2
        return evidences, evidence_a


class RCA(nn.Module):
    def __init__(self, num_views, dims, num_classes, beta=0.9):
        super(RCA, self).__init__()
        self.num_views = num_views
        self.num_classes = num_classes
        self.beta = beta
        self.EvidenceCollectors = nn.ModuleList([EvidenceCollector(dims[i], self.num_classes) for i in range(self.num_views)])
        belief_dim = num_classes
        self.conflict_net = ConflictCoefficient(belief_dim, hidden_dim=64)

    def forward(self, X):
        target_device = X[0].device
        evidences = dict()

        for v in range(self.num_views):
            ec = self.EvidenceCollectors[v]
            ec = ec.to(target_device)
            self.EvidenceCollectors[v] = ec
            evidences[v] = ec(X[v]).to(target_device)

        e_v = evidences[0]
        e_t = evidences[1]

        belief_v = F.softmax(e_v, dim=-1)
        belief_t = F.softmax(e_t, dim=-1)

        self.conflict_net = self.conflict_net.to(target_device)
        kappa = self.conflict_net(belief_v, belief_t)

        e_f = e_v + self.beta * (1 - kappa) * e_t

        return evidences, e_f, kappa


class EvidenceCollector(nn.Module):
    def __init__(self, dims, num_classes):
        super(EvidenceCollector, self).__init__()
        self.num_layers = len(dims)
        self.net = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.net.append(nn.Linear(dims[i], dims[i + 1]))
            self.net.append(nn.ReLU())
            self.net.append(nn.Dropout(0.1))
        self.net.append(nn.Linear(dims[self.num_layers - 1], num_classes))
        self.net.append(nn.Softplus())

    def forward(self, x):
        target_device = x.device
        if next(self.net[0].parameters()).device != target_device:
            self.to(target_device)
        h = self.net[0](x)
        for i in range(1, len(self.net)):
            h = self.net[i](h)
        return h