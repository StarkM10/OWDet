import torch.nn as nn
import torch
from torch.nn.functional import normalize


class Network(nn.Module):
    def __init__(self, resnet, feature_dim, class_num):
        # 初始化函数，传入resnet、feature_dim和class_num
        super(Network, self).__init__()
        # 调用父类的初始化函数
        self.resnet = resnet
        # 将传入的resnet赋值给self.resnet
        self.feature_dim = feature_dim
        # 将传入的feature_dim赋值给self.feature_dim
        self.cluster_num = class_num
        # 将传入的class_num赋值给self.cluster_num
        self.instance_projector = nn.Sequential(
            nn.Linear(self.resnet.rep_dim, self.resnet.rep_dim),
            nn.ReLU(),
            nn.Linear(self.resnet.rep_dim, self.feature_dim),
        )
        # 定义instance_projector，将resnet的rep_dim映射到feature_dim
        self.cluster_projector = nn.Sequential(
            nn.Linear(self.resnet.rep_dim, self.resnet.rep_dim),
            nn.ReLU(),
            nn.Linear(self.resnet.rep_dim, self.cluster_num),
            nn.Softmax(dim=1)
        )

    def forward(self, x_i, x_j):
        h_i = self.resnet(x_i)
        h_j = self.resnet(x_j)

        z_i = normalize(self.instance_projector(h_i), dim=1)
        z_j = normalize(self.instance_projector(h_j), dim=1)

        c_i = self.cluster_projector(h_i)
        c_j = self.cluster_projector(h_j)

        return z_i, z_j, c_i, c_j

    def forward_strong(self, x_i, x_j, x_z):
        h_i = self.resnet(x_i)
        h_j = self.resnet(x_j)
        h_z = self.resnet(x_z)

        z_i = normalize(self.instance_projector(h_i), dim=1)
        z_j = normalize(self.instance_projector(h_j), dim=1)
        z_z = normalize(self.instance_projector(h_z), dim=1)

        c_i = self.cluster_projector(h_i)
        c_j = self.cluster_projector(h_j)
        c_z = self.cluster_projector(h_z)

        return z_i, z_j, z_z, c_i, c_j, c_z

    def forward_cluster(self, x):
        h = self.resnet(x)
        cm = self.cluster_projector(h)
        c = torch.argmax(cm, dim=1)
        return c, h
    
    def unk_forward_cluster(self, x , mask):
        h = self.resnet(x)
        c = self.cluster_projector(h)
        c = c[:,mask]
        c = torch.argmax(c, dim=1)
        return c, h