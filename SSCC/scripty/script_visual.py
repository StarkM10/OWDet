import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

import pandas as pd
import seaborn as sns
from sklearn.manifold import TSNE
from matplotlib import pyplot as plt
import torch
import os
import random
import argparse
# from datasets.data import ModelNet40SVM, ScanObjectNNSVM, ModelNet10SVM
import numpy as np
import torch
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from torchvision.models import resnet34, resnet18, resnet50
from tqdm import tqdm
import torchvision.transforms as transforms
# from models.dgcnn import DGCNN, ResNet, DGCNN_partseg
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

import os
import argparse
import torch
import torchvision
import numpy as np
from torch.utils.data import Subset, SubsetRandomSampler

from utils import yaml_config_hook
from modules import resnet, network, transform
from evaluation import evaluation
from torch.utils import data
import copy
from sklearn import metrics

from utils.CustomDataset import CustomDataset
from utils.Kitty_CustomDataset import Kitty_CustomDataset
from xml.dom import minidom

def save_crop_img(loader):
    for step, (x, y, img, x_center, y_center, W, H) in enumerate(loader):
        continue

def inference(loader, model, device, mask):
    model.eval()
    feature_vector = []
    labels_vector = []
    # 轮廓系数
    silo_x = []
    # 标签
    block_image_map = []
    x_min_info = []
    y_min_info = []
    x_max_info = []
    y_max_info = []

    feats_test = []
    labels_test = []

    if mask is not None:
        mask_index = np.array(np.where(mask == 1))
        mask_ = torch.tensor(mask_index).squeeze().to(device)
        for step, (x, y, img, x_center, y_center, W, H) in enumerate(loader):
            x = x.to(device)
            with torch.no_grad():
                c, h = model.unk_forward_cluster(x, mask_)

            feats = h.detach().cpu().numpy()
            labels = c.detach().cpu().numpy()
            for feat in feats:
                feats_test.append(feat)
            for label in labels:
                labels_test.append(label)

            c = c.detach()
            h = h.detach()
            # silo_x.extend(h.cpu().detach().numpy())
            silo_x.extend(h.cpu())
            feature_vector.extend(c.cpu().detach().numpy())
            labels_vector.extend(y.numpy())
            # 标签信息
            block_image_map.append(img)
            x_min_info.append(x_center)
            y_min_info.append(y_center)
            x_max_info.append(W)
            y_max_info.append(H)
            pass

            if step % 20 == 0:
                print(f"Step [{step}/{len(loader)}]\t Computing features...")
    else:

        for step, (x, y, img, x_center, y_center, W, H) in enumerate(loader):
            x = x.to(device)
            with torch.no_grad():
                c, h = model.forward_cluster(x)

            feats = h.detach().cpu().numpy()
            labels = c.detach().cpu().numpy()
            for feat in feats:
                feats_test.append(feat)
            for label in labels:
                labels_test.append(label)

            c = c.detach()
            feature_vector.extend(c.cpu().detach().numpy())
            labels_vector.extend(y.numpy())
            if step % 20 == 0:
                print(f"Step [{step}/{len(loader)}]\t Computing features...")
    # silo_x = np.array(silo_x)
    feature_vector = np.array(feature_vector)
    # mar
    # for ii in range(60):
    labels_vector = np.array(labels_vector)
    if mask is not None:
        labels_vector = labels_vector
    print("Features shape {}".format(feature_vector.shape))
    # print(block_image_map)
    print("block_image_map:"+str(len(block_image_map)))
    return feature_vector, labels_vector, silo_x, block_image_map, x_min_info, y_min_info, x_max_info, y_max_info , feats_test , labels_test

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    parser = argparse.ArgumentParser()
    config = yaml_config_hook("./config/t1_new_5.yaml")
    for k, v in config.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # dataset = Kitty_CustomDataset(
    #     txt_dir='./datasets/kitty_t1_train',
    #     transform=transform.Transforms(size=args.image_size).test_transform,
    #     test=True,
    # )
    unk_dataset = CustomDataset(
        txt_dir='/home/starkmar/Desktop/code/cc/datasets/test',
        transform=transform.Transforms(size=args.image_size).test_transform,
        test=False,
        unk_test=True
    )
    # class_num = args.cats
    # Compute the size of the subset to sample
    # subset_size = len(dataset) // 5
    # # Create a subset random sampler object
    # indices = list(range(len(dataset)))
    # subset_indices = indices[::5]  # select every 5th index
    # sampler = SubsetRandomSampler(subset_indices)
    # data_loader = torch.utils.data.DataLoader(
    #     dataset,
    #     batch_size=500,
    #     shuffle=False,
    #     sampler=None,
    #     drop_last=False,
    #     num_workers=args.workers,
    # )
    unk_data_loader = torch.utils.data.DataLoader(
        unk_dataset,
        batch_size=500,
        shuffle=False,
        sampler=None,
        drop_last=False,
        num_workers=args.workers,
    )

    # test_kuang
    save_crop_img(unk_data_loader)

    # res = resnet.get_resnet(args.resnet)
    # model = network.Network(res, args.feature_dim, class_num)
    # model_fp = os.path.join(args.model_path, "checkpoint_{}.tar".format(args.start_epoch))
    # print(model_fp)
    # model.load_state_dict(torch.load(model_fp, map_location=device.type)['net'])
    # model.to(device)

    # print("### Creating features from model ###")
    # X, Y, silo_x, block_image_map0, x_min_info0, y_min_info0, x_max_info0, y_max_info0, feats_test, labels_test = inference(unk_data_loader, model,
    #                                                                                                 device, mask=None)
    # # mask = evaluation.get_mask(Y, X)
    # # X, Y, silo_xx, block_image_map, x_min_info, y_min_info, x_max_info, y_max_info, feats_test, labels_test = inference(unk_data_loader, model,
    # #                                                                                             device, mask)
    
    # # nmi, ari, f, acc, pur = evaluation.evaluate(Y, X)

    # # print('NMI = {:.4f} ARI = {:.4f} F = {:.4f} ACC = {:.4f} PUR = {:.4f}'.format(nmi, ari, f, acc, pur))

    # feats_test = np.array(feats_test)
    # labels_test = np.array(labels_test)
    # print(feats_test.shape)
    # print(labels_test.shape)

    # feats_test_embedded = TSNE(n_components=2, learning_rate='auto', init='pca', perplexity=10).fit_transform(feats_test)
    # df = pd.DataFrame()
    # df["label"] = labels_test
    # df["axis-0"] = feats_test_embedded[:, 0]
    # df["axis-1"] = feats_test_embedded[:, 1]

    # # color_dict = {i: sns.color_palette()[i] for i in range(int(max(df["label"]))+1)}
    # # 创建颜色字典
    # max_label = int(max(df["label"]))
    # palette_length = max_label + 1  # 调色板长度至少为最大标签值加 1
    # color_palette = sns.color_palette("tab10", n_colors=palette_length)  # 使用 "tab10" 调色板，也可以选择其他调色板
    # color_dict = {i: color_palette[i] for i in range(palette_length)}



    # plt.figure(figsize=(6, 5))
    # sns.scatterplot(
    #     x="axis-0", y="axis-1",
    #     hue="label",
    #     palette=color_dict,
    #     data=df,
    #     legend=False,
    #     alpha=0.8,
    #     s=20
    # )
    # # plt.legend(bbox_to_anchor=(1, 1), borderaxespad=0)
    # # plt.legend(bbox_to_anchor=(0.5, -0.05), loc='upper center', ncol=10)
    # plt.xlabel('')
    # plt.ylabel('')
    # plt.show()

    # pass

'''
20
NMI = 0.2482 ARI = 0.0871 F = 0.1128 ACC = 0.1771 PUR = 0.2136
50
NMI = 0.3071 ARI = 0.1173 F = 0.1427 ACC = 0.2109 PUR = 0.2639
100
NMI = 0.3769 ARI = 0.1749 F = 0.1995 ACC = 0.2777 PUR = 0.3561
150
NMI = 0.3687 ARI = 0.1804 F = 0.2041 ACC = 0.2832 PUR = 0.3386
180
NMI = 0.3739 ARI = 0.1734 F = 0.1989 ACC = 0.2893 PUR = 0.3667
'''





















# # 创建一个简单的数据集
# X, _ = make_blobs(n_samples=300, centers=4, random_state=42)

# # 应用K-means算法
# kmeans = KMeans(n_clusters=4, random_state=42)
# kmeans.fit(X)

# # 获取聚类标签
# labels = kmeans.labels_

# # 获取聚类中心
# centers = kmeans.cluster_centers_

# # 可视化结果
# plt.figure(figsize=(8, 6))
# plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
# plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=200, label='Centroids')

# # 添加图例和标题
# plt.legend()
# plt.title('K-Means Clustering Visualization')
# plt.xlabel('Feature 1')
# plt.ylabel('Feature 2')

# # 显示图形
# plt.show()
# x = 1