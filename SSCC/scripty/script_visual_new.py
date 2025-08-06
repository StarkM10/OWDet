import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader
import os
import argparse
import yaml
from evaluation import evaluation
from utils import yaml_config_hook
from utils.CustomDataset import CustomDataset
from utils.Kitty_CustomDataset import Kitty_CustomDataset
# from utils import transform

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

def inference(loader, model, device, mask):
    model.eval()
    feature_vector = []
    labels_vector = []
    silo_x = []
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
            silo_x.extend(h.cpu())
            feature_vector.extend(c.cpu().detach().numpy())
            labels_vector.extend(y.numpy())
            block_image_map.append(img)
            x_min_info.append(x_center)
            y_min_info.append(y_center)
            x_max_info.append(W)
            y_max_info.append(H)

            if step % 20 == 0:
                print(f"Step [{step}/{len(loader)}]\t Computing features...")

    else:
        for step, (x, y, img, x_center, y_center, W, H) in enumerate(loader):
            x = x.to(device)
            with torch.no_grad():
                c, h = model.forward_cluster(x)
            c = c.detach()
            feature_vector.extend(c.cpu().detach().numpy())
            labels_vector.extend(y.numpy())

            if step % 20 == 0:
                print(f"Step [{step}/{len(loader)}]\t Computing features...")

    feature_vector = np.array(feature_vector)
    labels_vector = np.array(labels_vector)
    print("Features shape {}".format(feature_vector.shape))
    print("block_image_map:" + str(len(block_image_map)))

    return feature_vector, labels_vector, silo_x, block_image_map, x_min_info, y_min_info, x_max_info, y_max_info, feats_test, labels_test

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    config = yaml_config_hook("./config/t1_kitty.yaml")
    for k, v in config.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Kitty_CustomDataset(
        txt_dir='./datasets/kitty_t1_train',
        transform=transform.Transforms(size=args.image_size).test_transform,
        test=True,
    )
    unk_dataset = Kitty_CustomDataset(
        txt_dir='./datasets/kitty_t1_train_unknown_class',
        transform=transform.Transforms(size=args.image_size).test_transform,
        test=False,
        unk_test=True
    )
    class_num = args.cats

    data_loader = DataLoader(
        dataset,
        batch_size=500,
        shuffle=False,
        num_workers=args.workers,
    )
    unk_data_loader = DataLoader(
        unk_dataset,
        batch_size=500,
        shuffle=False,
        num_workers=args.workers,
    )

    model = torch.load(args.model_path, map_location=device)
    model.to(device)

    print("### Creating features from model ###")
    X, Y, silo_x, block_image_map0, x_min_info0, y_min_info0, x_max_info0, y_max_info0, _, _ = inference(data_loader, model, device, mask=None)
    mask = evaluation.get_mask(Y, X)
    X, Y, silo_xx, block_image_map, x_min_info, y_min_info, x_max_info, y_max_info, feats_test, labels_test = inference(unk_data_loader, model, device, mask)
    
    nmi, ari, f, acc, pur = evaluation.evaluate(Y, X)

    print('NMI = {:.4f} ARI = {:.4f} F = {:.4f} ACC = {:.4f} PUR = {:.4f}'.format(nmi, ari, f, acc, pur))

    feats_test = np.array(feats_test)
    labels_test = np.array(labels_test)
    print(feats_test.shape)
    print(labels_test.shape)

    feats_test_embedded = TSNE(n_components=2, learning_rate='auto', init='pca').fit_transform(feats_test)
    df = pd.DataFrame()
    df["label"] = labels_test
    df["axis-0"] = feats_test_embedded[:, 0]
    df["axis-1"] = feats_test_embedded[:, 1]

    color_dict = {i: sns.color_palette()[i] for i in range(int(max(df["label"]))+1)}

    plt.figure(figsize=(6, 5))
    sns.scatterplot(
        x="axis-0", y="axis-1",
        hue="label",
        palette=color_dict,
        data=df,
        legend=False,
        alpha=0.8,
        s=20
    )
    plt.xlabel('')
    plt.ylabel('')
    plt.show()