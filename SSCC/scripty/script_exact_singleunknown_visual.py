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
from PIL import Image,ImageDraw

# dir_path = f"/home/starkmar/Desktop/code/cc/file_save/save_result2_pur"
dir_path = f"/media/D/starkm/Modelpth/cc/end1"


def analyse(idx_info, pre_labels, image_names, x_min_info, y_min_info, x_max_info, y_max_info) :
    # if not os.path.exists(dir_path):
    #     os.mkdir(dir_path)
    # pre_dicts = {}
    if not os.path.exists(dir_path):
        os.mkdir(dir_path)
    for i in idx_info:
        pre_label = pre_labels[i]
        image_name = image_names[i]
        x_min = x_min_info[i]
        y_min = y_min_info[i]
        x_max = x_max_info[i]
        y_max = y_max_info[i]

        save_dir = os.path.join(dir_path, f"pre_label_{pre_label}")
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
        save_path = f"{save_dir}/{image_name}_{x_min}_{y_min}_{x_max}_{y_max}.jpg"
        image_path = os.path.join('/media/D/dataset/Object_Detection/kitty/JPEGImages',image_name+".png")
        image = Image.open(image_path).convert('RGB')
        draw = ImageDraw.Draw(image)
        rectangle_width = 2
        rectangle_color = "red"
        draw.rectangle( [x_min,y_min,x_max,y_max], outline=rectangle_color, width=rectangle_width )
        image.save(save_path)
        print(f"done... {save_path}")
        # pre_dicts[pre_label].append({"image_name":image_name, "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max})
    
def inference(dataloader, model, device, mask) :
    model.eval()
    
    pre_labels = []
    feature_vector = []

    image_names = []
    idx_info = []
    x_min_info = []
    y_min_info = []
    x_max_info = []
    y_max_info = []
    for step, (image, number_label, image_name, x,y,w,h, idx) in enumerate(dataloader):
        image = image.to(device)
        with torch.no_grad():
            pre_label, feature =  model.forward_cluster(image)
        pre_label = pre_label.detach()
        feature = feature.detach()
        pre_labels.extend(pre_label.cpu().detach().numpy())
        feature_vector.extend(feature.cpu())
        image_names.append(image_name)
        x_min_info.append(x.numpy())
        y_min_info.append(y.numpy())
        x_max_info.append(w.numpy())
        y_max_info.append(h.numpy())
        idx_info.append(idx.numpy())
        if step % 20 == 0:
            print(f"Step [{step}/{len(dataloader)}]\t Computing features...")
    pre_labels = np.array(pre_labels)
    pre_labels_list = [tup for tup in pre_labels ]
    image_names = [item for tup in image_names for item in tup]
    x_min_info = [item for tup in x_min_info for item in tup]
    y_min_info = [item for tup in y_min_info for item in tup]
    x_max_info = [item for tup in x_max_info for item in tup]
    y_max_info = [item for tup in y_max_info for item in tup]
    idx_info = [item for tup in idx_info for item in tup]

    return idx_info, pre_labels_list, image_names, x_min_info, y_min_info, x_max_info, y_max_info, pre_labels, feature_vector

def compute_silo(pre_labels, feature_vector):

    num_classes = 6
    instances_num = len(pre_labels)
    feature_list = []
    for i in range(instances_num):
        feature_list.append(feature_vector[i].tolist())
    
    pre_list = torch.tensor(pre_labels).tolist()
    silo_result = metrics.silhouette_samples(feature_list, pre_list, metric='euclidean')

    silo_result_cluster = [[] for _ in range(num_classes)]
    cls_imgnum_map = [[] for _ in range(num_classes)]
    for i in range(instances_num):
        label = pre_labels[i].item()
        silo_result_cluster[label].append(silo_result[i])
        cls_imgnum_map[label].append(i)
    silo_result_cluster_avg = []
    silo_cluster_number = []
    for class_idx in range(num_classes):
        cls_sum = sum(silo_result_cluster[class_idx])
        cls_num = len(silo_result_cluster[class_idx])
        silo_cluster_number.append(cls_num)
        if cls_num == 0:
            average = 0
        else:
            average = cls_sum / cls_num
        silo_result_cluster_avg.append(average)
    sorted_indices = sorted(range(len(silo_result_cluster_avg)), key=lambda x: silo_result_cluster_avg[x], reverse=True)
    top_silo_values = [silo_result_cluster_avg[i] for i in sorted_indices[:]]
    top_silo_indices = sorted_indices[:]
    print("silhouette_samples values  :", top_silo_values)
    print("silhouette top_silo_indices:", top_silo_indices)
    with open (os.path.join(dir_path, "siloresult.txt" ), "w") as f:
        f.write(f"silhouette_samples values  :{top_silo_values}\n")
        f.write(f"silhouette top_silo_indices  :{top_silo_indices}\n")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    parser = argparse.ArgumentParser()
    config = yaml_config_hook("./config/t1_kitty.yaml")
    for k, v in config.items():
        parser.add_argument( f"--{k}", default=v, type=type(v))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # known_dataset = Kitty_CustomDataset(
    #     txt_dir = f"./datasets/output_txt/kitty_t1_train",
    #     transform = transform.Transforms(size=args.image_size).test_transform,
    #     test = True
    # )

    unknown_dataset = Kitty_CustomDataset(
        txt_dir = f"./datasets/output_txt/kitty_t1_train_onlyunknown",
        transform = transform.Transforms(size=args.image_size).test_transform,
        test = True,
        unk_test= True ,
    )

    # known_dataloader = torch.utils.data.DataLoader(
    #     known_dataset,
    #     batch_size=args.batch_size,
    #     shuffle=False,
    #     sample=None,
    #     drop_last=False,
    #     num_workers=args.workers,
    # )

    unknown_dataloader = torch.utils.data.DataLoader(
        unknown_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=None,
        drop_last=False,
        num_workers=args.workers,
    )

    res = resnet.get_resnet(args.resnet)
    model = network.Network(res, args.feature_dim, args.cats)
    model_load = os.path.join( args.model_path, "checkpoint_{}.tar".format(args.start_epoch))
    model.load_state_dict(torch.load(model_load, map_location=device.type)['net'])
    model.to(device)

    idx_info, pre_labels_list, image_names, x_min_info, y_min_info, x_max_info, y_max_info, pre_labels, feature_vector  = inference(unknown_dataloader, model, device, False)
    analyse(idx_info, pre_labels_list, image_names, x_min_info, y_min_info, x_max_info, y_max_info)
    compute_silo(pre_labels_list, feature_vector)
    