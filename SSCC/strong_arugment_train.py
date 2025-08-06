import os
import numpy as np
import torch
import torchvision
import argparse

from torch.utils.tensorboard import SummaryWriter

from modules import transform, resnet, network, contrastive_loss
from utils import yaml_config_hook, save_model
from torch.utils import data

from utils.CustomDataset import CustomDataset
from utils.Kitty_CustomDataset import Kitty_CustomDataset


def train():
    loss_epoch = 0
    # for step, ((x_i, x_j), labels) in enumerate(data_loader):
    for step, ((x_i, x_j, x_z), labels, img, x_center, y_center, W, H) in enumerate(data_loader):
        optimizer.zero_grad()
        x_i = x_i.to('cuda')
        x_j = x_j.to('cuda')
        x_z = x_z.to('cuda')
        z_i, z_j, z_z, c_i, c_j, c_z = model.forward_strong(x_i, x_j, x_z)
        loss_instance_1 = criterion_instance(z_i, z_j, labels)
        loss_instance_2 = criterion_instance(z_i, z_z, labels)
        loss_instance_3 = criterion_instance(z_j, z_z, labels)
        loss_cluster_1 = criterion_cluster(c_i, c_j)
        loss_cluster_2 = criterion_cluster(c_i, c_z)
        loss_cluster_3 = criterion_cluster(c_j, c_z)
        loss_instance = loss_instance_1 + loss_instance_3 + loss_instance_2
        loss_cluster = loss_cluster_1 + loss_cluster_2 + loss_cluster_3
        loss = loss_instance + loss_cluster
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            print(
                f"Step [{step}/{len(data_loader)}]\t loss_instance: {loss_instance.item()}\t loss_cluster: {loss_cluster.item()}")
        loss_epoch += loss.item()
    return loss_epoch


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    parser = argparse.ArgumentParser()
    config = yaml_config_hook("config/t1_new_5.yaml")
    # config = yaml_config_hook("config/t1_kitty.yaml")
    for k, v in config.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))
    args = parser.parse_args()
    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    writer = SummaryWriter('./save/log/'+ args.model_path[5:])
    # prepare data
    if args.dataset == "CIFAR-10":
        train_dataset = torchvision.datasets.CIFAR10(
            root=args.dataset_dir,
            download=True,
            train=True,
            transform=transform.Transforms(size=args.image_size, s=0.5),
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=args.dataset_dir,
            download=True,
            train=False,
            transform=transform.Transforms(size=args.image_size, s=0.5),
        )
        dataset = data.ConcatDataset([train_dataset, test_dataset])
        class_num = 10
    elif args.dataset == "CIFAR-100":
        train_dataset = torchvision.datasets.CIFAR100(
            root=args.dataset_dir,
            download=True,
            train=True,
            transform=transform.Transforms(size=args.image_size, s=0.5),
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=args.dataset_dir,
            download=True,
            train=False,
            transform=transform.Transforms(size=args.image_size, s=0.5),
        )
        dataset = data.ConcatDataset([train_dataset, test_dataset])
        class_num = 20
    elif args.dataset == "ImageNet-10":
        dataset = torchvision.datasets.ImageFolder(
            root='datasets/imagenet-10',
            transform=transform.Transforms(size=args.image_size, blur=True),
        )
        class_num = 10
    elif args.dataset == "ImageNet-dogs":
        dataset = torchvision.datasets.ImageFolder(
            root='datasets/imagenet-dogs',
            transform=transform.Transforms(size=args.image_size, blur=True),
        )
        class_num = 15
    elif args.dataset == "tiny-ImageNet":
        dataset = torchvision.datasets.ImageFolder(
            root='datasets/tiny-imagenet-200/train',
            transform=transform.Transforms(s=0.5, size=args.image_size),
        )
        class_num = 200
    elif args.dataset == "sub_voc":
        dataset = torchvision.datasets.ImageFolder(
            root='/media/F/sub_voc/train',
            # root='/mnt/nfs/data/home/1120220291/lwy/cc/datasets/voc_coco/train',
            transform=transform.Transforms(s=0.5, size=args.image_size),
        )
        class_num = 80
    elif args.dataset == "mcc":
        dataset = CustomDataset(
            './datasets/t1_train_all',
                    transform=transform.Transforms(s=0.5, size=args.image_size),
        )
        class_num = args.cats
    # change
    elif args.dataset == "kitty":
        dataset = Kitty_CustomDataset(
            '/home/starkmar/Desktop/code/cc/datasets/output_txt/kitty_t1_train',
                    transform=transform.Transforms(s=0.5, size=args.image_size),
        )
        class_num = args.cats
    else:
        raise NotImplementedError
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
    )
    # initialize model
    res = resnet.get_resnet(args.resnet)
    model = network.Network(res, args.feature_dim, class_num)
    model = model.to('cuda')
    # optimizer / loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if args.reload:
        model_fp = os.path.join(args.model_path, "checkpoint_{}.tar".format(args.start_epoch))
        checkpoint = torch.load(model_fp)
        model.load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        args.start_epoch = checkpoint['epoch'] + 1
    loss_device = torch.device("cuda")
    criterion_instance = contrastive_loss.InstanceLoss(args.batch_size, args.instance_temperature, loss_device).to(
        loss_device)
    criterion_cluster = contrastive_loss.ClusterLoss(class_num, args.cluster_temperature, loss_device).to(loss_device)
    # train
    for epoch in range(args.start_epoch, args.epochs):
        lr = optimizer.param_groups[0]["lr"]
        loss_epoch = train()
        if epoch % 5 == 0:
            save_model(args, model, optimizer, epoch)
        print(f"Epoch [{epoch}/{args.epochs}]\t Loss: {loss_epoch / len(data_loader)}")
        writer.add_scalar('loss', loss_epoch / len(data_loader), epoch)
    save_model(args, model, optimizer, args.epochs)
