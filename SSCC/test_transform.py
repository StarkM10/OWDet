import os
import numpy as np
import torch
import torchvision
import argparse
import cv2
from  PIL import Image
from torch.utils.tensorboard import SummaryWriter

from modules import transform, resnet, network, contrastive_loss
from utils import yaml_config_hook, save_model
from torch.utils import data

from utils.CustomDataset import CustomDataset
from utils.Kitty_CustomDataset import Kitty_CustomDataset

if __name__ == '__main__':
    img_path = "/home/starkm/Videos/图片1.jpg"
    save_path = '/media/D/starkm/vos_oln_gai/'
    lena_BGR = cv2.imread(img_path)
    lena_HSV = cv2.cvtColor(lena_BGR, cv2.COLOR_BGR2HSV)
    cv2.namedWindow('image')
    cv2.imshow('image', lena_HSV)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.imwrite(save_path, lena_HSV + "test.png")