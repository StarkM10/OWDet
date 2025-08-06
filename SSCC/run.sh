#!/bin/bash
#SBATCH --gpus=1

# cd /mnt/nfs/data/home/1120220291/lwy/cc
cd /home/starkmar/Desktop/code/cc

module load anaconda/anaconda3-2022.10
module load cuda/11.1.0
# module load gcc-9
module load g++-9

source activate leepaper
# conda activate leepaper
nvidia-smi

# sbatch --gpus=1 -p gpu1 ./run.sh

# python main.py --config /mnt/nfs/data/home/1120220291/Point-MAE/cfgs/pretrain.yaml --exp_name pretrain_origin

# python cluster.py
python train.py
