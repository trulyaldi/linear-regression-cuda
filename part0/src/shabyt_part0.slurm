#!/bin/bash
#SBATCH --job-name=a5-part0
#SBATCH --partition=NVIDIA
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00

module purge
module load GCC
module load CUDA/12.8.0

export OMP_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

cd /shared/home/aldiyar.moldazhanov/assignment-5-linear-regression-trulyaldi/part0

make clean
make -j2
./bin/part0