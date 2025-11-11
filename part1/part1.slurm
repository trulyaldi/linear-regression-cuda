#!/bin/bash
#SBATCH --job-name=A5_Part1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --partition=NVIDIA
#SBATCH --output=log-%j.out
#SBATCH --error=log-%j.err

module purge
module load GCC/13.3.0
module load CUDA/12.8.0


cd part1

export OMP_NUM_THREADS=4

make clean
make
./bin/part1

echo "Part 1 complete."