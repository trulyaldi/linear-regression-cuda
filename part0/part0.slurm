#!/bin/bash
#SBATCH --job-name=A5_Part0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --partition=NVIDIA
#SBATCH --output=log-%j.out
#SBATCH --error=log-%j.err

module purge
module load GCC/13.3.0
module load CUDA/12.8.0

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/part0"

make clean
make
./bin/part0

echo "Part 0 complete."