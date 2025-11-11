#!/bin/bash
#SBATCH --job-name=A5_Part2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --partition=NVIDIA
#SBATCH --output=log-%j.out
#SBATCH --error=log-%j.err

module purge
module load GCC/9.3.0
module load CUDA/12.1.1


cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/part2"

make clean
make
./bin/part2

echo "Part 2 complete. Results in data/part2_results.txt"