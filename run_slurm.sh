#! /bin/bash
#SBATCH --job-name=evadia
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16  # Allocate 16 CPUs per task
#SBATCH --mem=300G          # Allocate 512GB of memory per node
#SBATCH --gres=gpu:1        # Allocate 1 GPU per node
#SBATCH --constraint=a100
#SBATCH --output=eval.out

python run.py
