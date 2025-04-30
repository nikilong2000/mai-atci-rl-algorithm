#!/bin/bash
#SBATCH --qos=debug
#SBATCH --cpus-per-task=40 # Make sure this is appropriate for the node/job
#SBATCH --gres gpu:1
#SBATCH --time=30:00:00 # Increased time from previous examples
#SBATCH --job-name="mai_deep_learning"
#SBATCH --chdir=.
#SBATCH --output=mai_deep_learning_%j.out
#SBATCH --error=mai_deep_learning_%j.err

### Load modules consistently ###

echo "Loading modules..."
module purge # Start with a clean environment

module load python/3.12.1-gcc

# Load the specific TensorFlow version (GPU-enabled, ideally GCC-based if SciPy-bundle is)
# Replace 'tensorflow/2.16.1' with the correct version found via 'module avail'
# Ensure it's compatible with the SciPy-bundle toolchain if possible
module load tensorflow/2.16.1  # Or tensorflow/version-gpu-gcc-XYZ

# Load the SciPy bundle - this should provide pandas, numpy, scipy etc.
module load SciPy-bundle/2023.07-gfbf-2023a

# Load HDF5 *only* if it's not pulled in by TF/SciPy-bundle AND your code needs it
module load hdf5/1.14.1-2 # Use the specific version you had before if needed

# MKL might be handled by TensorFlow (often uses oneDNN/MKL) or SciPy-bundle (OpenBLAS)
# Avoid loading 'intel', 'impi', 'python/3.12.1', 'mkl' explicitly unless absolutely necessary
# and confirmed not to conflict.

echo "Modules loaded:"
module list # Print the loaded modules to the output file for debugging

echo "Running Python application..."
# The python executable should now be the one associated with TF/SciPy-bundle
python app_adapted-vgg.py all

echo "Job finished."