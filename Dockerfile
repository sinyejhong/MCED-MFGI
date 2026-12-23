# NVIDIA CUDA and cuDNN base environment
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

# Base environment
ENV DEBIAN_FRONTEND=noninteractive

# Repository bind-mount location
WORKDIR /workspace/mced-mfgi

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    bzip2 \
    git \
    vim \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libffi7 \
    ninja-build \
    build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

# Miniconda
RUN curl -L -o /tmp/Miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    bash /tmp/Miniconda.sh -b -p /opt/conda && \
    rm /tmp/Miniconda.sh

ENV PATH=/opt/conda/bin:$PATH

# Python environment
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda update -n base -c defaults conda -y && \
    conda create -y -n mced_mfgi python=3.9.18 && \
    echo "source /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate mced_mfgi" >> ~/.bashrc

# PyTorch and Python packages
RUN conda run -n mced_mfgi pip install --no-cache-dir --root-user-action=ignore \
    torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113

ENV PIP_DEFAULT_TIMEOUT=120 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_PROGRESS_BAR=off

# Keep these groups separate so failed downloads and dependency conflicts are
# visible in non-interactive builds and successful groups remain cacheable.
RUN /opt/conda/envs/mced_mfgi/bin/python -m pip install --no-cache-dir --root-user-action=ignore \
    numpy==1.23.0 \
    scipy==1.13.1 \
    scikit-image==0.24.0 \
    scikit-learn==1.6.1 \
    numba==0.59.0

RUN /opt/conda/envs/mced_mfgi/bin/python -m pip install --no-cache-dir --root-user-action=ignore \
    openmim==0.3.9 \
    kornia==0.6.8 \
    spconv-cu113 \
    tensorboardX

RUN /opt/conda/envs/mced_mfgi/bin/python -m pip install --no-cache-dir --root-user-action=ignore \
    cython \
    shapely \
    timm \
    h5py \
    submitit \
    fvcore==0.1.5.post20221221 \
    iopath==0.1.9 \
    omegaconf==2.3.0 \
    hydra-core==1.3.2 \
    black==25.11.0 \
    matplotlib \
    opencv-python-headless==4.11.0.86 \
    pypng \
    pyyaml \
    easydict \
    SharedArray \
    tensorboard

RUN /opt/conda/envs/mced_mfgi/bin/mim install mmcv==2.1.0 && \
    /opt/conda/envs/mced_mfgi/bin/mim install mmdet==3.3.0 && \
    /opt/conda/envs/mced_mfgi/bin/python -m pip uninstall -y opencv-python && \
    /opt/conda/envs/mced_mfgi/bin/python -m pip install --no-cache-dir --root-user-action=ignore --force-reinstall \
        numpy==1.23.0 opencv-python-headless==4.11.0.86 && \
    /opt/conda/envs/mced_mfgi/bin/python -c "import cv2, mmcv, numpy, torch; assert numpy.__version__ == '1.23.0'; print(torch.__version__, numpy.__version__, cv2.__version__, mmcv.__version__)"

# TensorBoard port
EXPOSE 8766

# Interactive shell; .bashrc activates the Conda environment.
CMD ["/bin/bash"]
