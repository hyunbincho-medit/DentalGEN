FROM pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
RUN apt-get update && apt-get install -y --no-install-recommends curl xz-utils git \
      libgl1 libegl1 libgomp1 libglib2.0-0 libsm6 libice6 libxi6 libxrender1 libxxf86vm1 libxfixes3 libxkbcommon0 libx11-6 libxext6 \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/blender && curl -fsSL https://download.blender.org/release/Blender3.6/blender-3.6.23-linux-x64.tar.xz \
    | tar -xJ --strip-components=1 -C /opt/blender && ln -s /opt/blender/blender /usr/local/bin/blender
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt open3d==0.18.0
ARG UID=1000
ARG GID=1000
RUN groupadd -o -g ${GID} app && useradd -o -m -u ${UID} -g ${GID} app
USER app
WORKDIR /workspace
CMD ["sleep", "infinity"]
