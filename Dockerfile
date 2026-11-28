FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libgles2 \
    libosmesa6 \
    libglfw3 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /workspace/requirements.txt

RUN python -c "import glob; print('\n'.join(glob.glob('/usr/local/lib/python*/site-packages/nvidia/*/lib')))" > /etc/ld.so.conf.d/nvidia-pip.conf && \
    ldconfig

COPY . /workspace

CMD ["bash"]
