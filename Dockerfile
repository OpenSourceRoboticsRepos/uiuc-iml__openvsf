# OpenVSF (ICRA 2025, volumetric stiffness fields) - headless CPU replication image
#   docker build -t osrr/uiuc-iml__openvsf:demo .
#   docker run --rm --init --network none --cpus=2 --memory=6g osrr/uiuc-iml__openvsf:demo
# Raw data (npz, json): add  -e OUT_DIR=/out -v <dir writable by uid 1001>:/out
# No network is trained: only the point VSF, the sensors and the forward models are run.
FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libegl1 libglu1-mesa libgomp1 libx11-6 libglib2.0-0 libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

# klampt 0.10 needs numpy 2, hence open3d 0.19. PyPI packages first: the torch index
# alone cannot resolve typing_extensions
RUN pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 open3d==0.19.0 klampt==0.10.0 \
      "trimesh[easy]==4.5.3" cvxpy==1.6.0 osqp==0.6.7.post3 dacite==1.8.1 meshio==5.3.5 \
      opencv-python-headless==4.10.0.84 pyyaml==6.0.2 tqdm==4.67.1 matplotlib==3.9.3 pytest==8.3.4 \
      typing_extensions==4.12.2 sympy==1.13.1 networkx==3.4.2 filelock==3.16.1 fsspec==2024.10.0 \
    && pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

WORKDIR /opt/openvsf
COPY . .
RUN pip install --no-cache-dir --no-deps -e . && useradd -m -u 1001 demo && chown -R demo /opt/openvsf

ENV OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
USER demo
CMD ["python", "docker/demo/run_demo.py"]
