# Reproducible environment for the offline pipeline and tests.
#   docker build -t label-free-selection .
#   docker run --rm label-free-selection                      # runs the tests
#   docker run --rm -v "$PWD/runs:/app/runs" label-free-selection \
#       python -m lfs.run --config configs/pilot.yaml --n-jobs 2
# For real TabPFN runs add: pip install -r requirements-tabpfn.txt (and mount a GPU with --gpus all).
FROM python:3.13-slim
WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY . .
RUN pip install --no-cache-dir --no-deps -e .
CMD ["python", "-m", "pytest", "-q"]
