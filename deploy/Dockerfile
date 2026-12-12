FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

ARG MINILLM_REF=main
RUN pip install "minillm[server] @ https://github.com/astroyuvinut/minillm/archive/${MINILLM_REF}.tar.gz"

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user
WORKDIR /home/user/app

RUN hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir checkpoints/qwen2.5-0.5b-instruct

EXPOSE 8000

CMD ["minillm-serve", \
     "--ckpt", "checkpoints/qwen2.5-0.5b-instruct", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--max-batch", "8", "--max-len", "2048", "--kv-cache-gb", "1", "--max-waiting", "32", \
     "--cors-origins", "https://astroyuvinut.github.io"]
