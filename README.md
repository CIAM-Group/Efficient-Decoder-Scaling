# Efficient Decoder Scaling Strategy for Constructive Neural Routing Solvers

This repository contains the code for our NeurIPS 2026 paper. We study how to efficiently scale the decoders of constructive neural routing solvers.

**[Paper (OpenReview)](https://openreview.net/pdf?id=oZT5mxz9Nn)** · **[Dataset (Google Drive)](https://drive.google.com/drive/folders/1ELm1mUkOwekWv0_q3y9aZVfsWjTm08zY?usp=drive_link)**

## Dependencies

```bash
pip install torch==1.12.1
```

## Implementation

Run each command block from the repository root.

### Testing

Place the test data in `data/test_dataset/`. In `eval/test.py`, set `CHECKPOINT_PATH` to the checkpoint you want to evaluate and set `DEPTH` and `WIDTH` to match it.

```bash
cd eval
python test.py
```

### Training

Place the extracted training files in `data/train_dataset/`. For **single-GPU training**, set `DDP = False` in `train/train.py` and select the GPU with `CUDA_DEVICE_NUM`.

```bash
cd train
python train.py
```

For **multi-GPU training**, set `DDP = True` and match `GPU_NUM` to the number of processes. For example, to train on two GPUs, set `GPU_NUM = 2` and run:

```bash
cd train
torchrun --nproc_per_node=2 train.py
```

## Acknowledgements

This implementation builds on [LEHD](https://github.com/CIAM-Group/NCO_code/tree/main/single_objective/LEHD) and [POMO](https://github.com/yd-kwon/POMO). We thank the authors for making their code available.

