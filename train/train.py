"""Training entry point for the gated TSP decoder."""

import json
import logging
import os
from pathlib import Path
import secrets
import sys

import torch
import torch.distributed as dist

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train.TSPTrainer import TSPTrainer as Trainer
else:
    from .TSPTrainer import TSPTrainer as Trainer


# Device and random seed
DEBUG_MODE = False
USE_CUDA = not DEBUG_MODE
CUDA_DEVICE_NUM = 0
DDP = True
GPU_NUM = 2
SEED = 123  

# Paths are relative to this entry file's directory.
TRAIN_DATA_DIR = '../data/train_dataset'
TEST_DATA_PATH = '../data/test_dataset/test_TSP100_n1w.txt'
RESULT_DIR = './result/{decoder_layer_num}layer_{embedding_dim}_seed{seed}'

# Training schedule
TOTAL_SAMPLE = 1000000
BATCH_SIZE = 1024
TOTAL_TRAIN_STEP = 60000
RELOAD_INTERVAL_STEP = TOTAL_SAMPLE // BATCH_SIZE
SAVE_INTERVAL_BATCHES = 500
TEST_INTERVAL_BATCHES = 100

REZERO_NORM = True
DECAY_STEPS = 100 * 98
DECAY_GAMMA = 0.997


env_params = {
    'data_path': TEST_DATA_PATH,
    'mode': 'train',
}

model_params = {
    'mode': 'train',
    'embedding_dim': 128,
    'decoder_layer_num': 6,
    'qkv_dim': 16,
    'head_num': 8,
    'ff_hidden_dim': 512,
    'rezero_norm': REZERO_NORM,
    'dropout': 0.0,
    'batchnorm': False,
}

optimizer_params = {
    'optimizer': {
        'lr': 1.25e-4,
        'betas': (0.9, 0.999),
        'eps': 1e-8,
        'weight_decay': 0.01,
        'amsgrad': False,
    },
    'scheduler': {
        'decay_steps': DECAY_STEPS,
        'decay_gamma': DECAY_GAMMA,
    },
}

trainer_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'use_ddp': DDP,
    'seed': SEED,
    'train_batch_size': BATCH_SIZE // GPU_NUM if DDP else BATCH_SIZE,
    'data_dir': TRAIN_DATA_DIR,
    'total_train_steps': TOTAL_TRAIN_STEP,
    'reload_interval_steps': RELOAD_INTERVAL_STEP,
    'save_interval_batches': SAVE_INTERVAL_BATCHES,
    'test_interval_batches': TEST_INTERVAL_BATCHES,
    'episodes_per_chunk': TOTAL_SAMPLE,
    'result_folder': RESULT_DIR,
}

tester_params = {
    'data_path': TEST_DATA_PATH,
    'episodes': 10000,
    'batch_size': 1000,
}

logger_params = {
    'log_file': {
        'filename': 'log.txt',
    },
}


def setup_distributed():
    if not trainer_params['use_ddp']:
        if int(os.environ.get('WORLD_SIZE', '1')) > 1:
            raise ValueError('Set DDP = True when launching multiple processes.')
        return 0, 1
    if 'RANK' not in os.environ:
        raise RuntimeError(
            'Launch DDP with torchrun, or set DDP = False for a single process.'
        )
    world_size = int(os.environ['WORLD_SIZE'])
    if world_size != GPU_NUM:
        raise ValueError('The number of torchrun processes must match GPU_NUM.')
    if trainer_params['use_cuda']:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group(backend='nccl' if trainer_params['use_cuda'] else 'gloo')
    return dist.get_rank(), world_size


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def _resolve_seed(seed):
    if seed is not None:
        return seed
    if not dist.is_initialized():
        return secrets.randbits(32)
    seed = secrets.randbits(32) if dist.get_rank() == 0 else 0
    device = (
        torch.device('cuda', torch.cuda.current_device())
        if dist.get_backend() == 'nccl'
        else torch.device('cpu')
    )
    seed_tensor = torch.tensor(seed, dtype=torch.int64, device=device)
    dist.broadcast(seed_tensor, src=0)
    return seed_tensor.item()


def _set_debug_mode():
    world_size = GPU_NUM if trainer_params['use_ddp'] else 1
    trainer_params.update(
        {
            'use_cuda': False,
            'train_batch_size': 2,
            'episodes_per_chunk': 2 * world_size,
            'total_train_steps': 2,
            'reload_interval_steps': 1,
            'save_interval_batches': 1,
            'test_interval_batches': 1,
        }
    )
    tester_params.update({'episodes': 2, 'batch_size': 1})


def _print_config(world_size):
    config = {
        'env_params': env_params,
        'model_params': model_params,
        'optimizer_params': optimizer_params,
        'trainer_params': trainer_params,
        'tester_params': tester_params,
        'logger_params': logger_params,
        'world_size': world_size,
        'torch_version': str(torch.__version__),
    }
    for name, value in config.items():
        logging.info('%s: %s', name, value)
    config_path = Path(trainer_params['result_folder']) / 'config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')


def main():
    os.chdir(Path(__file__).resolve().parent)
    if DEBUG_MODE:
        _set_debug_mode()
    if trainer_params['use_cuda'] and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Set USE_CUDA = False for a CPU run.')
    if DDP and BATCH_SIZE % GPU_NUM:
        raise ValueError('BATCH_SIZE must be divisible by GPU_NUM.')
    try:
        rank, world_size = setup_distributed()
        trainer_params['seed'] = _resolve_seed(trainer_params['seed'])
        trainer_params['result_folder'] = trainer_params['result_folder'].format(
            decoder_layer_num=model_params['decoder_layer_num'],
            embedding_dim=model_params['embedding_dim'],
            seed=trainer_params['seed'],
        )
        if rank == 0:
            result_folder = Path(trainer_params['result_folder'])
            if result_folder.exists() and any(result_folder.iterdir()):
                raise FileExistsError(f'Choose an empty RESULT_DIR: {result_folder}')
            result_folder.mkdir(parents=True, exist_ok=True)
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s | %(message)s',
                handlers=[
                    logging.StreamHandler(),
                    logging.FileHandler(
                        result_folder / logger_params['log_file']['filename']
                    ),
                ],
                force=True,
            )
            _print_config(world_size)

        trainer = Trainer(
            env_params=env_params,
            model_params=model_params,
            optimizer_params=optimizer_params,
            trainer_params=trainer_params,
            tester_params=tester_params,
        )
        trainer.run()
    finally:
        cleanup_distributed()


if __name__ == '__main__':
    main()
