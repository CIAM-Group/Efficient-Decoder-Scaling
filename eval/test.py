"""Configure inference here; the program prints only gap and total evaluation time."""

import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval.TSPTester import TSPTester as Tester
else:
    from .TSPTester import TSPTester as Tester


USE_CUDA = True
CUDA_DEVICE_NUM = 0
SEED = 42
DEPTH = 6
WIDTH = 128

PROBLEM_SIZE = 100
DISTRIBUTION = 'uniform'
USE_LIB = False
GREEDY_CONSTRUCT = False  # True selects the nearest-neighbor initial tour.
USE_RRC = False
RRC_BUDGET = 0

DATA_DIR = Path('../data/test_dataset')
CHECKPOINT_PATH = f'../result/ckpt/D{DEPTH}_W{WIDTH}_step60000.pt'

# problem size: (filename, episode count, batch size)
test_paras = {
    'uniform': {
        100: ('test_TSP100_n1w.txt', 10000, 1000),
        200: ('test_TSP200_n128.txt', 128, 128),
        500: ('test_TSP500_n128.txt', 128, 128),
        1000: ('test_TSP1000_n128.txt', 128, 128),
    },
    'LIB': {0: ('TSPlib70_5k.txt', 70, 1)},
}
for distribution, suffix in [
    ('explosion', 'explosion'),
    ('implosion', 'implosion'),
    ('cluster', 'cluster1'),
]:
    test_paras[distribution] = {
        size: (
            f'distribution/new_generated_test_LKH3_TSP{size}_n{episodes}_{suffix}.txt',
            episodes,
            batch,
        )
        for size, episodes, batch in [
            (100, 10000, 1000),
            (200, 128, 128),
            (500, 128, 128),
            (1000, 128, 16),
        ]
    }

problem_size = 0 if USE_LIB else PROBLEM_SIZE
distribution = 'LIB' if USE_LIB else DISTRIBUTION
filename, episodes, batch_size = test_paras[distribution][problem_size]

env_params = {
    'mode': 'test',
    'data_path': str(DATA_DIR / filename),
    'test_in_tsplib': USE_LIB,
    'tsplib_path': str(DATA_DIR / test_paras['LIB'][0][0]),
    'sub_path': False,
    'RRC_budget': RRC_BUDGET if USE_RRC else 0,
}

model_params = {
    'mode': 'test',
    'embedding_dim': WIDTH,
    'decoder_layer_num': DEPTH,
    'qkv_dim': 32 if WIDTH == 512 else 16,
    'head_num': 8 if WIDTH == 128 else 16,
    'ff_hidden_dim': WIDTH * 4,
    'rezero_norm': True,
    'dropout': 0.0,
    'batchnorm': False,
}

tester_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'seed': SEED,
    'test_episodes': episodes,
    'test_batch_size': batch_size,
    'greedy_construct': GREEDY_CONSTRUCT,
    'model_load': {'path': CHECKPOINT_PATH},
}


def main():
    os.chdir(Path(__file__).resolve().parent)
    tester = Tester(
        env_params=env_params, model_params=model_params, tester_params=tester_params
    )
    gap, total_time = tester.run()
    print(f'Gap: {gap:.6f}%')
    print(f'Total time: {total_time:.3f} s')
    return gap, total_time


if __name__ == '__main__':
    main()
