"""Step-based supervised training with one optimizer update per decoded node."""

import csv
import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .TSPEnv import TSPEnv as Env
from .TSPModel import TSPModel as Model


class TSPDataset(Dataset):
    def __init__(self, path, episodes):
        data = torch.load(path, map_location="cpu")
        self.nodes = data["nodes"][:episodes]
        self.tours = data["tours"][:episodes]
        if len(self.nodes) != episodes or len(self.tours) != episodes:
            raise ValueError(f"{path}: expected at least {episodes} instances")
        if self.nodes.shape[1:] != (100, 2) or self.tours.shape[1:] != (100,):
            raise ValueError(
                "Expected nodes [episodes, 100, 2] and tours [episodes, 100]"
            )

    def __len__(self):
        return len(self.nodes)

    def __getitem__(self, index):
        return self.nodes[index], self.tours[index]


class TSPTrainer:
    def __init__(
        self, env_params, model_params, optimizer_params, trainer_params, tester_params
    ):
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params
        self.tester_params = tester_params
        self.ddp = trainer_params['use_ddp']
        self.rank = dist.get_rank() if self.ddp else 0
        self.world_size = dist.get_world_size() if self.ddp else 1
        self.logger = logging.getLogger('trainer')
        self.result_folder = Path(trainer_params['result_folder'])

        if trainer_params['use_cuda']:
            device_num = (
                int(os.environ['LOCAL_RANK'])
                if self.ddp
                else trainer_params['cuda_device_num']
            )
            torch.cuda.set_device(device_num)
            self.device = torch.device('cuda', device_num)
        else:
            self.device = torch.device('cpu')

        # Keep CPU initialization and parameter order identical to the reference.
        torch.manual_seed(trainer_params['seed'])
        self.model = Model(**model_params).to(self.device)
        if self.ddp:
            device_ids = [self.device.index] if self.device.type == 'cuda' else None
            self.model = DistributedDataParallel(
                self.model, device_ids=device_ids, find_unused_parameters=True
            )
        self.env = Env(**env_params)
        self.env.to_device(self.device)
        if self.rank == 0:
            self.logger.info(
                'Number of parameters: %d',
                sum(p.numel() for p in self.model.parameters()),
            )
            self.greedy_test_env = Env(
                **dict(env_params, data_path=tester_params['data_path'])
            )
            self.greedy_test_env.to_device(self.device)
            self.greedy_test_env.load_raw_data(tester_params['episodes'])

        self.optimizer = AdamW(self.model.parameters(), **optimizer_params['optimizer'])
        decay_steps = optimizer_params['scheduler']['decay_steps']
        decay_gamma = optimizer_params['scheduler']['decay_gamma']
        self.scheduler = LambdaLR(
            self.optimizer, lr_lambda=lambda step: decay_gamma ** (step // decay_steps)
        )

    @property
    def module(self):
        return self.model.module if self.ddp else self.model

    def _train_one_batch(self, batch_size):
        self.model.train()
        self.module.mode = "train"
        self.env.reset(self.env_params["mode"])
        probabilities = torch.ones((batch_size, 0), device=self.device)
        state, _, _, _ = self.env.pre_step()
        for step in range(self.env.problem_size):
            if step < 2:
                teacher = self.env.solution[:, -1 if step == 0 else 0]
                student = teacher
                prob = torch.ones((batch_size, 1), device=self.device)
            else:
                teacher, prob, _, student = self.model(
                    state, self.env.selected_node_list, self.env.solution, step
                )
                loss = -prob.type(torch.float64).log().mean()
                self.model.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
            state, _, _, _ = self.env.step(teacher, student)
            probabilities = torch.cat((probabilities, prob.detach()), dim=1)
        # The logged loss includes the two fixed nodes and uses float32.
        return -probabilities.log().mean().item()

    @torch.no_grad()
    def greedy_test_one_batch(self, test_num_episode, origin_batch_size):
        self.model.eval()
        self.module.mode = "test"
        env = self.greedy_test_env
        optimal_length = student_length = 0.0
        for episode in range(0, test_num_episode, origin_batch_size):
            size = min(origin_batch_size, test_num_episode - episode)
            env.load_problems(episode, size)
            env.reset(mode="test")
            state, _, _, _ = env.pre_step()
            for step in range(env.problem_size):
                if step == 0:
                    teacher = student = torch.zeros(
                        size, dtype=torch.int64, device=self.device
                    )
                else:
                    # Only rank 0 validates; bypass DDP collectives here.
                    teacher, _, _, student = self.module(
                        state, env.selected_node_list, env.solution, step
                    )
                state, optimal, predicted, _ = env.step(teacher, student)
            optimal_length += optimal.mean().item() * size
            student_length += predicted.mean().item() * size
        optimal_length /= test_num_episode
        student_length /= test_num_episode
        gap = (student_length - optimal_length) / optimal_length * 100
        return optimal_length, student_length, gap

    def record_validation(self, kind):
        scores = self.greedy_test_one_batch(
            self.tester_params["episodes"], self.tester_params["batch_size"]
        )
        self.logger.info(
            "%s validation | Teacher SCORE: %.4f | Student SCORE: %.4f | Gap: %.4f%%",
            kind,
            *scores,
        )
        with (self.result_folder / f"{kind}_gap.txt").open("a", newline="") as stream:
            csv.writer(stream).writerow(scores)

    def save_checkpoint(self, step):
        torch.save(
            {
                "global_step": step,
                "model_state_dict": self.module.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "model_params": self.model_params,
                "env_params": self.env_params,
                "optimizer_params": self.optimizer_params,
                "trainer_params": self.trainer_params,
                "tester_params": self.tester_params,
            },
            self.result_folder / f"checkpoint-step-{step}.pt",
        )

    def run(self):
        trainer_params = self.trainer_params
        global_step = 1
        chunk_index = 0
        if self.ddp:
            dist.barrier()
        while global_step <= trainer_params['total_train_steps']:
            path = (
                Path(trainer_params['data_dir'])
                / f"train_TSP100_n100w_{chunk_index}.pt"
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing training chunk: {path}")
            if self.rank == 0:
                self.logger.info("Step %d: Loading %s", global_step, path.name)
            dataset = TSPDataset(path, trainer_params['episodes_per_chunk'])
            sampler = None
            if self.ddp:
                # The historical sampler uses seed 0 independently of the model seed.
                sampler = DistributedSampler(
                    dataset, self.world_size, self.rank, shuffle=True, seed=0
                )
                sampler.set_epoch(chunk_index)
            loader = DataLoader(
                dataset,
                batch_size=trainer_params['train_batch_size'],
                sampler=sampler,
                shuffle=sampler is None,
                num_workers=0,
                pin_memory=self.ddp and self.device.type == "cuda",
            )
            for nodes, tours in loader:
                self.env.load_problems_dataloader(nodes, tours)
                loss = self._train_one_batch(nodes.size(0))
                reload_chunk = (
                    global_step % trainer_params['reload_interval_steps'] == 0
                )
                if self.rank == 0:
                    self.logger.info(
                        "Step: %d/%d | Loss: %.4f | Lr: %.4f",
                        global_step,
                        trainer_params['total_train_steps'],
                        loss,
                        self.scheduler.get_last_lr()[0] / 1e-4,
                    )
                    if global_step % trainer_params['save_interval_batches'] == 0:
                        self.save_checkpoint(global_step)
                    if global_step % trainer_params['test_interval_batches'] == 0:
                        self.record_validation("Step")
                    if reload_chunk:
                        self.record_validation("Epoch")
                global_step += 1
                if reload_chunk or global_step > trainer_params['total_train_steps']:
                    break
            if self.ddp:
                dist.barrier()
            chunk_index += 1
        if self.rank == 0:
            if (global_step - 1) % trainer_params['save_interval_batches']:
                self.save_checkpoint(global_step - 1)
            self.logger.info("Training finished at step %d", global_step - 1)
