"""Inference and optional random reconstruction, with a single wall-clock timer."""

import time

import torch

from .TSPEnv import TSPEnv as Env
from .TSPModel import TSPModel as Model


class TSPTester:
    def __init__(self, env_params, model_params, tester_params):
        self.env_params = env_params
        self.model_params = model_params
        self.tester_params = tester_params
        if tester_params['test_episodes'] <= 0 or tester_params['test_batch_size'] <= 0:
            raise ValueError('Test episode and batch counts must be positive.')
        if env_params['test_in_tsplib'] and tester_params['test_batch_size'] != 1:
            raise ValueError('TSPLIB instances have different sizes; use batch size 1.')
        if env_params['RRC_budget'] < 0:
            raise ValueError('RRC_budget must be nonnegative.')
        if tester_params['use_cuda']:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    'CUDA is unavailable. Set USE_CUDA = False for CPU inference.'
                )
            torch.cuda.set_device(tester_params['cuda_device_num'])
            self.device = torch.device('cuda', tester_params['cuda_device_num'])
        else:
            self.device = torch.device('cpu')
        torch.manual_seed(tester_params['seed'])
        self.env = Env(**env_params)
        self.env.to_device(self.device)
        self.model = Model(**model_params).to(self.device)
        weights = torch.load(tester_params['model_load']['path'], map_location='cpu')
        self.model.load_state_dict(weights, strict=True)
        self.model.eval()

    @torch.no_grad()
    def run(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        start_time = time.perf_counter()
        if not self.env.test_in_tsplib:
            self.env.load_raw_data(self.tester_params['test_episodes'])
        optimal_sum = predicted_sum = 0.0
        episodes = self.tester_params['test_episodes']
        batch_size = self.tester_params['test_batch_size']
        for episode in range(0, episodes, batch_size):
            size = min(batch_size, episodes - episode)
            optimal, predicted, _ = self._test_one_batch(episode, size)
            optimal_sum += optimal * size
            predicted_sum += predicted * size
        self.optimal_score = optimal_sum / episodes
        self.student_score = predicted_sum / episodes
        gap = (self.student_score - self.optimal_score) / self.optimal_score * 100
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start_time
        return gap, elapsed

    def decide_whether_to_repair_solution(
        self,
        repaired,
        before_reward,
        after_reward,
        first_node_index,
        length_of_subpath,
        double_solution,
    ):
        problem_size = double_solution.shape[1] // 2
        end = first_node_index + length_of_subpath
        node_indices = double_solution[:, first_node_index:end].sort(dim=1).values
        repaired_nodes = node_indices.gather(1, repaired)
        improves = before_reward > after_reward
        double_solution[improves] = torch.cat(
            (
                double_solution[improves, :first_node_index],
                repaired_nodes[improves],
                double_solution[improves, end:],
            ),
            dim=1,
        )
        return double_solution[:, first_node_index : first_node_index + problem_size]

    @torch.no_grad()
    def _test_one_batch(self, episode, batch_size):
        self.env.load_problems(episode, batch_size)
        self.origin_problem = self.env.problems
        self.env.reset('test')
        if self.env.test_in_tsplib:
            optimal_length, _ = self.env._get_travel_distance_2(
                self.origin_problem, self.env.solution, need_optimal=True
            )
        else:
            optimal_length = self.env._get_travel_distance_2(
                self.origin_problem, self.env.solution
            )
        state, _, _, done = self.env.pre_step()
        current_step = 0
        while not done:
            if current_step == 0:
                selected = torch.zeros(
                    batch_size, dtype=torch.int64, device=self.device
                )
            elif self.tester_params['greedy_construct']:
                selected_nodes = self.env.selected_node_list
                current = self.origin_problem.gather(
                    1, selected_nodes[:, -1].view(batch_size, 1, 1).expand(-1, 1, 2)
                )
                distances = (self.origin_problem - current).norm(p=2, dim=2)
                distances.scatter_(1, selected_nodes, float('inf'))
                selected = distances.argmin(dim=1)
            else:
                selected, _, _, _ = self.model(
                    state.data,
                    self.env.selected_node_list,
                    self.env.solution,
                    current_step,
                )
            state, _, _, done = self.env.step(selected, selected)
            current_step += 1
        best_tour = self.env.selected_node_list

        for _ in range(self.env_params['RRC_budget']):
            self.env.load_problems(episode, batch_size)
            if torch.randint(low=0, high=100, size=[1], device=self.device)[0] >= 50:
                best_tour = torch.flip(best_tour, dims=[1])
            before, first, length, double_solution = self.env.destroy_solution(
                self.env.problems, best_tour
            )
            self.env.reset('test')
            state, _, _, done = self.env.pre_step()
            current_step = 0
            while not done:
                if current_step < 2:
                    selected = self.env.solution[:, -1 if current_step == 0 else 0]
                else:
                    selected, _, _, _ = self.model(
                        state.data,
                        self.env.selected_node_list,
                        self.env.solution,
                        current_step,
                        repair=True,
                    )
                state, _, after, done = self.env.step(selected, selected)
                current_step += 1
            repaired = torch.roll(self.env.selected_node_list, shifts=-1, dims=1)
            best_tour = self.decide_whether_to_repair_solution(
                repaired, before, after, first, length, double_solution
            )

        self.best_tour = best_tour
        predicted = self.env._get_travel_distance_2(self.origin_problem, best_tour)
        return (
            optimal_length.mean().item(),
            predicted.mean().item(),
            self.origin_problem.size(1),
        )
