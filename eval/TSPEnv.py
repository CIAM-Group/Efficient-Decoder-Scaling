"""Uniform/distribution datasets, TSPLIB coordinates, and tour repair transitions."""

from dataclasses import dataclass
from itertools import islice

import torch


@dataclass
class Reset_State:
    problems: torch.Tensor


@dataclass
class Step_State:
    data: torch.Tensor
    first_node: torch.Tensor
    current_node: torch.Tensor


class TSPEnv:

    def __init__(self, **env_params):
        self.env_params = env_params
        self.problem_size = None
        self.data_path = env_params['data_path']
        self.sub_path = env_params['sub_path']
        self.batch_size = None
        self.problems = None
        self.first_node = None
        self.raw_data_nodes = []
        self.raw_data_tours = []
        self.selected_count = None
        self.current_node = None
        self.selected_node_list = None
        self.selected_student_list = None
        self.test_in_tsplib = env_params['test_in_tsplib']
        self.tsplib_path = env_params['tsplib_path']
        self.tsplib_cost = None
        self.tsplib_name = None
        self.tsplib_problems = None
        self.problem_max_min = None
        self.episode = None

    def load_problems(self, episode, batch_size):
        self.episode = episode
        self.batch_size = batch_size
        if not self.test_in_tsplib:
            self.problems, self.solution = (
                self.raw_data_nodes[episode : episode + batch_size],
                self.raw_data_tours[episode : episode + batch_size],
            )
            if self.sub_path:
                self.problems, self.solution = self.sampling_subpaths(
                    self.problems, self.solution, mode='train'
                )
            if_inverse = True
            if_inverse_index = torch.randint(low=0, high=100, size=[1])[0]
            if if_inverse_index < 50:
                if_inverse = False
            if if_inverse:
                self.solution = torch.flip(self.solution, dims=[1])
        else:
            self.tsplib_problems, self.tsplib_cost, self.tsplib_name = (
                self.make_tsplib_data(self.tsplib_path, episode)
            )
            self.tsplib_cost = self.tsplib_cost.to(self.device)
            self.problems = self.tsplib_problems.to(self.device).float()
            self.problem_max_min = [torch.max(self.problems), torch.min(self.problems)]
            self.problems = (self.problems - self.problem_max_min[1]) / (
                self.problem_max_min[0] - self.problem_max_min[1]
            ).clamp_min(1e-12)
            self.solution = None
        self.problem_size = self.problems.shape[1]
        self.to_device(self.device)

    def sampling_subpaths(
        self, problems, solution, length_fix=False, mode='test', repair=False
    ):
        problems_size = problems.shape[1]
        batch_size = problems.shape[0]
        embedding_size = problems.shape[2]
        first_node_index = torch.randint(low=0, high=problems_size, size=[1])[0]
        if mode == 'test':
            length_of_subpath = torch.randint(low=4, high=problems_size + 1, size=[1])[
                0
            ]
        elif length_fix:
            length_of_subpath = problems_size
        else:
            length_of_subpath = torch.randint(low=4, high=problems_size + 1, size=[1])[
                0
            ]
        first_node_index = int(first_node_index)
        length_of_subpath = int(length_of_subpath)
        double_solution = torch.cat([solution, solution], dim=-1)
        new_sulution = double_solution[
            :, first_node_index : first_node_index + length_of_subpath
        ]
        new_sulution_ascending, rank = torch.sort(
            new_sulution, dim=-1, descending=False
        )
        _, new_sulution_rank = torch.sort(rank, dim=-1, descending=False)
        index_2, _ = (
            torch.cat((new_sulution_ascending, new_sulution_ascending), dim=1)
            .type(torch.long)
            .sort(dim=-1, descending=False)
        )
        index_1 = torch.arange(batch_size, dtype=torch.long)[:, None].expand(
            batch_size, index_2.shape[1]
        )
        temp = torch.arange(embedding_size, dtype=torch.long)[None, :].expand(
            batch_size, embedding_size
        )
        index_3 = temp.repeat([1, length_of_subpath])
        new_data = problems[index_1, index_2, index_3].view(
            batch_size, length_of_subpath, 2
        )
        if repair == True:
            return (
                new_data,
                new_sulution_rank,
                first_node_index,
                length_of_subpath,
                double_solution,
            )
        else:
            return (new_data, new_sulution_rank)

    def load_raw_data(self, episode, begin_index=0):
        nodes, tours = [], []
        with open(self.data_path) as stream:
            for line in islice(stream, begin_index, begin_index + episode):
                fields = line.split()
                split = fields.index('output')
                nodes.append(
                    [
                        [float(fields[i]), float(fields[i + 1])]
                        for i in range(0, split, 2)
                    ]
                )
                tours.append([int(node) - 1 for node in fields[split + 1 : -1]])
        if len(nodes) != episode:
            raise ValueError(f'Expected {episode} instances, found {len(nodes)}')
        self.raw_data_nodes = torch.tensor(nodes)
        self.raw_data_tours = torch.tensor(tours)

    def make_tsplib_data(self, filename, episode):
        with open(filename) as stream:
            line = next(islice(stream, episode, episode + 1), None)
        if line is None:
            raise ValueError(f'TSPLIB instance {episode} is missing')
        fields = (
            line.strip().replace('[', '').replace(']', '').replace("'", '').split(',')
        )
        coordinates = torch.tensor(
            [float(value) for value in fields[2:]], dtype=torch.float64
        ).reshape(1, -1, 2)
        cost = torch.tensor([float(fields[1])], dtype=torch.float64)
        return coordinates, cost, fields[0].strip()

    def destroy_solution(self, problem, complete_solution):
        (
            self.problems,
            self.solution,
            first_node_index,
            length_of_subpath,
            double_solution,
        ) = self.sampling_subpaths(
            problem, complete_solution, mode=self.env_params['mode'], repair=True
        )
        partial_solution_length = self._get_travel_distance_2(
            self.problems, self.solution, need_optimal=False
        )
        return (
            partial_solution_length,
            first_node_index,
            length_of_subpath,
            double_solution,
        )

    def reset(self, mode):
        self.selected_count = 0
        self.selected_node_list = torch.zeros(
            (self.batch_size, 0), dtype=torch.long, device=self.device
        )
        self.selected_student_list = torch.zeros(
            (self.batch_size, 0), dtype=torch.long, device=self.device
        )
        self.step_state = Step_State(
            data=self.problems,
            first_node=self.first_node,
            current_node=self.current_node,
        )
        self.to_device(self.device)
        reward = None
        done = False
        return (Reset_State(self.problems), reward, done)

    def pre_step(self):
        reward = None
        reward_student = None
        done = False
        return (self.step_state, reward, reward_student, done)

    def step(self, selected, selected_student):
        self.selected_count += 1
        gather_index = selected[:, None, None].expand((len(selected), 1, 2))
        self.current_node = self.problems.gather(index=gather_index, dim=1).squeeze(1)
        if self.selected_count == 1:
            self.first_node = self.current_node
        self.selected_node_list = torch.cat(
            (self.selected_node_list, selected[:, None]), dim=1
        )
        self.selected_student_list = torch.cat(
            (self.selected_student_list, selected_student[:, None]), dim=1
        )
        self.step_state.current_node = self.current_node[:, None, :]
        if self.selected_count == 1:
            self.step_state.first_node = self.step_state.current_node
        done = self.selected_count == self.problems.shape[1]
        if done:
            reward, reward_student = self._get_travel_distance()
        else:
            reward, reward_student = (None, None)
        return (self.step_state, reward, reward_student, done)

    def _get_travel_distance(self):
        if self.test_in_tsplib:
            travel_distances = self.tsplib_cost
            self.problems = (
                self.problems * (self.problem_max_min[0] - self.problem_max_min[1])
                + self.problem_max_min[1]
            )
        else:
            gathering_index = self.solution.unsqueeze(2).expand(
                self.batch_size, self.problems.shape[1], 2
            )
            seq_expanded = self.problems
            ordered_seq = seq_expanded.gather(dim=1, index=gathering_index)
            rolled_seq = ordered_seq.roll(dims=1, shifts=-1)
            segment_lengths = (ordered_seq - rolled_seq) ** 2
            segment_lengths = segment_lengths.sum(2).sqrt()
            travel_distances = segment_lengths.sum(1)
        gathering_index_student = self.selected_student_list.unsqueeze(2).expand(
            -1, self.problems.shape[1], 2
        )
        ordered_seq_student = self.problems.gather(dim=1, index=gathering_index_student)
        rolled_seq_student = ordered_seq_student.roll(dims=1, shifts=-1)
        segment_lengths_student = (ordered_seq_student - rolled_seq_student) ** 2
        segment_lengths_student = segment_lengths_student.sum(2).sqrt()
        travel_distances_student = segment_lengths_student.sum(1)
        return (travel_distances, travel_distances_student)

    def _get_travel_distance_2(self, problems, solution, need_optimal=False):
        if self.test_in_tsplib:
            if need_optimal:
                return (self.tsplib_cost, self.tsplib_name)
            else:
                problems_copy = (
                    problems.clone().detach()
                    * (self.problem_max_min[0] - self.problem_max_min[1])
                    + self.problem_max_min[1]
                )
                gathering_index = solution.unsqueeze(2).expand(
                    problems_copy.shape[0], problems_copy.shape[1], 2
                )
                seq_expanded = problems_copy
                ordered_seq = seq_expanded.gather(dim=1, index=gathering_index)
                rolled_seq = ordered_seq.roll(dims=1, shifts=-1)
                segment_lengths = (ordered_seq - rolled_seq) ** 2
                segment_lengths = segment_lengths.sum(2).sqrt()
                travel_distances = segment_lengths.sum(1)
                return travel_distances
        else:
            gathering_index = solution.unsqueeze(2).expand(
                problems.shape[0], problems.shape[1], 2
            )
            seq_expanded = problems
            ordered_seq = seq_expanded.gather(dim=1, index=gathering_index)
            rolled_seq = ordered_seq.roll(dims=1, shifts=-1)
            segment_lengths = (ordered_seq - rolled_seq) ** 2
            segment_lengths = segment_lengths.sum(2).sqrt()
            travel_distances = segment_lengths.sum(1)
        return travel_distances

    def to_device(self, device):
        for attr, value in self.__dict__.items():
            if torch.is_tensor(value):
                setattr(self, attr, value.to(device))
        self.device = device
