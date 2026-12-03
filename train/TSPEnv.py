"""TSP training transitions and greedy validation data."""

from dataclasses import dataclass
from itertools import islice

import torch


@dataclass
class Reset_State:
    problems: torch.Tensor


@dataclass
class Step_State:
    data: torch.Tensor


class TSPEnv:
    def __init__(self, **env_params):
        self.env_params = env_params
        self.data_path = env_params['data_path']

    def to_device(self, device):
        self.device = device
        for name, value in self.__dict__.items():
            if torch.is_tensor(value):
                setattr(self, name, value.to(device))

    def load_raw_data(self, episodes):
        nodes, tours = [], []
        with open(self.data_path) as stream:
            for line in islice(stream, episodes):
                fields = line.split()
                split = fields.index("output")
                nodes.append(
                    [
                        [float(fields[i]), float(fields[i + 1])]
                        for i in range(0, split, 2)
                    ]
                )
                # Text tours are one-based and repeat the start node at the end.
                tours.append([int(node) - 1 for node in fields[split + 1 : -1]])
        if len(nodes) != episodes:
            raise ValueError(
                f"Expected {episodes} validation instances, got {len(nodes)}"
            )
        self.raw_data_nodes = torch.tensor(nodes, device=self.device)
        self.raw_data_tours = torch.tensor(tours, device=self.device)

    def load_problems_dataloader(self, nodes, tours):
        self.problems = nodes.to(self.device)
        self.solution = tours.to(self.device)
        if torch.randint(low=0, high=100, size=[1])[0] >= 50:
            self.solution = torch.flip(self.solution, dims=[1])
        self.batch_size, self.problem_size = self.problems.shape[:2]

    def load_problems(self, episode, batch_size):
        self.problems = self.raw_data_nodes[episode : episode + batch_size]
        self.solution = self.raw_data_tours[episode : episode + batch_size]
        # Preserve the reference CPU RNG stream, including this unused draw.
        torch.randint(low=0, high=100, size=[1])
        self.batch_size, self.problem_size = self.problems.shape[:2]

    def reset(self, mode):
        self.selected_count = 0
        self.selected_node_list = torch.zeros(
            (self.batch_size, 0), dtype=torch.long, device=self.device
        )
        self.selected_student_list = self.selected_node_list.clone()
        self.step_state = Step_State(self.problems)
        return Reset_State(self.problems), None, False

    def pre_step(self):
        return self.step_state, None, None, False

    def step(self, selected, selected_student):
        self.selected_count += 1
        self.selected_node_list = torch.cat(
            (self.selected_node_list, selected[:, None]), dim=1
        )
        self.selected_student_list = torch.cat(
            (self.selected_student_list, selected_student[:, None]), dim=1
        )
        done = self.selected_count == self.problem_size
        teacher = student = None
        if done:
            teacher = self.travel_distance(self.solution)
            student = self.travel_distance(self.selected_student_list)
        return self.step_state, teacher, student, done

    def travel_distance(self, tour):
        index = tour.unsqueeze(2).expand(self.batch_size, self.problem_size, 2)
        ordered = self.problems.gather(dim=1, index=index)
        segments = (ordered - ordered.roll(dims=1, shifts=-1)) ** 2
        return segments.sum(2).sqrt().sum(1)
