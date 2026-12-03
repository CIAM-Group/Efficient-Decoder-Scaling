"""Gated decoder; parameter names and initialization order match the reference."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from .ResidualNorm import ResidualNorm


class TSPModel(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        self.mode = model_params["mode"]
        self.decoder = TSP_Decoder(**model_params)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, state, selected_node_list, solution, current_step):
        batch_size_V = state.data.size(0)
        if self.mode == "train":
            probs = self.decoder(state.data, selected_node_list)
            selected_student = probs.argmax(dim=1)
            selected_teacher = solution[:, current_step - 1]
            prob = probs[
                torch.arange(batch_size_V, device=self.device)[:, None],
                selected_teacher[:, None],
            ].reshape(batch_size_V, 1)
        else:
            # Use the full problem size throughout decoding.
            attention_scale = math.log(state.data.size(1)) / math.log(100)
            probs = self.decoder(
                state.data, selected_node_list, attention_scale=attention_scale
            )
            selected_student = probs.argmax(dim=1)
            selected_teacher = selected_student
            prob = 1
        return (selected_teacher, prob, 1, selected_student)


class TSP_Decoder(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params["embedding_dim"]
        encoder_layer_num = self.model_params["decoder_layer_num"]
        self.embedding_first_node = nn.Linear(embedding_dim, embedding_dim, bias=True)
        self.embedding_last_node = nn.Linear(embedding_dim, embedding_dim, bias=True)
        self.layers = nn.ModuleList(
            [DecoderLayer(**model_params) for _ in range(encoder_layer_num)]
        )
        self.Linear_final = nn.Linear(embedding_dim, 1, bias=True)
        self.embedding = nn.Linear(2, embedding_dim, bias=True)

    @property
    def device(self):
        return next(self.parameters()).device

    def _get_new_data(self, data, selected_node_list, prob_size, B_V):
        new_list = torch.arange(prob_size, device=self.device)[None, :].repeat(B_V, 1)
        new_list_len = prob_size - selected_node_list.shape[1]
        index_2 = selected_node_list.type(torch.long)
        index_1 = torch.arange(B_V, dtype=torch.long, device=self.device)[
            :, None
        ].expand(B_V, index_2.shape[1])
        new_list[index_1, index_2] = -2
        unselect_list = new_list[torch.gt(new_list, -1)].view(B_V, new_list_len)
        new_data = data
        emb_dim = data.shape[-1]
        new_data_len = new_list_len
        index_2_ = unselect_list.repeat_interleave(repeats=emb_dim, dim=1)
        index_1_ = torch.arange(B_V, dtype=torch.long, device=self.device)[
            :, None
        ].expand(B_V, index_2_.shape[1])
        index_3_ = torch.arange(emb_dim, device=self.device)[None, :].repeat(
            repeats=(B_V, new_data_len)
        )
        new_data_ = new_data[index_1_, index_2_, index_3_].view(
            B_V, new_data_len, emb_dim
        )
        emb_data = self.embedding(new_data_)
        return emb_data

    def _get_encoding(self, encoded_nodes, node_index_to_pick):
        batch_size = node_index_to_pick.size(0)
        pomo_size = node_index_to_pick.size(1)
        embedding_dim = encoded_nodes.size(2)
        gathering_index = node_index_to_pick[:, :, None].expand(
            batch_size, pomo_size, embedding_dim
        )
        picked_nodes = encoded_nodes.gather(dim=1, index=gathering_index)
        return picked_nodes

    def forward(self, data, selected_node_list, *, attention_scale=None):
        batch_size_V = data.shape[0]
        problem_size = data.shape[1]
        new_data = data
        left_encoded_node = self._get_new_data(
            new_data, selected_node_list, problem_size, batch_size_V
        )
        first_and_last_node = self._get_encoding(
            new_data, selected_node_list[:, [0, -1]]
        )
        embedded_first_node_ = first_and_last_node[:, 0]
        embedded_last_node_ = first_and_last_node[:, 1]
        embedded_first_node_ = self.embedding_first_node(
            self.embedding(embedded_first_node_)
        )
        embedded_last_node_ = self.embedding_last_node(
            self.embedding(embedded_last_node_)
        )
        out = torch.cat(
            (
                embedded_first_node_.unsqueeze(1),
                left_encoded_node,
                embedded_last_node_.unsqueeze(1),
            ),
            dim=1,
        )
        for layer in self.layers:
            out = layer(out, attention_scale=attention_scale)
        out = self.Linear_final(out).squeeze(-1)
        out[:, [0, -1]] = out[:, [0, -1]] + float("-inf")
        props = F.softmax(out, dim=-1)
        props = props[:, 1:-1]
        index_small = torch.le(props, 1e-05)
        props_clone = props.clone()
        props_clone[index_small] = props_clone[index_small] + torch.tensor(
            1e-07, dtype=props_clone[index_small].dtype, device=self.device
        )
        props = props_clone
        new_props = torch.zeros(batch_size_V, problem_size, device=self.device)
        index_1_ = torch.arange(batch_size_V, dtype=torch.long, device=self.device)[
            :, None
        ].expand(batch_size_V, selected_node_list.shape[1])
        index_2_ = selected_node_list.type(torch.long)
        new_props[index_1_, index_2_] = -2
        index = torch.gt(new_props, -1).view(batch_size_V, -1)
        new_props[index] = props.ravel()
        return new_props


class DecoderLayer(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params["embedding_dim"]
        head_num = self.model_params["head_num"]
        qkv_dim = self.model_params["qkv_dim"]
        dropout = self.model_params["dropout"]
        batchnorm = self.model_params["batchnorm"]
        self.rezero_norm = self.model_params["rezero_norm"]
        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.g_proj = nn.Linear(embedding_dim, embedding_dim, bias=True)
        self.feedForward = Feed_Forward_Module(**model_params)
        if self.rezero_norm:
            self.res_norm1 = ResidualNorm(embedding_dim, dropout, batchnorm)
            self.res_norm2 = ResidualNorm(embedding_dim, dropout, batchnorm)

    def forward(self, input1, *, attention_scale=None):
        head_num = self.model_params["head_num"]
        gate_values = torch.sigmoid(self.g_proj(input1))
        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)
        out_concat = multi_head_attention(q, k, v, attention_scale=attention_scale)
        gated_out_concat = out_concat * gate_values
        multi_head_out = self.multi_head_combine(gated_out_concat)
        if self.rezero_norm:
            out1 = self.res_norm1(input1, multi_head_out)
            out2 = self.feedForward(out1)
            out3 = self.res_norm2(out1, out2)
        else:
            out1 = input1 + multi_head_out
            out2 = self.feedForward(out1)
            out3 = out1 + out2
        return out3


def reshape_by_heads(qkv, head_num):
    batch_s = qkv.size(0)
    n = qkv.size(1)
    q_reshaped = qkv.reshape(batch_s, n, head_num, -1)
    q_transposed = q_reshaped.transpose(1, 2)
    return q_transposed


def multi_head_attention(q, k, v, *, attention_scale=None):
    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(3)
    score = torch.matmul(q, k.transpose(2, 3))
    if attention_scale is not None:
        score = score * attention_scale
    score_scaled = score / torch.sqrt(
        torch.tensor(key_dim, dtype=torch.float, device=q.device)
    )
    weights = nn.Softmax(dim=3)(score_scaled)
    out = torch.matmul(weights, v)
    out_transposed = out.transpose(1, 2)
    out_concat = out_transposed.reshape(batch_s, n, head_num * key_dim)
    return out_concat


class Feed_Forward_Module(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params["embedding_dim"]
        ff_hidden_dim = model_params["ff_hidden_dim"]
        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(self, input1):
        return self.W2(F.relu(self.W1(input1)))
