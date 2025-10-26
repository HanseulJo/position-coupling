"""
Source: https://github.com/McGill-NLP/length-generalization/blob/main/src/models/custom_t5_decoder_only.py
"""
import logging
import math
import os
from typing import Optional, Tuple, Dict

import numpy as np
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import PretrainedConfig, T5Config
from transformers.modeling_outputs import (
    CausalLMOutputWithPast,
    BaseModelOutputWithPastAndCrossAttentions,
)
from transformers.models.t5.modeling_t5 import (
    T5Stack,
    T5PreTrainedModel,
    T5LayerNorm,
    T5DenseActDense,
    T5DenseGatedActDense,
    T5Attention,
)
from transformers.generation import GenerationMixin
from transformers.cache_utils import Cache, DynamicCache, EncoderDecoderCache, StaticCache
from transformers.utils import is_torchdynamo_compiling
from tokenizers import Tokenizer

# logger = logging.getLogger()

import multiprocessing as mp
logger = mp.get_logger()

from src.model.modeling.positional_embeddings import *


############# Normalization Layer ##############

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization

    :param d: model size
    :param eps:  epsilon value, default 1e-8
    :param bias: whether use bias term for RMSNorm, disabled by
        default because RMSNorm doesn't enforce re-centering invariance.
    :param elementwise_affine: whether to learn the scaling of the normalized output
    """

    def __init__(self, d: int, eps: float = 1e-6, bias: bool=False, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps

        if elementwise_affine:
            self.weight = torch.nn.Parameter(torch.zeros(d))
        else:
            self.register_buffer("weight", torch.zeros(d))
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(d))
        else:
            self.register_parameter("bias", None)

    def _legacy_forward(self, inputs):
        """This is the same eps clipping as in the original ScaleNorm implementation."""
        return inputs * self.weight / torch.norm(inputs, dim=-1, keepdim=True).clamp(min=1e-8)

    def _norm(self, x):
        """LLama implementation"""
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        """Use w+1 trick, considering weight decay"""
        output = self._norm(x.float()).type_as(x)
        if self.bias is not None:
            return output * (self.weight + 1.) + self.bias
        return output * (self.weight + 1.)


def _get_normalization_layer(name):
    if name == 't5layernorm':
        return T5LayerNorm
    elif name == 'layernorm':
        return nn.LayerNorm
    elif name == 'rmsnorm':
        return RMSNorm
    raise ValueError(f"{name} is not implemented normalization layer."
                     "Useable options: ['layernorm', 't5layernorm', 'rmsnorm'].")

#######################################


class CustomT5Attention(T5Attention):
    def __init__(
        self,
        config: T5Config,
        has_relative_attention_bias=False,
        layer_idx: Optional[int] = None,
    ):
        super(T5Attention, self).__init__()  # nn.Module.__init__()
        self.is_decoder = config.is_decoder
        self.has_relative_attention_bias = has_relative_attention_bias

        self.relative_attention_num_buckets = config.relative_attention_num_buckets
        self.relative_attention_max_distance = config.relative_attention_max_distance
        self.d_model = config.d_model
        self.key_value_proj_dim = config.d_kv
        self.d_head = config.d_kv
        self.n_heads = config.num_heads
        self.dropout = config.dropout_rate
        self.inner_dim = self.n_heads * self.key_value_proj_dim
        self.factor = config.initializer_factor
        self.layer_idx = layer_idx
        if layer_idx is None and self.is_decoder:
            logger.warning_once(
                f"Instantiating a decoder {self.__class__.__name__} without passing `layer_idx` is not recommended and "
                "will to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )
        
        self.tempered_softmax = getattr(config, 'tempered_softmax', False)  # boolean
        if self.tempered_softmax:
            self.tau = torch.nn.Parameter(torch.normal(0., getattr(config, 'tempered_softmax_std', 0.02), (1,)).float())

        # Mesh TensorFlow initialization to avoid scaling before softmax
        self.q = nn.Linear(self.d_model, self.inner_dim, bias=config.use_attention_bias)
        self.k = nn.Linear(self.d_model, self.inner_dim, bias=config.use_attention_bias)
        self.v = nn.Linear(self.d_model, self.inner_dim, bias=config.use_attention_bias)
        self.o = nn.Linear(self.inner_dim, self.d_model, bias=config.use_attention_bias)

        self.position_encoding_type = getattr(
            config, "position_encoding_type", POSITION_ENCODING_REL_T5_BIAS
        )

        if self.position_encoding_type == POSITION_ENCODING_REL_T5_BIAS and self.has_relative_attention_bias:
            self.relative_attention_bias = nn.Embedding(self.relative_attention_num_buckets, self.n_heads)
        
        elif self.position_encoding_type == POSITION_ENCODING_COUPLED_REL_BIAS:
            self.position_dim = getattr(config, 'd_positions', None)
            if self.position_dim is None:
                self.relative_attention_bias = nn.Embedding(self.relative_attention_num_buckets, self.n_heads)
            elif getattr(config, 'share_pe', False):
                self.relative_attention_bias = nn.ModuleList([nn.Embedding(self.relative_attention_num_buckets, self.n_heads)] * self.position_dim)
            else:
                self.relative_attention_bias = nn.ModuleList([nn.Embedding(self.relative_attention_num_buckets, self.n_heads) for _ in range(self.position_dim)])

        elif self.position_encoding_type == POSITION_ENCODING_REL_TRANSFORMER_XL:
            self.r_r_bias = nn.Parameter(torch.FloatTensor(self.n_heads, self.d_head))
            self.r_w_bias = nn.Parameter(torch.FloatTensor(self.n_heads, self.d_head))
            self.r = nn.Linear(self.d_model, self.n_heads * self.d_head, bias=False)
            self.pos_emb = PositionalEmbedding(self.d_model)
            self.clamp_length = 1000

        elif self.position_encoding_type in [
            POSITION_ENCODING_ROTARY_DEFAULT,
            POSITION_ENCODING_ROTARY_LINEAR,
            POSITION_ENCODING_ROTARY_DYNAMIC,
            POSITION_ENCODING_ROTARY_YARN,
            POSITION_ENCODING_ROTARY_LONGROPE,
            POSITION_ENCODING_ROTARY_LLAMA3
        ]:
            rotary_factor = getattr(config, "partial_rotary_factor", getattr(config, 'rotary_factor', 1.0))
            self.rotary_dim = int(self.d_head * rotary_factor)

        elif self.position_encoding_type == POSITION_ENCODING_FIRE:
            self.d_fire = getattr(config, 'd_fire', 32)
            self.fire_model = FIRE(
                num_heads=self.n_heads,
                mlp_hidden=self.d_fire, 
            )

        self.pruned_heads = set()
        self.gradient_checkpointing = False

    def _rel_shift(self, x):
        zero_pad_shape = x.size()[:2] + (x.size(2), 1)
        zero_pad = torch.zeros(zero_pad_shape, device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=3)
        x_padded_shape = x.size()[:2] + (x.size(3) + 1, x.size(2))
        x_padded = x_padded.view(*x_padded_shape)
        x = x_padded[:, :, 1:, :].view_as(x)
        return x

    def forward(
        self,
        hidden_states,
        mask=None,
        position_bias=None,
        past_key_value=None,
        layer_head_mask=None,
        query_length=None,
        use_cache=False,
        output_attentions=False,
        cache_position=None,
    ):
        # Input is (batch_size, seq_length, dim)
        # Mask is (batch_size, key_length) (non-causal) or (batch_size, key_length, key_length)
        batch_size, seq_length = hidden_states.shape[:2]

        def shape(states: torch.Tensor):
            """projection"""
            return states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

        def unshape(states: torch.Tensor):
            """reshape"""
            return (states.transpose(1, 2).contiguous().view(batch_size, -1, self.inner_dim))

        # get states: (batch_size, n_heads, seq_length, dim_per_head)
        query_states = shape(self.q(hidden_states))
        key_states = shape(self.k(hidden_states))
        value_states = shape(self.v(hidden_states))

        # if past_key_value is not None:
        #     is_updated = past_key_value.is_updated.get(self.layer_idx)
        #     curr_past_key_value = past_key_value.self_attention_cache

        # Lengths
        key_length = key_states.shape[-2]
        # cache position is 0-indexed so we add 1 to get the real length of queries (aka with past)
        real_seq_length = query_length if query_length is not None else cache_position[-1] + 1
        
        # Processing states before computing scores: Rotary Position Embeddings
        if self.position_encoding_type in LIST_POSITION_ENCODING_ROTARY:
            # query_states, key_states: (batch_size, n_heads, seq_length, d_head)
            q_rot = query_states[..., :self.rotary_dim]
            q_pass = query_states[..., self.rotary_dim:]
            k_rot = key_states[..., :self.rotary_dim]
            k_pass = key_states[..., self.rotary_dim:]

            cos, sin = position_bias
            q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin, unsqueeze_dim=1)

            query_states = torch.cat([q_rot, q_pass], dim=-1)
            key_states = torch.cat([k_rot, k_pass], dim=-1)

            if past_key_value is not None:
                # TODO: check if this is correct
                key_states = torch.cat([past_key_value[0], key_states], dim=-1)
        
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"cache_position": cache_position}
            if self.position_embedding_type in LIST_POSITION_ENCODING_ROTARY:
                cache_kwargs.update({"sin": sin, "cos": cos})
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # Score Computation
        if self.position_encoding_type == POSITION_ENCODING_REL_TRANSFORMER_XL:
            if position_bias is None:
                pos_seq = torch.arange(
                    real_seq_length - 1,
                    -1,
                    -1.0,
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                if self.clamp_length > 0:
                    pos_seq = pos_seq.clamp_(max=self.clamp_length)
                position_bias = self.pos_emb(pos_seq)
                position_bias = nn.functional.dropout(position_bias, p=self.dropout, training=self.training)
            position_embeds = position_bias  # position embeds: [1, seq_len, d_model]
            r_head_k = self.r(position_embeds)  # [1, seq_len, n_head*d_head]
            r_head_k = r_head_k.view(
                position_embeds.shape[1], self.n_heads, self.d_head
            )  # [seq_len, n_head, d_head]
            rw_head_q = query_states + self.r_w_bias[None, :, None, :]
            AC = torch.einsum("bnqd,bnkd->bnqk", (rw_head_q, key_states))
            rr_head_q = query_states + self.r_r_bias[None, :, None, :]
            BD = torch.einsum("bnid,jnd->bnij", (rr_head_q, r_head_k))
            BD = self._rel_shift(BD)
            scores = AC + BD
        else:
            # Most of the cases:
            # equivalent of torch.einsum("bnqd,bnkd->bnqk", query_states, key_states), compatible with onnx op>9
            scores = torch.matmul(query_states, key_states.transpose(3, 2))   
        
        scores = scores / math.sqrt(self.d_head) 

        attention_output_dict = {}
        attention_output_dict["scores_before"] = scores

        # Post-Processing scores: add Positional Bias (be careful with RoPEs)
        if self.position_encoding_type == POSITION_ENCODING_REL_T5_BIAS:
            if not self.has_relative_attention_bias:
                position_bias = torch.zeros((1, self.n_heads, real_seq_length, key_length), device=scores.device, dtype=scores.dtype)
                if self.gradient_checkpointing and self.training:
                    position_bias.requires_grad = True
            else:
                position_bias = self.compute_bias(real_seq_length, key_length, device=scores.device, cache_position=cache_position)
                position_bias = position_bias[:, :, -seq_length:, :]
            scores += position_bias
        elif self.position_encoding_type == POSITION_ENCODING_ALIBI:
            alibi = position_bias
            alibi = alibi.view(-1, self.n_heads, 1, key_length).expand(-1, -1, query_length, -1)
            scores += alibi
        elif self.position_encoding_type == POSITION_ENCODING_FIRE:
            position_bias = self.fire_model(scores)
            scores += position_bias
        elif self.position_encoding_type == POSITION_ENCODING_COUPLED_REL_BIAS:
            relative_position, attention_mask = position_bias
            true_seq_len_tensor = (attention_mask==1).sum(-1)
            num_buckets = self.relative_attention_num_buckets
            relative_position_bucket = torch.clip(
                relative_position + num_buckets//2,
                torch.tensor(0).to(relative_position.device),
                torch.tensor(num_buckets-1).to(relative_position.device)
            )
            if self.position_dim is None:
                position_bias = self.relative_attention_bias(relative_position_bucket)
            else:
                assert self.position_dim == relative_position_bucket.size(0), f"{self.position_dim} != {relative_position_bucket.size(0)}"
                position_bias = sum(pe(bucket) for bucket, pe in zip(relative_position_bucket, self.relative_attention_bias))
            position_bias = position_bias.permute([0, 3, 1, 2])
            scores += position_bias
        
        # Post processing scores: Add Mask
        if mask is not None:
            causal_mask = mask[:, :, :, :key_length]
            scores += causal_mask
        
        # Tempered Softmax
        if self.tempered_softmax:
            scores[scores != float('-inf')] += scores[scores != float('-inf')] * self.tau * math.log(seq_length)

        attention_output_dict["scores"] = scores

        attn_weights = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)  # (batch_size, n_heads, seq_length, key_length)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)  # (batch_size, n_heads, seq_length, key_length)

        # Mask heads if we want to
        if layer_head_mask is not None:
            attn_weights = attn_weights * layer_head_mask

        attention_output_dict["probs"] = attn_weights

        attn_output = unshape(torch.matmul(attn_weights, value_states))  # (batch_size, seq_length, dim)
        attn_output = self.o(attn_output)

        outputs = (attn_output, past_key_value, position_bias)
        if output_attentions:
            outputs = outputs + (attention_output_dict,)
        return outputs


class CustomT5SimpleAttention(T5Attention):
    def __init__(
        self,
        config: T5Config,
        has_relative_attention_bias=False,
        layer_idx: Optional[int] = None,
    ):
        super(T5Attention, self).__init__()  # nn.Module.__init__()
        self.is_decoder = config.is_decoder
        self.has_relative_attention_bias = has_relative_attention_bias

        self.d_model = config.d_model
        self.key_value_proj_dim = config.d_kv
        self.d_head = config.d_kv
        self.n_heads = config.num_heads
        self.dropout = config.dropout_rate
        self.inner_dim = self.n_heads * self.key_value_proj_dim
        self.factor = config.initializer_factor
        self.layer_idx = layer_idx
        if layer_idx is None and self.is_decoder:
            logger.warning_once(
                f"Instantiating a decoder {self.__class__.__name__} without passing `layer_idx` is not recommended and "
                "will to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        # Mesh TensorFlow initialization to avoid scaling before softmax
        self.q = nn.Linear(self.d_model, self.inner_dim, bias=config.use_attention_bias)
        self.k = nn.Linear(self.d_model, self.inner_dim, bias=config.use_attention_bias)
        self.v = nn.Linear(self.d_model, self.inner_dim, bias=config.use_attention_bias)
        self.o = nn.Linear(self.inner_dim, self.d_model, bias=config.use_attention_bias)

        self.position_encoding_type = getattr(
            config, "position_encoding_type", POSITION_ENCODING_REL_T5_BIAS
        )

        self.pruned_heads = set()
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states,
        mask=None,
        position_bias=None,
        past_key_value=None,
        layer_head_mask=None,
        query_length=None,
        use_cache=False,
        output_attentions=False,
        cache_position=None,
    ):
        # Input is (batch_size, seq_length, dim)
        # Mask is (batch_size, key_length) (non-causal) or (batch_size, key_length, key_length)
        batch_size, seq_length = hidden_states.shape[:2]

        def shape(states: torch.Tensor):
            """projection"""
            return states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

        def unshape(states: torch.Tensor):
            """reshape"""
            return (states.transpose(1, 2).contiguous().view(batch_size, -1, self.inner_dim))

        # get states: (batch_size, n_heads, seq_length, dim_per_head)
        query_states = shape(self.q(hidden_states))
        key_states = shape(self.k(hidden_states))
        value_states = shape(self.v(hidden_states))

        # Lengths
        key_length = key_states.shape[-2]
        # cache position is 0-indexed so we add 1 to get the real length of queries (aka with past)
        real_seq_length = query_length if query_length is not None else cache_position[-1] + 1
        
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # Score Computation
        # equivalent of torch.einsum("bnqd,bnkd->bnqk", query_states, key_states), compatible with onnx op>9
        scores = torch.matmul(query_states, key_states.transpose(3, 2))   
        
        scores = scores / math.sqrt(self.d_head) 

        attention_output_dict = {}
        attention_output_dict["scores_before"] = scores
        
        # Post processing scores: Add Mask
        if mask is not None:
            causal_mask = mask[:, :, :, :key_length]
            scores += causal_mask

        attention_output_dict["scores"] = scores

        attn_weights = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)  # (batch_size, n_heads, seq_length, key_length)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)  # (batch_size, n_heads, seq_length, key_length)

        # Mask heads if we want to
        if layer_head_mask is not None:
            attn_weights = attn_weights * layer_head_mask

        attention_output_dict["probs"] = attn_weights

        attn_output = unshape(torch.matmul(attn_weights, value_states))  # (batch_size, seq_length, dim)
        attn_output = self.o(attn_output)

        outputs = (attn_output, past_key_value, position_bias)
        if output_attentions:
            outputs = outputs + (attention_output_dict,)
        return outputs

    
class CustomT5PyTorchAttention(nn.Module):
    def __init__(
        self,
        config: T5Config,
        has_relative_attention_bias = None,
        layer_idx: Optional[int] = None,
    ):
        super().__init__()
        self.is_decoder = config.is_decoder
        self.d_model = config.d_model
        self.key_value_proj_dim = config.d_kv
        self.d_head = config.d_kv
        self.n_heads = config.num_heads
        self.dropout = config.dropout_rate
        self.inner_dim = self.n_heads * self.key_value_proj_dim
        self.factor = config.initializer_factor
        self.layer_idx = layer_idx

        self.position_encoding_type = getattr(
            config, "position_encoding_type", POSITION_ENCODING_ABS_LEARNED
        )

        self.attn = torch.nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.n_heads,
            dropout=0.0,
            batch_first=True,
            bias=config.use_attention_bias,
            add_bias_kv=config.use_attention_bias,
        )

    def forward(
        self,
        hidden_states,
        mask=None,
        position_bias=None,
        past_key_value=None,
        layer_head_mask=None,
        query_length=None,
        use_cache=False,
        output_attentions=False,
        cache_position=None,
    ):
        attn_output, attention_output_weights = self.attn(
            hidden_states,
            hidden_states,
            hidden_states,
            attn_mask=mask[0,0,:,:],
            need_weights=output_attentions,
            is_causal=True,
        )

        outputs = (attn_output, past_key_value, position_bias)
        if output_attentions:
            outputs = outputs + (attention_output_weights,)
        return outputs


attention_mechanism_dict = {
    "custom": CustomT5Attention,
    "simple": CustomT5SimpleAttention,
    "pytorch": CustomT5PyTorchAttention,
}


class CustomT5LayerSelfAttention(nn.Module):
    def __init__(self, config, has_relative_attention_bias=False, layer_idx: Optional[int] = None):
        super().__init__()  # nn.Module.__init__()
        attention_type = getattr(config, 'attention_type', 'custom')
        if attention_type is None:
            attention_type = 'custom'
        self.SelfAttention = attention_mechanism_dict[attention_type](
            config, has_relative_attention_bias=has_relative_attention_bias, layer_idx=layer_idx
        )
        self.dropout = nn.Dropout(config.dropout_rate)
        norm = _get_normalization_layer(config.normalization_layer)
        self.layer_norm_position = config.layer_norm_position
        if 'pre' in self.layer_norm_position:
            self.layer_norm_1 = norm(config.d_model, eps=config.layer_norm_epsilon)
        if 'post' in self.layer_norm_position:
            self.layer_norm_2 = norm(config.d_model, eps=config.layer_norm_epsilon)
        self.alpha = 1.0 
        if 'deepnorm' in self.layer_norm_position:
            self.alpha = math.pow(2.0 * config.num_layers * config.num_loops, 0.25)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_bias=None,
        layer_head_mask=None,
        past_key_value=None,
        use_cache=False,
        output_attentions=False,
        cache_position=None,
    ):  
        if 'pre' in self.layer_norm_position:
            normed_hidden_states = self.layer_norm_1(hidden_states)
        attention_output = self.SelfAttention(
            normed_hidden_states if 'pre' in self.layer_norm_position else hidden_states,
            mask=attention_mask,
            position_bias=position_bias,
            layer_head_mask=layer_head_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            output_attentions=output_attentions,
            cache_position=cache_position,
        )
        hidden_states = self.alpha * hidden_states + self.dropout(attention_output[0])
        if 'post' in self.layer_norm_position:
            hidden_states = self.layer_norm_2(hidden_states)
        outputs = (hidden_states,) + attention_output[1:]  # add attentions if we output them
        return outputs


class CustomT5LayerFF(nn.Module):
    def __init__(self, config: T5Config):
        super().__init__()
        if config.is_gated_act:
            self.DenseReluDense = T5DenseGatedActDense(config)
        else:
            self.DenseReluDense = T5DenseActDense(config)
        self.dropout = nn.Dropout(config.dropout_rate)
        norm = _get_normalization_layer(config.normalization_layer)
        self.layer_norm_position = config.layer_norm_position
        if 'pre' in self.layer_norm_position:
            self.layer_norm_1 = norm(config.d_model, eps=config.layer_norm_epsilon)
        if 'post' in self.layer_norm_position:
            self.layer_norm_2 = norm(config.d_model, eps=config.layer_norm_epsilon)
        self.alpha = 1.0 
        if 'deepnorm' in self.layer_norm_position:
            self.alpha = math.pow(2.0 * config.num_layers * config.num_loops, 0.25)

    def forward(self, hidden_states):
        if 'pre' in self.layer_norm_position:
            normed_hidden_states = self.layer_norm_1(hidden_states)
        forwarded_states = self.DenseReluDense(
            normed_hidden_states if 'pre' in self.layer_norm_position else hidden_states,
        )
        hidden_states = self.alpha * hidden_states + self.dropout(forwarded_states)
        if 'post' in self.layer_norm_position:
            hidden_states = self.layer_norm_2(hidden_states)
        return hidden_states


class CustomT5Block(nn.Module):
    """
    Single Transformer Layer, consisting of one Attention (sub)layer + one FFNN (sub)layer.
    """
    def __init__(self, config, has_relative_attention_bias=False, layer_idx: Optional[int] = None):
        super().__init__()
        self.layer = nn.ModuleList([
            CustomT5LayerSelfAttention(
                config, 
                has_relative_attention_bias=has_relative_attention_bias, 
                layer_idx=layer_idx
            ),  # 0
            CustomT5LayerFF(config)  # 1
        ])

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_bias=None,
        layer_head_mask=None,
        past_key_value=None,
        use_cache=False,
        output_attentions=False,
        cache_position=None
    ):  
        self_attention_outputs = self.layer[0](
            hidden_states,
            attention_mask=attention_mask,
            position_bias=position_bias,
            layer_head_mask=layer_head_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            output_attentions=output_attentions,
            cache_position=cache_position,
        )
        hidden_states, past_key_value = self_attention_outputs[:2]
        attention_outputs = self_attention_outputs[2:]  # Keep self-attention outputs and relative position weights

        # clamp inf values to enable fp16 training
        if hidden_states.dtype == torch.float16:
            clamp_value = torch.where(
                torch.isinf(hidden_states).any(),
                torch.finfo(hidden_states.dtype).max - 1000,
                torch.finfo(hidden_states.dtype).max,
            )
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        # Apply Feed Forward layer
        hidden_states = self.layer[-1](hidden_states)

        # clamp inf values to enable fp16 training
        if hidden_states.dtype == torch.float16:
            clamp_value = torch.where(
                torch.isinf(hidden_states).any(),
                torch.finfo(hidden_states.dtype).max - 1000,
                torch.finfo(hidden_states.dtype).max,
            )
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        # outputs: hidden_states, past_key_value, (self-attention position bias), (self-attention information dictionary)
        return (hidden_states, past_key_value) + attention_outputs

class CustomT5Stack(nn.Module):
    """
    A single recurrent block of Decoder-Only looped Transformer.
    No weight sharing between modules inside `self.block`.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.is_decoder = config.is_decoder
        self.position_encoding_type = getattr(config, "position_encoding_type", POSITION_ENCODING_NONE)
        self.block = nn.ModuleList(
            [
                CustomT5Block(config, has_relative_attention_bias=bool(i == 0) and self.position_encoding_type in [
                    POSITION_ENCODING_REL_T5_BIAS,
                    POSITION_ENCODING_REL_TRANSFORMER_XL
                ], layer_idx=i)
                for i in range(config.num_layers)
            ]
        )
        self.injection_type = config.injection_type
        if self.injection_type == 'linear':
            self.injector = nn.Linear(config.d_model * 2, config.d_model, bias=False)
        elif self.injection_type == 'ffn':
            self.injector = CustomT5LayerFF(config)
    
    def forward(
        self, 
        hidden_states,
        injected_states,
        attention_mask=None,
        position_bias=None,
        past_key_values=None,
        position_ids=None,
        head_mask=None,
        use_cache=None,
        cache_position=None,
        all_attentions=None,
        all_hidden_states=None,
    ):  
        output_attentions = all_attentions is not None
        
        # Input Injection
        if self.injection_type == "add":
            hidden_states = hidden_states + injected_states
        elif self.injection_type is not None:
            hidden_states = self.injector(
                torch.cat([hidden_states, injected_states], dim=-1)
            )

        for i, (layer_module, layer_head_mask) in enumerate(zip(self.block, head_mask)):
            if all_hidden_states is not None:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_outputs = layer_module(
                hidden_states,
                attention_mask=attention_mask,
                position_bias=position_bias,
                layer_head_mask=layer_head_mask,
                past_key_value=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                cache_position=cache_position,
            )

            # layer_outputs is a tuple with:
            # hidden-states, key-value-states, self-attention position bias, (self-attention related dictionary)
            # We share the position biases between the layers - the first layer store them
            hidden_states, next_decoder_cache, position_bias = layer_outputs[:3]
            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[3],)
                
        return hidden_states, next_decoder_cache, all_hidden_states, all_attentions


class CustomT5Model(T5Stack):
    """ 
    Decoder-Only Transformer with predefined Depth.
    We define `self.layers` as a `CustomT5Stack`
    Also, we define a forward pass with `num_loops` \& `num_loops_without_gradients` parameters.
    """

    def __init__(self, config, embed_tokens=None):
        super(T5Stack, self).__init__(config)  # nn.Module.__init__()

        self.embed_tokens = embed_tokens
        self.is_decoder = config.is_decoder
        self.position_encoding_type = getattr(config, "position_encoding_type", POSITION_ENCODING_NONE)
        
        self.input_norm = None
        if config.normalize_input:
            # normalization layer for input embedding (= tok + pos emb's)
            norm = _get_normalization_layer(config.normalization_layer)
            self.input_norm = norm(config.d_model, eps=config.layer_norm_epsilon)
        
        self.block = torch.compile(
            CustomT5Stack(config),
            disable=not config.compile_local
        )
        self.dropout = nn.Dropout(config.dropout_rate)

        self.position_dim = config.d_positions
        if self.position_encoding_type == POSITION_ENCODING_ABS_LEARNED:
            maxpos = getattr(config, 'n_positions', 2048)
            if self.position_dim is None:
                self.wpe = nn.Embedding(maxpos, config.d_model)
            elif self.position_dim >= 1:  # Support for multi-dimensional position ids
                if getattr(config, 'share_pe', False):
                    self.wpe = nn.ModuleList([nn.Embedding(maxpos, config.d_model)] * self.position_dim)
                else:
                    self.wpe = nn.ModuleList([nn.Embedding(maxpos, config.d_model) for _ in range(self.position_dim)])
            
        elif self.position_encoding_type == POSITION_ENCODING_ABS_SINUSOID:
            self.wpe = FixedAbsolutePositionalEmbedding(config.d_model)

        elif self.position_encoding_type == POSITION_ENCODING_ABACUS:
            self.wpe = Abacus(config.d_model)

        elif self.position_encoding_type in [
            POSITION_ENCODING_ROTARY_DEFAULT,
            POSITION_ENCODING_ROTARY_LINEAR,
            POSITION_ENCODING_ROTARY_DYNAMIC,
            POSITION_ENCODING_ROTARY_YARN,
            POSITION_ENCODING_ROTARY_LONGROPE,
            POSITION_ENCODING_ROTARY_LLAMA3
        ]:
            rope_type = "_".join(self.position_encoding_type.split('_')[1:])
            self.rotary_embedding = RotaryEmbedding(rope_type=rope_type, config=config)
            self.pid_multiplier = getattr(config, 'pid_multiplier', None)

        elif self.position_encoding_type == POSITION_ENCODING_ALIBI:
            self.rotary_embedding = ALiBi(config.num_attention_heads)

        self.injection_type = config.injection_type
        self.injection_initial_type = config.injection_initial_type
        # Initialize weights and apply final processing
        self.post_init()

    def initialize_hidden_state(self, hidden_states):
        """
        When using input injection, initialize hidden_states with this function.
        """
        if self.injection_initial_type:  # just for initial hidden_state. "injected_state" is the original hidden state at first.
            if self.injection_initial_type == "normal":
                hidden_states = torch.randn_like(hidden_states)
            elif self.injection_initial_type == "embed":  # initialized like a BERT embedding
                hidden_states = torch.randn_like(hidden_states).mul(0.02)
            elif self.injection_initial_type == "zero":
                hidden_states = torch.zeros_like(hidden_states)
            elif self.injection_initial_type == "unit":
                hidden_states = torch.randn_like(hidden_states)
                std, mean = torch.std_mean(hidden_states, dim=-1, keepdim=True)
                hidden_states = (hidden_states - mean) / std
        return hidden_states

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        head_mask=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        position_ids=None,
        return_dict=None,
        cache_position=None,
        num_loops=1,
        num_loops_without_gradients=0,
    ):
        if use_cache is None:
            use_cache = self.config.use_cache
        if output_attentions is None:
            output_attentions = self.config.output_attentions
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        if return_dict is None:
            return_dict = self.config.use_return_dict

        # Confirm token embedding matrix
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(f"You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError(f"You have to specify either input_ids or inputs_embeds")
        if inputs_embeds is None:
            assert self.embed_tokens is not None, "You have to initialize the model with valid token embeddings"
            inputs_embeds = self.embed_tokens(input_ids)
        # Now we have `inputs_embeds` (batch of token embedding matrices)!
        
        batch_size, seq_length = input_shape

        # Confirm position ids
        if self.position_encoding_type in [
            POSITION_ENCODING_ABS_LEARNED,
            POSITION_ENCODING_ABS_SINUSOID,
            POSITION_ENCODING_COUPLED_REL_BIAS,
            POSITION_ENCODING_ROTARY_DEFAULT,
            POSITION_ENCODING_ROTARY_LINEAR,
            POSITION_ENCODING_ROTARY_DYNAMIC,
            POSITION_ENCODING_ROTARY_YARN,
            POSITION_ENCODING_ROTARY_LONGROPE,
            POSITION_ENCODING_ROTARY_LLAMA3,
            POSITION_ENCODING_ALIBI
        ]:
            if position_ids is not None and position_ids.dim() <= 2:
                position_ids = position_ids[:, :seq_length]

            if past_key_values is None:
                past_length = 0
            else:
                past_length = past_key_values[0][0].size(-2)

            device = input_ids.device if input_ids is not None else inputs_embeds.device
            if position_ids is None and self.position_encoding_type != POSITION_ENCODING_ALIBI:
                position_ids = torch.arange(
                    past_length,
                    seq_length + past_length,
                    dtype=torch.long,
                    device=device,
                )
                position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        
        # Absolute position embeddings
        if self.position_encoding_type in [
            POSITION_ENCODING_ABS_LEARNED,
            POSITION_ENCODING_ABS_SINUSOID,
        ]:  
            if self.position_dim is None:
                position_embeds = self.wpe(position_ids)
            elif self.position_dim >= 1:
                assert self.position_dim == position_ids.size(0), f"{self.position_dim} != {position_ids.size(0)}"
                position_embeds = sum(pe(pid) for pe, pid in zip(self.wpe, position_ids))
            inputs_embeds += position_embeds
        elif self.position_encoding_type == POSITION_ENCODING_ABACUS:
            position_embeds = self.wpe(input_ids)
            inputs_embeds += position_embeds
        
        ## Input Embedding Normalization
        if self.input_norm is not None:
            inputs_embeds = self.input_norm(inputs_embeds)

        # `position_bias` is a just tensor (or tensors) that is passed to all attention layers
        position_bias = None

        # initialize past_key_values; brought from T5Stack.forward(...)
        return_legacy_cache = False
        return_self_attention_cache = False
        if use_cache or past_key_values is not None:
            if isinstance(past_key_values, Cache) and not isinstance(past_key_values, EncoderDecoderCache):
                return_self_attention_cache = True
                past_key_values = EncoderDecoderCache(past_key_values, DynamicCache())
            elif not isinstance(past_key_values, EncoderDecoderCache):
                return_legacy_cache = True
                logger.warning_once(
                    "Passing a tuple of `past_key_values` is deprecated and will be removed in Transformers v4.48.0. "
                    "You should pass an instance of `EncoderDecoderCache` instead, e.g. "
                    "`past_key_values=EncoderDecoderCache.from_legacy_cache(past_key_values)`."
                )
                past_key_values = EncoderDecoderCache.from_legacy_cache(past_key_values)
            elif past_key_values is None:
                past_key_values = EncoderDecoderCache(DynamicCache(), DynamicCache())
        else:
            # do not pass cache object down the line for encoder stack
            # it messes indexing later in decoder-stack because cache object is modified in-place
            past_key_values = None

        past_key_values_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        if cache_position is None:
            cache_position = torch.arange(past_key_values_length, past_key_values_length + seq_length, device=inputs_embeds.device)

        if attention_mask is None and not is_torchdynamo_compiling():
            # required mask seq length can be calculated via length of past cache
            mask_seq_length = past_key_values_length + seq_length
            attention_mask = torch.ones(batch_size, mask_seq_length, device=inputs_embeds.device)

        causal_mask = self._update_causal_mask(
            attention_mask,
            inputs_embeds,
            cache_position,
            past_key_values.self_attention_cache if past_key_values is not None else None,
            output_attentions,
        )

        # Rotary Position Embeddings
        if self.position_encoding_type in [
            POSITION_ENCODING_ROTARY_DEFAULT,
            POSITION_ENCODING_ROTARY_LINEAR,
            POSITION_ENCODING_ROTARY_DYNAMIC,
            POSITION_ENCODING_ROTARY_YARN,
            POSITION_ENCODING_ROTARY_LONGROPE,
            POSITION_ENCODING_ROTARY_LLAMA3,
            POSITION_ENCODING_ALIBI
        ]:
            if self.training and getattr(self, 'pid_multiplier', None) is not None:
                position_ids *= torch.randint(1, int(self.pid_multiplier)+1, (1,)).item()
            position_bias = self.rotary_embedding(inputs_embeds, position_ids)  # (cos, sin) or tensor(size=(bs or 1, num_heads, 1, seq_len)) (latter: Alibi)
        
        ## Relative PE variant of Position Coupling (Cho et al., 2024) ##
        if self.position_encoding_type == POSITION_ENCODING_COUPLED_REL_BIAS:
            context_position = position_ids.unsqueeze(-1)  # (..., batchsize, seqlen, 1)
            memory_position = position_ids.unsqueeze(-2)   # (..., batchsize, 1, seqlen)
            relative_position = memory_position - context_position
            position_bias = relative_position, attention_mask  # (..., batchsize, seqlen, seqlen)

        # Prepare head mask if needed
        head_mask = self.get_head_mask(head_mask, self.config.num_layers)
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None

        ## Input Injection
        injected_states = None
        hidden_states = self.dropout(inputs_embeds)
        if self.injection_type is not None:
            injected_states = hidden_states.clone()
            hidden_states = self.initialize_hidden_state(hidden_states)
        
        for loop_i in range(num_loops):
            with torch.set_grad_enabled(loop_i >= num_loops_without_gradients):
                recurrent_block_outputs = self.block(
                    hidden_states,
                    injected_states,
                    attention_mask=causal_mask,
                    position_bias=position_bias,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                    head_mask=head_mask,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    all_attentions=all_attentions,
                    all_hidden_states=all_hidden_states,
                )
                # TODO: post-process recurrent_block_outputs!
                # recurrent_block_outputs: hidden_states, next_decoder_cache, all_hidden_states, all_attentions
                hidden_states, next_decoder_cache, all_hidden_states, all_attentions = recurrent_block_outputs
        
        next_cache = next_decoder_cache if use_cache else None
        if return_self_attention_cache:
            next_cache = past_key_values.self_attention_cache
        if return_legacy_cache:
            next_cache = past_key_values.to_legacy_cache()

        if not return_dict:
            return (hidden_states, next_cache, all_hidden_states, all_attentions)
        # if return_dict:
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


class CustomDecoderOnlyT5(T5PreTrainedModel, GenerationMixin):
    """ 
    Decoder-Only Transformer with (possibly) Stochastic Depth.
    Note that `self.decoder` already has a recurrent block;
    Here we define:
      1. pre-TF  : Token Embedding (`shared`).
      2. TF      : `decoder` (`CustomT5Model`) does all. (`decoder.forward()` supports num_loops & num_loops_without_gradient.)
      2. post-TF : `pre_lm_layer` (ffn), `final_layer_norm`, `pre_lm_adapter` (linear), `lm_head`, and losses.
    """

    _keys_to_ignore_on_load_missing = [
        "decoder.embed_tokens.weight",
        "lm_head.weight",
    ]
    _keys_to_ignore_on_load_unexpected = []

    def __init__(
        self,
        config: Optional[PretrainedConfig] = None,
        position_encoding_type: Optional[str] = None,
        tokenizer: Optional[Tokenizer] = None,
        **kwargs,
    ):
        assert config is not None
        config.is_decoder = True
        config.is_encoder_decoder = False
        if position_encoding_type is not None:
            config.position_encoding_type = position_encoding_type

        self.main_input_name = "input_ids"

        super().__init__(config)

        self.model_dim = config.d_model
        self.position_dim = config.d_positions
        self.loss_reduction = config.loss_reduction
        self.max_num_loops = config.num_loops
        self.progressive_alpha = config.progressive_alpha  # progressive training (https://arxiv.org/pdf/2202.05826); set it as 0 to disable
        self.progressive_alpha = min(1., max(0., self.progressive_alpha))
        self.max_backprop = max(getattr(config, 'max_backprop', config.num_loops // 2), 1)

        self.shared = nn.Embedding(config.vocab_size, config.d_model)
        self.decoder = CustomT5Model(config, self.shared)

        # NOTE: I don't know why but Abacus's RecurrentTBPTT put an FFNN before linear readout
        if getattr(config, "pre_lm_layer", None) == 'ffn':
            if config.is_gated_act:
                self.pre_lm_layer = T5DenseGatedActDense(config)
            else:
                self.pre_lm_layer = T5DenseActDense(config)
        else:
            self.pre_lm_layer = None
        
        # NOTE: I don't know why but Abacus's RecurrentTBPTT put a linear adapter right before linear readout
        if getattr(config, "pre_lm_adapter", None) == 'linear':
            self.pre_lm_adapter = nn.Linear(config.d_model, config.d_model, bias=False)  
        else:
            self.pre_lm_adapter = None

        norm_name = getattr(config, "final_norm", config.normalization_layer)
        norm = _get_normalization_layer(norm_name)
        
        self.final_layer_norm = norm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.lm_head = torch.compile(
            nn.Linear(config.d_model, config.vocab_size, bias=False), 
            disable=not config.compile_local
        )

        self.use_labels = config.use_labels

        # Initialize weights and apply final processing
        self.post_init()

        # Model parallel
        self.model_parallel = False
        self.device_map = None

        self.handle_tokenizer(tokenizer)

    def _init_weights(self, module):
        """Initialize the weights"""
        d_model = self.config.d_model
        key_value_proj_dim = self.config.d_kv
        n_heads = self.config.num_heads
        d_ff = self.config.d_ff
        factor = self.config.initializer_factor  # Used for testing weights initialization
        init_scheme = self.config.initialization_scheme
        if 'as-is' in init_scheme:
            return
        if 'deepnorm' in init_scheme and 'straight' in init_scheme:
            factor = math.pow(8.0 * self.config.num_layers * self.config.num_loops, -0.25)

        def _zero_bias(_module):
            if hasattr(_module, 'bias') and _module.bias is not None:
                _module.bias.data.zero_()

        if isinstance(module, (T5LayerNorm, RMSNorm, nn.LayerNorm)):
            module.weight.data.fill_(1.0)
            _zero_bias(module)
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=(d_model ** -0.5) if 'default' in init_scheme else factor)
        elif isinstance(module, T5DenseActDense):
            if 'deepnorm' in init_scheme:
                torch.nn.init.xavier_normal_(module.wi.weight, gain=factor)
                torch.nn.init.xavier_normal_(module.wo.weight, gain=factor)
            elif 'default' in init_scheme:
                module.wi.weight.data.normal_(mean=0.0, std=(d_model ** -0.5))
                module.wo.weight.data.normal_(mean=0.0, std=(d_ff ** -0.5))
            else:
                module.wi.weight.data.normal_(mean=0.0, std=factor)
                module.wo.weight.data.normal_(mean=0.0, std=factor)
            _zero_bias(module.wi)
            _zero_bias(module.wo)
        elif isinstance(module, T5DenseGatedActDense):
            if 'deepnorm' in init_scheme:
                for fc in [module.wi_0, module.wi_1, module.wo]:
                    torch.nn.init.xavier_normal_(fc.weight, gain=factor)
            elif 'default' in init_scheme:
                module.wi_0.weight.data.normal_(mean=0.0, std=(d_model ** -0.5))
                module.wi_1.weight.data.normal_(mean=0.0, std=(d_model ** -0.5))
                module.wo.weight.data.normal_(mean=0.0, std=(d_ff ** -0.5))
            else:
                for fc in [module.wi_0, module.wi_1, module.wo]:
                    fc.weight.data.normal_(mean=0.0, std=factor)
            for fc in [module.wi_0, module.wi_1, module.wo]:
                _zero_bias(fc)
        elif isinstance(module, T5Attention):
            if 'deepnorm' in init_scheme:
                torch.nn.init.xavier_normal_(module.q.weight, gain=1.0)
                torch.nn.init.xavier_normal_(module.k.weight, gain=1.0)
                torch.nn.init.xavier_normal_(module.v.weight, gain=factor)
                torch.nn.init.xavier_normal_(module.o.weight, gain=factor)
            elif 'default' in init_scheme:
                module.q.weight.data.normal_(mean=0.0, std=(1.0 / math.sqrt(d_model)))
                module.k.weight.data.normal_(mean=0.0, std=(1.0 / math.sqrt(d_model)))
                module.v.weight.data.normal_(mean=0.0, std=(1.0 / math.sqrt(d_model)))
                module.o.weight.data.normal_(mean=0.0, std=(1.0 / math.sqrt(n_heads * key_value_proj_dim)))
            else:
                module.q.weight.data.normal_(mean=0.0, std=factor)
                module.k.weight.data.normal_(mean=0.0, std=factor)
                module.v.weight.data.normal_(mean=0.0, std=factor)
                module.o.weight.data.normal_(mean=0.0, std=factor)
            for fc in [module.q, module.k, module.v, module.o]:
                _zero_bias(fc)
        elif isinstance(module, torch.nn.MultiheadAttention):  # be careful with other transformer definitions!
            if module.in_proj_weight is not None:
                h = module.in_proj_weight.shape[1]
                Q, K, V = (
                    module.in_proj_weight.new_empty([h, h]),
                    module.in_proj_weight.new_empty([h, h]),
                    module.in_proj_weight.new_empty([h, h]),
                )
                torch.nn.init.xavier_normal_(Q, gain=1.0)  # as per deepnorm prescription
                torch.nn.init.xavier_normal_(K, gain=1.0)
                torch.nn.init.xavier_normal_(V, gain=factor)
                module.in_proj_weight.data.copy_(torch.cat([Q, K, V], dim=0).contiguous())
            # init outproj:
            if module.out_proj is not None:
                torch.nn.init.xavier_normal_(module.out_proj.weight, gain=factor)
                _zero_bias(module.out_proj)

    def handle_tokenizer(self, tokenizer: Optional[Tokenizer] = None):
        if tokenizer is None:
            return

        self.config.eos_token_id = tokenizer.eos_token_id
        self.config.bos_token_id = self.config.eos_token_id if not hasattr(tokenizer, 'bos_token_id') else tokenizer.bos_token_id
        self.config.pad_token_id = self.config.eos_token_id if not hasattr(tokenizer, 'pad_token_id') else tokenizer.pad_token_id
        self.pad_token_id = self.config.pad_token_id
        self.eq_token_id = tokenizer.token_to_id("=")

    def set_input_embeddings(self, new_embeddings):
        self.shared = new_embeddings

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(self, input_ids, past=None, **kwargs):
        # only last token for inputs_ids if past is defined in kwargs
        if past:
            input_ids = input_ids[:, -1].unsqueeze(-1)

        attention_mask = kwargs.get("attention_mask", None)
        position_ids = kwargs.get("position_ids", None)

        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past:
                position_ids = position_ids[:, -1].unsqueeze(-1)
        elif position_ids is not None:
            if position_ids.ndim == 1:
                position_ids = position_ids[:input_ids.size(-1)]
            elif position_ids.ndim == 2:
                position_ids = position_ids[:, :input_ids.size(-1)]
            elif position_ids.ndim == 3:
                assert self.position_dim == position_ids.shape[0], f"self.position_dim = {self.position_dim} != {position_ids.shape[0]} = position_ids.shape[-1]"
                position_ids = position_ids[..., :input_ids.size(-1)]
        
        return {
            "input_ids": input_ids,
            "past_key_values": past,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }

    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,  # no need for training & non-generative validation
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        loss_reduction=None,
    ):
        if return_dict is None:
            return_dict = self.config.use_return_dict
        if loss_reduction is None:
            loss_reduction = self.loss_reduction

        if not self.training or self.progressive_alpha < 1.:
            loss, lm_logits, transformer_outputs, shift_labels = self.forward_main(
                input_ids=input_ids,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                num_loops=self.max_num_loops,
                num_loops_without_gradients=0,      # no loops without gradients
                loss_reduction=loss_reduction,
            )
        else:
            loss, lm_logits, transformer_outputs = None, None, None
            shift_labels = None

        if self.training:
            if self.progressive_alpha > 0.:
                num_loops_without_grad = int(np.random.randint(0, self.max_num_loops))
                num_loops = 1 + int(np.random.randint(num_loops_without_grad, self.max_num_loops))
                loss_prog, lm_logits_prog, transformer_outputs_prog, shift_labels_prog = self.forward_main(
                    input_ids=input_ids,
                    past_key_values=past_key_values,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    head_mask=head_mask,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    num_loops=num_loops,                                # random number of loops (>=num_loops_without_grad+1)
                    num_loops_without_gradients=num_loops_without_grad,
                    loss_reduction=loss_reduction,
                )
                loss = loss_prog if loss is None else (1-self.progressive_alpha) * loss + self.progressive_alpha * loss_prog
                if lm_logits is None: lm_logits = lm_logits_prog
                if transformer_outputs is None: transformer_outputs = transformer_outputs_prog
                if shift_labels is None: shift_labels = shift_labels_prog
            # if self.throttle:  # Abacus's `crammed_depthreccurent.py`, `ScriptableRecurrentLMBPTT.forward()`.
            Ek = 1 + min(self.max_num_loops / 4, self.max_backprop / 2)
            loss = loss * (Ek / self.max_backprop)

        if not return_dict:
            output = (lm_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )
    
    def forward_main(self, 
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,  # no need for training & non-generative validation
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        num_loops=1,
        num_loops_without_gradients=0,
        loss_reduction=None,
    ): 
        if not self.use_labels and self.eq_token_id is not None:
            # Compute mask
            indices_of_equals = (input_ids == self.eq_token_id).nonzero()[:, 1] # gets the index of equals sign for each tensor in the batch
            max_indices = torch.arange(input_ids.size(1), device=input_ids.device) # tensor for mask
            masks = max_indices.unsqueeze(0) > indices_of_equals.unsqueeze(1)

         
        transformer_outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            position_ids=position_ids,
            head_mask=head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            num_loops=num_loops,
            num_loops_without_gradients=num_loops_without_gradients,
        )
        hidden_states = transformer_outputs[0]

        if self.pre_lm_layer is not None:
            hidden_states = self.pre_lm_layer(hidden_states)

        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)

        if self.pre_lm_adapter is not None:
            hidden_states = self.pre_lm_adapter(hidden_states)

        # Add last layer
        if output_hidden_states:
            if return_dict:
                transformer_outputs.hidden_states += (hidden_states,)
            else:
                transformer_outputs[2] += (hidden_states,)
        
        if self.config.tie_word_embeddings:
            # Rescale output before projecting on vocab
            # See https://github.com/tensorflow/mesh/blob/fa19d69eafc9a482aff0b59ddd96b025c0cb207d/mesh_tensorflow/transformer/transformer.py#L586
            hidden_states = hidden_states * (self.model_dim**-0.5)

        lm_logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None or not self.use_labels:
            # Compute loss in fp32 to match with mesh-tf version
            # https://github.com/EleutherAI/gpt-neo/blob/89ce74164da2fb16179106f54e2269b5da8db333/models/gpt2/gpt2.py#L179
            lm_logits = lm_logits.to(torch.float32)

            # Shift so that tokens < n predict n
            shift_logits = lm_logits[..., :-1, :].contiguous()
            if self.use_labels:
                shift_labels = labels[..., 1:].contiguous()
            else:
                shift_labels = input_ids[..., 1:].contiguous()
                shift_labels = torch.mul(shift_labels, masks[..., 1:])
                shift_labels[shift_labels == 0] = -100 # -100 is the default ignore_index in CrossEntropyLoss
            
            # Flatten the tokens
            loss_fct = CrossEntropyLoss(reduction=loss_reduction)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
            if loss_reduction == 'none':
                # For multiplication task: Give all output samples equal weighting, following Abacus paper 
                # Ref: https://github.com/mcleish7/arithmetic/blob/86022a57d38c0fde46444d62e8dcbebcc0af614c/cramming/architectures/crammed_depthrecurrent.py#L542
                loss = loss.view(shift_logits.shape[0],shift_logits.shape[1])
                loss = torch.mean(loss, dim=1) # what Abacus paper did. In reality, it seems doing nothing because we eventually take the total mean below.
                # loss = torch.sum(loss, dim=1) / torch.sum(loss > 0.0, dim=1).to(loss.dtype) # for nonzero elements only; but Abacus paper didn't do it. Actually, it is error-prone.
                loss = torch.mean(loss)

            lm_logits = lm_logits.to(hidden_states.dtype)
            loss = loss.to(hidden_states.dtype)
        
        return loss, lm_logits, transformer_outputs, shift_labels
    

    def _reorder_cache(self, past_key_values, beam_idx):
        """ Brought from `T5ForConditionalGeneration._reorder_cache(...)`. """
        # if decoder past is not included in output
        # speedy decoding is disabled and no need to reorder
        if past_key_values is None:
            logger.warning("You might want to consider setting `use_cache=True` to speed up decoding")
            return past_key_values

        reordered_decoder_past = ()
        for layer_past_states in past_key_values:
            # get the correct batch idx from layer past batch dim
            # batch dim of `past` is at 2nd position
            reordered_layer_past_states = ()
            for layer_past_state in layer_past_states:
                # need to set correct `past` for each of the four key / value states
                reordered_layer_past_states = reordered_layer_past_states + (
                    layer_past_state.index_select(0, beam_idx.to(layer_past_state.device)),
                )

            if reordered_layer_past_states[0].shape != layer_past_states[0].shape:
                raise ValueError(
                    f"reordered_layer_past_states[0] shape {reordered_layer_past_states[0].shape} and layer_past_states[0] shape {layer_past_states[0].shape} mismatched"
                )
            if len(reordered_layer_past_states) != len(layer_past_states):
                raise ValueError(
                    f"length of reordered_layer_past_states {len(reordered_layer_past_states)} and length of layer_past_states {len(layer_past_states)} mismatched"
                )

            reordered_decoder_past = reordered_decoder_past + (reordered_layer_past_states,)
        return reordered_decoder_past