import math
import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
import logging
import random

logger = logging.getLogger(__name__)

POSITION_ENCODING_REL_T5_BIAS = "t5_relative_bias"
POSITION_ENCODING_REL_TRANSFORMER_XL = "transformer_xl_relative_encoding"
POSITION_ENCODING_ROTARY_DEFAULT = "rotary_default"
POSITION_ENCODING_ROTARY_LINEAR = "rotary_linear"
POSITION_ENCODING_ROTARY_DYNAMIC = "rotary_dynamic"
POSITION_ENCODING_ROTARY_YARN = "rotary_yarn"
POSITION_ENCODING_ROTARY_LONGROPE = "rotary_longrope"
POSITION_ENCODING_ROTARY_LLAMA3 = "rotary_llama3"
POSITION_ENCODING_ABS_LEARNED = "abs_learned"
POSITION_ENCODING_ABS_SINUSOID = "abs_sinusoid"
POSITION_ENCODING_ALIBI = "alibi"
POSITION_ENCODING_NONE = "none"
POSITION_ENCODING_FIRE = "fire"
POSITION_ENCODING_COUPLED_REL_BIAS = "coupled_relative_bias"
POSITION_ENCODING_ABACUS = "abacus"

LIST_POSITION_ENCODING_ROTARY = [
    POSITION_ENCODING_ROTARY_DEFAULT,
    POSITION_ENCODING_ROTARY_LINEAR,
    POSITION_ENCODING_ROTARY_DYNAMIC,
    POSITION_ENCODING_ROTARY_YARN,
    POSITION_ENCODING_ROTARY_LONGROPE,
    POSITION_ENCODING_ROTARY_LLAMA3
]

def fixed_pos_embedding(x, seq_dim=1, seq_len=None):
    dim = x.shape[-1]
    if seq_len is None:
        seq_len = x.shape[seq_dim]
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2) / dim))
    sinusoid_inp = (
        torch.einsum("i , j -> i j", torch.arange(seq_len), inv_freq)
        .to(x.device)
        .float()
    )
    return torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)


def rotate_every_two(x):
    """
    Example: [a, b, c, d] -> [-b, a, -d, c]
    """
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    x = torch.stack((-x2, x1), axis=-1)
    return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')


def apply_rotary_pos_emb_old(x, sincos, offset=0):
    sin, cos = map(
        lambda t: t[None, offset : x.shape[1] + offset, None, :].repeat_interleave(
            2, 3
        ),
        sincos,
    )
    # einsum notation for lambda t: repeat(t[offset:x.shape[1]+offset,:], "n d -> () n () (d j)", j=2)
    return (x * cos) + (rotate_every_two(x) * sin)


def apply_rotary_pos_emb_new(x, sincos, offset=0):
    sin, cos = map(
        lambda t: t[:, :, None, :].repeat_interleave(2, 3),
        sincos,
    )
    # einsum notation for lambda t: repeat(t[offset:x.shape[1]+offset,:], "n d -> () n () (d j)", j=2)
    return (x * cos) + (rotate_every_two(x) * sin)


class PositionalEmbedding(nn.Module):
    def __init__(self, demb):
        super().__init__()

        self.demb = demb

        inv_freq = 1 / (10000 ** (torch.arange(0.0, demb, 2.0) / demb))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, pos_seq, bsz=None):
        sinusoid_inp = torch.outer(pos_seq, self.inv_freq)
        pos_emb = torch.cat([sinusoid_inp.sin(), sinusoid_inp.cos()], dim=-1)

        if bsz is not None:
            return pos_emb[None, :, :].expand(bsz, -1, -1)
        else:
            return pos_emb[None, :, :]


class FixedAbsolutePositionalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(16384).type_as(inv_freq)
        sinusoid_inp = torch.einsum("i , j -> i j", t, inv_freq)
        emb = torch.cat((sinusoid_inp.sin(), sinusoid_inp.cos()), dim=-1)
        self.embed = nn.Embedding.from_pretrained(emb, freeze=True)

    def forward(self, position_ids: torch.Tensor):
        return self.embed(position_ids.long())


def rotate_half(x):
    """Brought from `transformers.models.llama`.
    Rotates half the hidden dims of the input.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Brought from `transformers.models.llama`.
    Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class RotaryEmbedding(nn.Module):
    """Brought from `transformers.models.llama.LlamaRotaryEmbedding`."""
    def __init__(
        self,
        rope_type="default",
        config=None,
    ):
        super().__init__()
        self.rope_type = rope_type
        self.max_seq_len_cached = config.n_positions
        self.original_max_seq_len = config.n_positions

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config)

        self.register_buffer("inv_freq", inv_freq, persistent=False)  # (rope_dim,) where rope_dim = int(config.head_dim * config.partial_rotary_factor)
        self.original_inv_freq = self.inv_freq

    def _dynamic_frequency_update(self, position_ids, device):
        """
        dynamic RoPE layers should recompute `inv_freq` in the following situations:
        1 - growing beyond the cached sequence length (allow scaling)
        2 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:  # growth
            inv_freq, self.attention_scaling = self.rope_init_fn(
                self.config, device, seq_len=seq_len
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)  # TODO joao: may break with compilation
            self.max_seq_len_cached = seq_len

        if seq_len < self.original_max_seq_len and self.max_seq_len_cached > self.original_max_seq_len:  # reset
            self.register_buffer("inv_freq", self.original_inv_freq, persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len

    @torch.no_grad()
    def forward(self, hidden_states, position_ids):
        device = position_ids.device
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=device)

        # Core RoPE block
        batchsize = position_ids.shape[-2]
        inv_freq_expanded = self.inv_freq[None, :, None].float().to(device).expand(batchsize, -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(-2, -1)  # outer product
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos, sin
    


class ALiBi(nn.Module):
    """
    Attention with Linear Bias. https://arxiv.org/abs/2108.12409
    The implementation detail is based on the source code of 'DAPE' (Data-Adaptive Positional Encoding).
    """
    def __init__(self, num_heads, scale: int = 1, d_position_id: int = 1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = scale
        self.maxpos_cached = 0
        self.d_position_id = d_position_id

        def get_slopes(n):
            def get_slopes_power_of_2(n):
                start = (2**(-2**-(math.log2(n)-3)))  # 2^(-8/n)
                ratio = start
                return [start*ratio**i*self.scale for i in range(n)]

            if math.log2(n).is_integer():
                return get_slopes_power_of_2(n)                   
            else:                                                 
                closest_power_of_2 = 2**math.floor(math.log2(n)) 
                return get_slopes_power_of_2(closest_power_of_2) + get_slopes(2*closest_power_of_2)[0::2][:n-closest_power_of_2]

        slopes = torch.Tensor(get_slopes(self.num_heads))
        self.register_buffer("slopes", slopes)  # creates `self.slopes`, size: (num_heads, )

    @torch.no_grad()
    def forward(self, hidden_states, position_ids=None):
        """
        Args:
            hidden_states (:obj:`torch.Tensor`): 
                Hidden states of Transformer. The actual values are not used; only for types and sizes.
                The size is `(bs, seq_len, dim)`.
            position_ids (:obj:`torch.Tensor`, *optional*, defaults to be None):
                Position IDs. The size is either `(bs, seq_len)` (if d_position_id==1) or `(bs, seq_len, d_position_id)` (otherwise).
        
        Returns:
            :obj:`torch.Tensor`:
                ALiBi bias of size `(bs or 1, num_heads, 1, seq_len)`.
                Due to translation invariance of softmax, it is enough to compute ALiBi bias sequence (of length `seq_len`)
                for each attention head. Thus, the attension score matrix's i-th row is `q_i @ K.T + slope * [0, 1, 2, ...]`.
                In general, if `position_ids` is not None, the sequence `[0, 1, 2, ...]` can be replaced with `position_ids`.
        """
        seq_len = hidden_states.size(1)
        device = position_ids.device
        maxpos = seq_len if position_ids is None else position_ids.max()+1
        if maxpos > self.maxpos_cached:
            bias_cached = self.slopes[:, None].to(device) * torch.arange(maxpos).to(device)  # (num_heads, maxpos)
            self.register_buffer("bias_cached", bias_cached)  # creates `self.bias_cached`
            self.maxpos_cached = maxpos

        if position_ids is None:
            bias = self.bias_cached[None, :, None, :seq_len]  # (1, num_heads, 1, seq_len)
            return bias - bias.max() # for numerical stability
        else:
            bias = self.bias_cached[:, position_ids].transpose(0,1)
            if position_ids.ndim == 3:  # position_ids: (bs, seq_len, d_position_id) --> bias: (bs, num_heads, seq_len, d_position_id)
                bias = bias.sum(-1)
            bias = bias - bias.max()
            return bias.unsqueeze(2) # (bs, num_heads, 1, seq_len)


class FIRE(nn.Module):
    def __init__(self, num_heads, mlp_hidden, c0=0.1, L0_sqrt=16., eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.mlp_hidden = mlp_hidden
        self.eps = eps

        self.net = nn.Sequential(
            nn.Linear(1, self.mlp_hidden, bias=False),
            nn.ReLU(),
            nn.Linear(self.mlp_hidden, self.mlp_hidden, bias=False),
            nn.ReLU(),
            nn.Linear(self.mlp_hidden, self.num_heads, bias=False)
        )

        self.c = nn.Parameter(torch.tensor(c0))
        self.L_sqrt = nn.Parameter(torch.tensor(L0_sqrt))

        self.cached_matrix = None
        self.cached_seq_len = None

    def forward(self, x: torch.Tensor, q_pos=None, k_pos=None):
        # x : (batch_size, n_heads, query_length, key_length)
        # q_pos : (batch_size, query_length)
        # k_pos : (batch_size, key_length)
        seq_len_q = x.size(-2)
        seq_len_k = x.size(-1)
        
        if self.cached_seq_len != seq_len_k or (q_pos is not None and k_pos is not None):
            if q_pos is None or k_pos is None:
                q_pos = torch.arange(seq_len_q, device=x.device)[None,:]  # i
                k_pos = torch.arange(seq_len_k, device=x.device)[None,:]  # j
            rel_distance = q_pos[:,:,None] - k_pos[:,None,:]  # i-j, (batch_size, query_length, key_length)
            rel_distance.clamp_min_(0)  # max{i-j, 0}
            rel_distance = rel_distance.type_as(x)
            self.cached_seq_len = seq_len_k
            self.cached_matrix = rel_distance
        else:
            rel_distance = self.cached_matrix

        self.L_sqrt = self.L_sqrt.to(x.device)
        rel_distance_max, _ = torch.max(rel_distance, dim=-1) # i, (batch_size, query_length)
        rel_distance_max.clamp_max_(self.L_sqrt.square()) # max{L, i}

        self.c = self.c.to(x.device)
        rel_distance = torch.log(torch.abs(self.c * rel_distance) + 1)  # (batch_size, query_length, key_length)
        rel_distance_max = torch.log(torch.abs(self.c * rel_distance_max) + 1).unsqueeze(-1)  # (batch_size, query_length, 1)
        normalized_distance = rel_distance / (rel_distance_max + self.eps)  # (batch_size, query_length, key_length)
        position_bias = self.net(normalized_distance.unsqueeze(-1)) # (batch_size, query_length, key_length, num_heads)

        return position_bias.permute([0, 3, 1, 2]) # (batch_size, num_heads, query_length, key_length, num_heads)



class Abacus(torch.nn.Module):
    """Abacus Embeddings, learned emebddings resued for each digit"""

    def __init__(self, embedding_dim, max_seq_length=1024, max_k=99, id_0=3):
        super().__init__()
        self.embedding = torch.nn.Embedding(max_seq_length, embedding_dim)
        self.register_buffer("position_ids", torch.arange(max_seq_length).expand((1, -1)))
        self.max_k = max_k # the max_k here by default is 99 as we add it on after istead of generate with it
        self.id_0 = id_0  # token id matching to the digit token '0'

    def helper(self, mask, device):
        mask_shape = mask.shape
        
        # Create a shifted version of the mask to detect changes from 0 to 1
        shifted_mask = torch.cat([torch.zeros((mask_shape[0], 1), device=device, dtype=mask.dtype), mask[:, :-1]], dim=1)
        starts = (shifted_mask != mask) & mask
        
        # Generate IDs for each segment of 1s, processing row-wise
        segment_ids = torch.cumsum(starts, dim=1)
        
        # Generate an index array row-wise
        index = torch.arange(mask.size(1)).repeat(mask.size(0), 1).to(device)
        
        # Reset index at the start of each segment
        reset_index = torch.zeros_like(mask).long()
        second_term = index * starts.long()
        reset_index = reset_index.scatter_add(1, segment_ids, second_term)
        
        # Calculate positions in segment
        positions = index - reset_index.gather(1, segment_ids) + 1
        
        # Ensure only values within 1-segments are non-zero
        result = positions * mask

        return result

    def forward(self, input_ids):
        """This is a batch-first implementation"""
        """
        This is a batch-first implementation
        designed to work with our tokenizers, for a more versatile implementation, look at the abacus.py file
        sort tokenizer: '0': 4, '1': 5, '2': 6, '3': 7, '4': 8, '5': 9, '6': 10, '7': 11, '8': 12, '9': 13

        {'0': 4, '1': 5, '2': 6, '3': 7, '4': 8, '5': 9, '6': 10, '7': 11, '8': 12, '9': 13, 'D': 14, ',': 15, ':': 16, '=': 17, ' ': 18, 'A': 19, 'B': 20, 'C': 21, 'E': 22, 'F': 23, 'G': 24, 'H': 25, 'I': 26, 'J': 27, 'K': 28, 'L': 29, 'M': 30, 'N': 31, 'O': 32, 'P': 33, 'Q': 34, 'R': 35, 'S': 36, 'T': 37, 'U': 38, 'V': 39, 'W': 40, 'X': 41, 'Y': 42, 'Z': 43, 'a': 44, 'b': 45, 'c': 46, 'd': 47, 'e': 48, 'f': 49, 'g': 50, 'h': 51, 'i': 52, 'j': 53, 'k': 54, 'l': 55, 'm': 56, 'n': 57, 'o': 58, 'p': 59, 'q': 60, 'r': 61, 's': 62, 't': 63, 'u': 64, 'v': 65, 'w': 66, 'y': 67, 'z': 68, '!': 69, '@': 70, '£': 71, '#': 72, '$': 73, '%': 74, '^': 75, '&': 76, '*': 77, '(': 78, ')': 79, '~': 80, '?': 81, '.': 82, '<': 83, '>': 84, '{': 85, '}': 86, '[': 87, ']': 88, ';': 89, '/': 90, '|': 91, 'β': 92, 'Γ': 93, 'Δ': 94, 'δ': 95, 'ε': 96, 'ζ': 97, 'η': 98, 'θ': 99, 'κ': 100, 'Λ': 101, 'λ': 102, 'μ': 103, 'Ξ': 104, 'ξ': 105, 'Π': 106, 'π': 107, 'Σ': 108, 'ς': 109, 'τ': 110, 'Φ': 111, 'φ': 112, 'χ': 113, 'Ψ': 114, 'ψ': 115, 'Ω': 116, 'ω': 117, '[PAD]': 0, '[UNK]': 1, '[BOS]': 2, '[EOS]': 3}
        """
        mask = (input_ids >= self.id_0) & (input_ids <= self.id_0 + 9)
        output = self.helper(mask, input_ids.device)
        
        k=0
        if self.training:
            k = random.randint(0, self.max_k)
            output[output>0] += k # as we already have ones in the tensor, the tensor values will be k+1

        return self.embedding(output)