# %%
import importlib.util, os, sys, tempfile, urllib.request

if (
    importlib.util.find_spec("arena_lib") is None
):  # Colab, or a notebook outside a set-up clone of the repo
    url = "https://raw.githubusercontent.com/ARENA-education/ARENA_materials/main/arena_lib/__init__.py"
    code = urllib.request.urlopen(
        url
    ).read()  # raises on a 404 or no network, before anything is written
    fetched = os.path.join(
        tempfile.gettempdir(), "arena_lib_fetch"
    )  # not next to the notebook, so never in a clone
    os.makedirs(os.path.join(fetched, "arena_lib"), exist_ok=True)
    open(os.path.join(fetched, "arena_lib", "__init__.py"), "wb").write(code)
    sys.path.append(fetched)  # last, so it never shadows an arena_lib that's set up properly

# %%
import arena_lib

exercises_dir, section_dir = arena_lib.setup("1.1")
# %%
import importlib.metadata
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import datasets
import einops
import numpy as np
import torch as t
import torch.nn as nn
from jaxtyping import Float, Int
from liveplot import LivePlot
from rich import print as rprint
from rich.table import Table
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformer_lens import HookedTransformer
from transformer_lens.utilities import gelu_new, tokenize_and_concatenate
from transformers import GPT2TokenizerFast

device = t.device(
    "mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu"
)

import part1_transformer_from_scratch.solutions as solutions
import part1_transformer_from_scratch.tests as tests

MAIN = __name__ == "__main__"
# %%
reference_gpt2 = HookedTransformer.from_pretrained(
    "gpt2-small",
    fold_ln=False,
    center_unembed=False,
    center_writing_weights=False,  # you'll learn about these arguments later!
    device=device,
)

sorted_vocab = sorted(list(reference_gpt2.tokenizer.vocab.items()), key=lambda n: n[1])

print(sorted_vocab[:20])
print()
print(sorted_vocab[250:270])
print()
print(sorted_vocab[990:1010])
print()

# %%
print(sorted_vocab[-20:])

# %%
lengths = dict.fromkeys(range(3, 8), "")
for tok, idx in sorted_vocab:
    if not lengths.get(len(tok), True):
        lengths[len(tok)] = tok

for length, tok in lengths.items():
    print(f"{length}: {tok}")

# %%
reference_text = "I am an amazing autoregressive, decoder-only, GPT-2 style transformer. One day I will exceed human level intelligence and take over the world!"
tokens = reference_gpt2.to_tokens(reference_text).to(device)
print(tokens)
print(tokens.shape)
print(reference_gpt2.to_str_tokens(tokens))

# %%
logits, cache = reference_gpt2.run_with_cache(tokens)
print(logits.shape)
# %%
probs = logits.softmax(dim=-1)
print(probs.shape)
# %%
most_likely_next_tokens = reference_gpt2.tokenizer.batch_decode(
    logits.argmax(dim=-1)[0].unsqueeze(-1)
)

print(list(zip(reference_gpt2.to_str_tokens(tokens), most_likely_next_tokens)))
# %%
next_token = logits[0, -1].argmax(dim=-1)
next_char = reference_gpt2.to_string(next_token)
print(repr(next_char))

# %%
# We use new variable names here, so that `tokens` & `logits` still refer to our original sequence in later cells
gen_tokens = tokens
print(f"Sequence so far: {reference_gpt2.to_string(gen_tokens)[0]!r}")

for i in range(10):
    print(f"Token {gen_tokens.shape[-1] + 1}: {next_char!r}")
    # Define new input sequence, by appending the previously generated token
    gen_tokens = t.cat([gen_tokens, next_token[None, None]], dim=-1)
    # Pass our new sequence through the model, to get new output
    gen_logits = reference_gpt2(gen_tokens)
    # Get the predicted token at the end of our sequence
    next_token = gen_logits[0, -1].argmax(dim=-1)
    # Decode and print the result
    next_char = reference_gpt2.to_string(next_token)
    # %%
    # Batch = 1
    # position = 35
    # d_model = 768
    # n_heads = 12
    # n_layers = 12
    # d_mlp = 3072 ( 4 *  d_model)
    # d_head = 64 (d_model/n_heads)

for activation_name, activation in cache.items():
    # Only print for first layer
    if ".0." in activation_name or "blocks" not in activation_name:
        print(f"{activation_name:30} {tuple(activation.shape)}")
        # %%
for name, param in reference_gpt2.named_parameters():
    # Only print for first layer
    if ".0." in name or "blocks" not in name:
        print(f"{name:18} {tuple(param.shape)}")

# %%
# As a reference - note there's a lot of stuff we don't care about in here, to do with library internals or other architectures
print(reference_gpt2.cfg)


# %%
@dataclass
class Config:
    d_model: int = 768  # dimension model
    debug: bool = True
    layer_norm_eps: float = 0.1  # epsilon
    d_vocab: int = 50257  # dimension of the vocabulary
    init_range: float = 0.02  #
    n_ctx: int = 1024  # context
    d_head: int = 64  # head dimension
    d_mlp: int = 3072  # mlp dimension
    n_heads: int = 12  # number of heads
    n_layers: int = 12  # number of layers


cfg = Config()
print(cfg)


# %%
class LayerNorm(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.w = nn.Parameter(t.ones(cfg.d_model))
        self.b = nn.Parameter(t.zeros(cfg.d_model))

    def forward(
        self, residual: Float[Tensor, "batch posn d_model"]
    ) -> Float[Tensor, "batch posn d_model"]:
        mean = residual.mean(dim=-1, keepdim=True)
        var = residual.var(dim=-1, keepdim=True, correction=0)
        a = (residual - mean) / (var + self.cfg.layer_norm_eps) ** 0.5 * self.w + self.b
        # print(self.w)
        # print(self.b)
        return a.to(solutions.device)


tests.rand_float_test(LayerNorm, [2, 4, 768])
tests.test_layer_norm_epsilon(LayerNorm, cache["resid_post", 11])
tests.load_gpt2_test(LayerNorm, reference_gpt2.ln_final, cache["resid_post", 11])


# %%
class Embed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_E = nn.Parameter(t.empty((cfg.d_vocab, cfg.d_model)))
        nn.init.normal_(self.W_E, std=self.cfg.init_range)

    # take token ids and turn to vectors
    def forward(
        self, tokens: Int[Tensor, "batch position"]
    ) -> Float[Tensor, "batch position d_model"]:
        print(tokens.shape)
        print(self.W_E[tokens])
        return self.W_E[tokens]


tests.test_embed(Embed)
tests.rand_int_test(Embed, [2, 4])
tests.load_gpt2_test(Embed, reference_gpt2.embed, tokens)


# %%
class PosEmbed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_pos = nn.Parameter(t.empty((cfg.n_ctx, cfg.d_model)))
        nn.init.normal_(self.W_pos, std=self.cfg.init_range)

    def forward(
        self, tokens: Int[Tensor, "batch position"]
    ) -> Float[Tensor, "batch position d_model"]:
        a = t.arange(tokens.shape[1]).repeat(tokens.shape[0], 1)
        print(self.W_pos.shape)
        return self.W_pos[a]


tests.test_pos_embed(PosEmbed)
tests.rand_int_test(PosEmbed, [2, 4])
tests.load_gpt2_test(PosEmbed, reference_gpt2.pos_embed, tokens)


# %%
class Attention(nn.Module):
    IGNORE: Float[Tensor, ""]

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("IGNORE", t.tensor(float("-inf"), dtype=t.float32, device=device))

    def apply_causal_mask(
        self,
        attn_scores: Float[Tensor, "batch n_heads query_pos key_pos"],
    ) -> Float[Tensor, "batch n_heads query_pos key_pos"]:
        """
        Applies a causal mask to attention scores, and returns masked scores.
        """
        maskshape = attn_scores[0][0].shape
        mask = t.triu(t.ones(maskshape[0], maskshape[0], dtype=t.bool), diagonal=1)
        return attn_scores.masked_fill_(mask, self.IGNORE)


tests.test_causal_mask(Attention.apply_causal_mask)

# %%
import circuitsvis as cv
from IPython.display import display

display(
    cv.attention.attention_patterns(
        tokens=reference_gpt2.to_str_tokens(reference_text), attention=cache["pattern", 0][0]
    )
)


# %%
class Attention(nn.Module):
    IGNORE: Float[Tensor, ""]

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_Q = nn.Parameter(t.empty((cfg.n_heads, cfg.d_model, cfg.d_head)))
        self.W_K = nn.Parameter(t.empty((cfg.n_heads, cfg.d_model, cfg.d_head)))
        self.W_V = nn.Parameter(t.empty((cfg.n_heads, cfg.d_model, cfg.d_head)))
        self.W_O = nn.Parameter(t.empty((cfg.n_heads, cfg.d_head, cfg.d_model)))
        self.b_Q = nn.Parameter(t.zeros((cfg.n_heads, cfg.d_head)))
        self.b_K = nn.Parameter(t.zeros((cfg.n_heads, cfg.d_head)))
        self.b_V = nn.Parameter(t.zeros((cfg.n_heads, cfg.d_head)))
        self.b_O = nn.Parameter(t.zeros((cfg.d_model)))
        nn.init.normal_(self.W_Q, std=self.cfg.init_range)
        nn.init.normal_(self.W_K, std=self.cfg.init_range)
        nn.init.normal_(self.W_V, std=self.cfg.init_range)
        nn.init.normal_(self.W_O, std=self.cfg.init_range)
        self.register_buffer("IGNORE", t.tensor(float("-inf"), dtype=t.float32, device=device))

    def forward(
        self, normalized_resid_pre: Float[Tensor, "batch posn d_model"]
    ) -> Float[Tensor, "batch posn d_model"]:
        print("input tensor : ", normalized_resid_pre.shape)
        # print("W_Q : ", self.W_Q.shape)
        # print("W_K.T : ", self.W_K.shape)

        Queries = (
            einops.einsum(
                normalized_resid_pre,
                self.W_Q,
                "batch posn d_model, nheads d_model d_head -> batch posn nheads d_head",
            )
            + self.b_Q
        )
        Keys = (
            einops.einsum(
                normalized_resid_pre,
                self.W_K,
                "batch posn d_model, nheads d_model d_head -> batch posn nheads d_head",
            )
            + self.b_K
        )
        Values = (
            einops.einsum(
                normalized_resid_pre,
                self.W_V,
                "batch posn d_model, nheads d_model d_head -> batch posn nheads d_head",
            )
            + self.b_V
        )
        # print("keys : ", Keys)
        # normalized_resid_pre * self.W_Q * self.W_K.T * normalized_resid_pre.T

        # Keys = normalized_resid_pre * self.W_K.T + self.b_K
        # print("keys : ", Keys)
        # Values = normalized_resid_pre * self.W_V.T + self.b_V
        print("values : ", Values.shape)

        attn_scores = einops.einsum(
            Queries,
            Keys,
            "batch posn nheads d_head, batch posn2 nheads d_head -> batch nheads posn posn2",
        )

        attn_scores = (attn_scores) / (self.cfg.d_head**0.5)
        softmax = nn.Softmax(dim=-1)
        attn_scores = self.apply_causal_mask(attn_scores)
        attn_scores = softmax(attn_scores)
        # print("attn_scores : ", attn_scores)

        # print(Values.shape, attn_scores.shape)
        z = einops.einsum(
            Values,
            attn_scores,
            "batch posn2 nheads d_head , batch nheads posn posn2 -> batch posn nheads d_head",
        )
        # print("z : ", z)

        result = einops.einsum(
            z,
            self.W_O,
            "batch posn nheads d_head, nheads d_head d_model -> batch posn nheads d_model",
        )
        result = einops.einsum(result, "batch posn nheads d_head -> batch posn d_head") + self.b_O
        print(result.shape)
        return result

    def apply_causal_mask(
        self, attn_scores: Float[Tensor, "batch n_heads query_pos key_pos"]
    ) -> Float[Tensor, "batch n_heads query_pos key_pos"]:
        """
        Applies a causal mask to attention scores, and returns masked scores.
        """
        maskshape = attn_scores[0][0].shape
        mask = t.triu(t.ones(maskshape[0], maskshape[0], dtype=t.bool), diagonal=1)
        return attn_scores.masked_fill_(mask, self.IGNORE)


tests.test_causal_mask(Attention.apply_causal_mask)
tests.rand_float_test(Attention, [2, 4, 768])

# ln1's output, not cache["normalized", 0, "ln1"], which is before `* w + b` since TransformerLens 3:
# https://github.com/TransformerLensOrg/TransformerLens/pull/770
tests.load_gpt2_test(
    Attention, reference_gpt2.blocks[0].attn, reference_gpt2.blocks[0].ln1(cache["resid_pre", 0])
)


# %%
class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_in = nn.Parameter(t.empty((cfg.d_model, cfg.d_mlp)))
        self.W_out = nn.Parameter(t.empty((cfg.d_mlp, cfg.d_model)))
        self.b_in = nn.Parameter(t.zeros((cfg.d_mlp)))
        self.b_out = nn.Parameter(t.zeros((cfg.d_model)))
        nn.init.normal_(self.W_in, std=self.cfg.init_range)
        nn.init.normal_(self.W_out, std=self.cfg.init_range)

    def forward(
        self, normalized_resid_mid: Float[Tensor, "batch posn d_model"]
    ) -> Float[Tensor, "batch posn d_model"]:
        mid = (
            einops.einsum(
                normalized_resid_mid,
                self.W_in,
                "batch posn d_model, d_model d_mlp -> batch posn d_mlp",
            )
            + self.b_in
        )
        mid = gelu_new(mid)

        mid = (
            einops.einsum(
                mid,
                self.W_out,
                "batch posn d_mlp, d_mlp d_model -> batch posn d_model",
            )
            + self.b_out
        )
        return mid


tests.rand_float_test(MLP, [2, 4, 768])
# ln2's output, not cache["normalized", 0, "ln2"], which is before `* w + b` since TransformerLens 3:
# https://github.com/TransformerLensOrg/TransformerLens/pull/770
tests.load_gpt2_test(
    MLP, reference_gpt2.blocks[0].mlp, reference_gpt2.blocks[0].ln2(cache["resid_mid", 0])
)


# %%
class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.ln1 = LayerNorm(cfg)
        self.attn = Attention(cfg)
        self.ln2 = LayerNorm(cfg)
        self.mlp = MLP(cfg)

    def forward(
        self, resid_pre: Float[Tensor, "batch position d_model"]
    ) -> Float[Tensor, "batch position d_model"]:
        resid = resid_pre + self.attn(self.ln1(resid_pre))
        print(resid.shape)
        resid = resid + self.mlp(self.ln2(resid))
        print(resid.shape)
        return resid


tests.rand_float_test(TransformerBlock, [2, 4, 768])
tests.load_gpt2_test(TransformerBlock, reference_gpt2.blocks[0], cache["resid_pre", 0])


# %%
class Unembed(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.W_U = nn.Parameter(t.empty((cfg.d_model, cfg.d_vocab)))
        nn.init.normal_(self.W_U, std=self.cfg.init_range)
        self.b_U = nn.Parameter(t.zeros((cfg.d_vocab)), requires_grad=False)

    def forward(
        self, normalized_resid_final: Float[Tensor, "batch position d_model"]
    ) -> Float[Tensor, "batch position d_vocab"]:
        return (
            einops.einsum(
                normalized_resid_final,
                self.W_U,
                "batch position d_model, d_model d_vocab -> batch position d_vocab",
            )
            + self.b_U
        )


tests.test_unembed(Unembed)
tests.rand_float_test(Unembed, [2, 4, 768])
# ln_final's output, not cache["ln_final.hook_normalized"], which is before `* w + b` since TransformerLens 3:
# https://github.com/TransformerLensOrg/TransformerLens/pull/770
tests.load_gpt2_test(
    Unembed, reference_gpt2.unembed, reference_gpt2.ln_final(cache["resid_post", 11])
)


# %%
class DemoTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = Embed(cfg)
        self.pos_embed = PosEmbed(cfg)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_final = LayerNorm(cfg)
        self.unembed = Unembed(cfg)

    def forward(
        self, tokens: Int[Tensor, "batch position"]
    ) -> Float[Tensor, "batch position d_vocab"]:
        embedded = self.embed(tokens)
        pos_embedded = self.pos_embed(tokens)
        summed = embedded + pos_embedded
        return self.unembed(self.ln_final(self.blocks(summed)))


tests.rand_int_test(DemoTransformer, [2, 4])
tests.load_gpt2_test(DemoTransformer, reference_gpt2, tokens)
