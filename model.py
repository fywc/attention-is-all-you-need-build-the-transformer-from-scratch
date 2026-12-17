"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    # TODO: build a token-to-id dict with specials first, then corpus tokens in first-seen order.
    vocab = {}

    for token in specials:
        vocab.setdefault(token, len(vocab))

    for sentence in sentences:
        for token in sentence.split():
            vocab.setdefault(token, len(vocab))

    return vocab

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    # TODO: build the inverse id-to-token dictionary from token_to_id
    return {token_id: token for token, token_id in token_to_id.items()}

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    # TODO: convert whitespace tokens of `sentence` to ids via `token_to_id`, using `unk_token`'s id for OOV
    res = [token_to_id[token] if token in token_to_id else token_to_id[unk_token]
        for token in sentence.split()]
    return res

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    # TODO: map each id in ids to its token string via id_to_token and return the list
    res = [id_to_token[id] for id in ids]
    return res

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    # TODO: return a list of length exactly max_len, padding with pad_id or truncating.
    res = list(ids[:max_len])
    return res + [pad_id] * (max_len - len(ids))

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    # TODO: stack padded id sequences into a (B, L) torch.long tensor
    res = torch.tensor(padded_sequences, dtype=torch.long)
    return res

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    # TODO: rescale embeddings by sqrt(d_model) as in the original Transformer paper
    sqrt_d = math.sqrt(d_model)
    res = embeddings * sqrt_d
    return res

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    i = torch.arange(d_model // 2, dtype=torch.float32)
    return torch.exp(i * (-2.0 * math.log(10000.0) / d_model))

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    # TODO: build a column vector of position indices from 0 to max_len-1
    return torch.arange(max_len, dtype=torch.float32).unsqueeze(1)

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""
    # TODO: write sin(position * div_term) into the even-indexed columns of pe and return it
    pe[:, ::2] = torch.sin(position * div_term)
    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    # TODO: fill the odd-indexed columns of pe with cos(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    # TODO: build the (max_len, d_model) sinusoidal positional encoding matrix
    position = build_position_index_column(max_len)
    div_term = compute_positional_div_term(d_model)

    sin_div_term = div_term
    if d_model % 2:
        last_freq = 10000.0 ** (-(d_model - 1) / d_model)
        sin_div_term = torch.cat((div_term, div_term.new_tensor([last_freq])))

    pe = torch.empty((max_len, d_model), dtype=torch.float32)
    fill_even_indices_with_sin(pe, position, sin_div_term)
    fill_odd_indices_with_cos(pe, position, div_term)
    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # TODO: add the first L rows of positional_encoding to embedded_batch and return the sum.
    seq_len = embedded_batch.size(1)
    return embedded_batch + positional_encoding[:seq_len]

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    # TODO: build a boolean mask marking non-pad positions, shaped for broadcasting against attention scores
    return (token_ids != pad_id)[:, None, None, :]

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    # TODO: build a lower-triangular boolean causal mask of shape (1, 1, seq_len, seq_len)
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool).tril()
    return mask[None, None, :, :]

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # TODO: combine a (B,1,1,L) padding mask with a (1,1,L,L) causal mask into (B,1,L,L).
    res = padding_mask & causal_mask
    return res

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    # TODO: matmul query with the transpose of key over the last two axes
    return query @ key.transpose(-2, -1)

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    # TODO: divide raw attention scores by sqrt(d_k) to stabilize softmax inputs
    return scores / math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    # TODO: replace blocked positions of scores with negative infinity
    return scores.masked_fill(~mask, float('-inf'))

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    # TODO: softmax over the last axis, zeroing rows that are entirely -inf
    fully_masked = torch.isneginf(masked_scores).all(dim=-1, keepdim=True)
    safe_scores = masked_scores.masked_fill(fully_masked, 0.0)
    weights = torch.softmax(safe_scores, dim=-1)
    return weights.masked_fill(fully_masked, 0.0)

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    # TODO: combine attention weights (..., Lq, Lk) with value (..., Lk, d_v)
    return attention_weights @ value

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""
    # TODO: chain raw scores, scale by sqrt(d_k), optionally mask, softmax, then mix values
    scores = compute_raw_attention_scores(query, key)
    d_k = key.size(-1)
    scores = scale_attention_scores(scores, d_k)
    if mask is not None:
        scores = mask_attention_scores_with_neg_inf(scores, mask)
    attention_weights = softmax_attention_weights(scores)
    context = apply_attention_weights_to_values(attention_weights, value)
    return context, attention_weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    # TODO: reshape (B, L, d_model) into (B, L, num_heads, d_model // num_heads)
    B, L, d_model = tensor.shape
    return tensor.reshape((B, L, num_heads, d_model // num_heads))

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    # TODO: rearrange (B, L, num_heads, d_k) into (B, num_heads, L, d_k).
    return split_tensor.transpose(1, 2)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    # TODO: merge the head axis back into the feature axis to reconstruct d_model
    return multi_head_tensor.transpose(1,2).flatten(start_dim=-2)

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    # TODO: return x @ weight^T + bias (bias may be None) with shape (..., out_features)
    projected = x @ weight.transpose(-2, -1)
    return projected if bias is None else projected + bias

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear layers
    query = apply_linear_projection(x, w_q, b_q)
    key = apply_linear_projection(x, w_k, b_k)
    value = apply_linear_projection(x, w_v, b_v)
    return query, key, value

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    split_q = split_last_dim_into_heads(q, num_heads)
    split_k = split_last_dim_into_heads(k, num_heads)
    split_v = split_last_dim_into_heads(v, num_heads)
    q_h = transpose_heads_before_sequence(split_q)
    k_h = transpose_heads_before_sequence(split_k)
    v_h = transpose_heads_before_sequence(split_v)
    return q_h, k_h, v_h

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    # TODO: run scaled dot-product attention over per-head Q, K, V and return (context, weights)
    return scaled_dot_product_attention(q_h, k_h, v_h, mask)

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.
    x = merge_heads_back_to_model_dim(context)
    return apply_linear_projection(x, w_o, b_o)

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # TODO: project Q/K/V, split into heads, run scaled dot-product attention, merge heads, output projection.
    q = apply_linear_projection(query, w_q, None)
    k = apply_linear_projection(key, w_k, None)
    v = apply_linear_projection(value, w_v, None)

    q_heads, k_heads, v_heads = split_qkv_into_heads(q, k, v, num_heads)
    context, _ = scaled_dot_product_attention(q_heads, k_heads, v_heads, mask=mask)

    return merge_heads_and_project_output(context, w_o, None)

# Step 32 - apply_ffn_first_linear_and_relu
def apply_ffn_first_linear_and_relu(x, w1, b1):
    # TODO: project x by w1, add b1, then apply a ReLU activation.
    res = x @ w1 + b1
    return res.relu()

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    # TODO: project hidden (..., d_ff) back to (..., d_model) via w2 and b2.
    return hidden @ w2 + b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    # TODO: compose the two FFN linears with a ReLU in between, returning shape (B, T, d_model).
    tmp = apply_ffn_first_linear_and_relu(x, w1, b1)
    return apply_ffn_second_linear(tmp, w2, b2)

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    # TODO: return (mean, variance) reduced over the last dim with shape (..., 1)
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True, unbiased=False)
    return mean, variance

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    # TODO: standardize x along the last axis then apply gamma and beta affine transform
    mean, variance = compute_layer_norm_mean_and_variance(x)
    normalized = (x - mean) / (variance + eps).sqrt()
    return normalized * gamma + beta

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    # TODO: combine the residual with the sublayer output and layer-normalize the result.
    return normalize_and_scale_with_gamma_beta(residual_input + sublayer_output, gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    # TODO: multiply x by the boolean keep_mask and rescale by 1/keep_prob.
    return (x * keep_mask) / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    attention_output = assemble_multi_head_attention_forward(
        x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask
    )
    return apply_residual_add_and_norm(x, attention_output, gamma, beta)

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on x and wrap it with residual add-and-norm.
    sublayer_output = position_wise_feed_forward_network(x, w1, b1, w2, b2)
    return apply_residual_add_and_norm(x, sublayer_output, gamma, beta)

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    # TODO: chain the self-attention sublayer and the feed-forward sublayer using layer_params.
    attention_output = encoder_layer_self_attention_sublayer(
        x,
        layer_params["w_q"],
        layer_params["w_k"],
        layer_params["w_v"],
        layer_params["w_o"],
        layer_params["attn_gamma"],
        layer_params["attn_beta"],
        num_heads,
        src_mask,
    )

    return encoder_layer_feed_forward_sublayer(
        attention_output,
        layer_params["w1"],
        layer_params["b1"],
        layer_params["w2"],
        layer_params["b2"],
        layer_params["ffn_gamma"],
        layer_params["ffn_beta"],
    )

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    # TODO: sequentially apply each encoder layer to the running hidden state and return the final tensor.
    for i in range(0,len(encoder_layer_params_list)):
        x = assemble_encoder_layer(x, encoder_layer_params_list[i], num_heads, src_mask)
    return x

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    # TODO: run masked multi-head self-attention on y and wrap with residual add-and-norm.
    tmp = assemble_multi_head_attention_forward(y, y, y, w_q, w_k, w_v, w_o, num_heads, tgt_mask)
    return apply_residual_add_and_norm(y, tmp, gamma, beta)

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head cross-attention (Q from y, K/V from encoder_output) and wrap with add-and-norm
    if src_mask is not None and src_mask.ndim == 2:
        src_mask = src_mask[:, None, None, :]
    attention_output = assemble_multi_head_attention_forward(
        y, encoder_output, encoder_output,
        w_q, w_k, w_v, w_o, num_heads, mask=src_mask,
    )
    return apply_residual_add_and_norm(y, attention_output, gamma, beta)

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on y and wrap it with residual add-and-norm
    tmp = position_wise_feed_forward_network(y, w1, b1, w2, b2)
    return apply_residual_add_and_norm(y, tmp, gamma, beta)

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN.

    layer_params keys (all torch tensors):
      masked self-attention : w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta
      cross-attention       : w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta
      feed-forward          : w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    # TODO: chain the three decoder sublayers using params from layer_params.
    p = layer_params

    y = decoder_layer_masked_self_attention_sublayer(
        y, p["w_q_self"], p["w_k_self"], p["w_v_self"], p["w_o_self"],
        p["self_gamma"], p["self_beta"], num_heads, tgt_mask,
    )
    y = decoder_layer_cross_attention_sublayer(
        y, encoder_output, p["w_q_cross"], p["w_k_cross"], p["w_v_cross"],
        p["w_o_cross"], p["cross_gamma"], p["cross_beta"], num_heads, src_mask,
    )
    return decoder_layer_feed_forward_sublayer(
        y, p["w1"], p["b1"], p["w2"], p["b2"], p["ffn_gamma"], p["ffn_beta"],
    )

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    # TODO: sequentially apply each decoder layer to the running target hidden state.
    for decoder_layer_params in decoder_layer_params_list:
        y = assemble_decoder_layer(y, encoder_output, decoder_layer_params, num_heads, src_mask, tgt_mask)
    return y

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    # TODO: project decoder hidden states (B, T, D) to vocabulary logits (B, T, V).
    return apply_linear_projection(decoder_output, output_projection_weight, output_projection_bias)

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    # TODO: return an output projection weight tied to the token embedding matrix
    return token_embedding_weight.transpose(0, 1)

# Step 50 - apply_log_softmax_over_vocab
def apply_log_softmax_over_vocab(logits):
    # TODO: Convert decoder logits (B, T, V) into log probabilities over the vocabulary axis.
    return logits.log_softmax(dim=-1)

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    # model_params keys: src_embedding, tgt_embedding, encoder_layers, decoder_layers, output_projection
    # TODO: embed src with src_embedding and tgt with tgt_embedding, add PE, build masks,
    #       run encoder/decoder, project to log probs.
    src_weight = model_params["src_embedding"]
    tgt_weight = model_params["tgt_embedding"]
    d_model = src_weight.size(-1)
    src_len, tgt_len = src_ids.size(1), tgt_ids.size(1)

    src = scale_embeddings_by_sqrt_d_model(src_weight[src_ids], d_model)
    tgt = scale_embeddings_by_sqrt_d_model(tgt_weight[tgt_ids], d_model)

    pe = build_sinusoidal_positional_encoding(max(src_len, tgt_len), d_model)
    src = add_positional_encoding_to_embeddings(src, pe.to(src))
    tgt = add_positional_encoding_to_embeddings(tgt, pe.to(tgt))

    src_mask = build_padding_mask(src_ids, pad_id)
    tgt_padding_mask = build_padding_mask(tgt_ids, pad_id)
    causal_mask = build_causal_mask(tgt_len).to(device=tgt_ids.device)
    tgt_mask = combine_padding_and_causal_masks(tgt_padding_mask, causal_mask)

    encoder_output = stack_encoder_layers(
        src, model_params["encoder_layers"], num_heads, src_mask
    )
    decoder_output = stack_decoder_layers(
        tgt, encoder_output, model_params["decoder_layers"], num_heads, src_mask, tgt_mask
    )

    logits = apply_final_output_projection(decoder_output, model_params["output_projection"])
    return apply_log_softmax_over_vocab(logits)

# Step 52 - init_encoder_layer_parameters
import torch
import math

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    """Return a dict of leaf tensors with requires_grad=True for one encoder layer."""
    # TODO: allocate w_q, w_k, w_v, w_o, w1, b1, w2, b2, attn_gamma, attn_beta, ffn_gamma, ffn_beta.
    
    def weight(fan_in, fan_out):
        w = torch.randn(fan_in, fan_out, dtype=torch.float32)
        return (w / math.sqrt(fan_in)).requires_grad_()

    return {
        "w_q": weight(d_model, d_model),
        "w_k": weight(d_model, d_model),
        "w_v": weight(d_model, d_model),
        "w_o": weight(d_model, d_model),
        "w1": weight(d_model, d_ff),
        "b1": torch.zeros(d_ff, dtype=torch.float32, requires_grad=True),
        "w2": weight(d_ff, d_model),
        "b2": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),
        "attn_gamma": torch.ones(d_model, dtype=torch.float32, requires_grad=True),
        "attn_beta": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),
        "ffn_gamma": torch.ones(d_model, dtype=torch.float32, requires_grad=True),
        "ffn_beta": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),
    }

# Step 53 - init_decoder_layer_parameters
import torch

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    # TODO: return a dict of requires_grad tensors for one decoder layer
    def weight(fan_in, fan_out):
        w = torch.randn(fan_in, fan_out, dtype=torch.float32)
        return (w / math.sqrt(fan_in)).requires_grad_()

    params = {
        f"w_{projection}_{attention}": weight(d_model, d_model)
        for attention in ("self", "cross")
        for projection in ("q", "k", "v", "o")
    }

    options = {"dtype": torch.float32, "requires_grad": True}
    params.update({
        "w1": weight(d_model, d_ff),
        "b1": torch.zeros(d_ff, **options),
        "w2": weight(d_ff, d_model),
        "b2": torch.zeros(d_model, **options),
    })

    for prefix in ("self", "cross", "ffn"):
        params[f"{prefix}_gamma"] = torch.ones(d_model, **options)
        params[f"{prefix}_beta"] = torch.zeros(d_model, **options)

    return params

# Step 54 - init_embedding_and_projection_parameters
import torch

def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    """Allocate src/tgt embeddings and output projection (optionally tied)."""
    # TODO: allocate three (vocab_size, d_model) tensors with requires_grad=True
    def new_weight():
        weight = torch.randn(vocab_size, d_model, dtype=torch.float32)
        return (weight).requires_grad_()

    src_embedding = new_weight()
    tgt_embedding = new_weight()
    output_projection = tgt_embedding if tie_weights else new_weight()

    return {
        "src_embedding": src_embedding,
        "tgt_embedding": tgt_embedding,
        "output_projection": output_projection,
    }

# Step 55 - collect_model_parameters_into_list
import torch

def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    # TODO: walk the encoder, decoder, and embedding dicts and return a flat deduped list of tensors

    parameters = []
    seen = set()

    for layer_params in (*encoder_layer_params, *decoder_layer_params, embedding_params):
        for tensor in layer_params.values():
            tensor_id = id(tensor)
            if tensor_id not in seen:
                seen.add(tensor_id)
                parameters.append(tensor)

    return parameters

# Step 56 - shift_targets_right_with_start_token
def shift_targets_right_with_start_token(target_ids, start_token_id):
    # TODO: prepend start_token_id and drop the last column so output shape matches target_ids
    start_column = target_ids.new_full((target_ids.size(0), 1), start_token_id)
    return torch.cat((start_column, target_ids[:, :-1]), dim=1)

# Step 57 - compute_noam_learning_rate
def compute_noam_learning_rate(step, d_model, warmup_steps):
    # TODO: return the Noam warmup learning rate for the given step.
    warmup = step * warmup_steps ** -1.5
    decay = step ** -0.5
    return float(d_model ** -0.5 * min(warmup, decay))

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    # TODO: return a float tensor of `shape` filled with epsilon / (vocab_size - 2).
    return torch.full(shape, epsilon / (vocab_size - 2), dtype=torch.float32)

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    """Place confidence mass at gold-token positions of a smoothed target distribution."""
    # TODO: write the confidence value at each gold token id along the vocab axis
    gold_indices = gold_token_ids.unsqueeze(-1)
    return smoothed_distribution.scatter(-1, gold_indices, confidence)

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    # TODO: zero the pad column and the rows where the gold token equals pad_id
    result = smoothed_distribution.clone()
    result[..., pad_id] = 0.0
    result[gold_token_ids == pad_id] = 0.0
    return result

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    """Return the summed KL loss over all (batch, time, vocab) entries."""
    # TODO: combine log_probabilities with the smoothed target distribution into a scalar loss
    contributes = smoothed_distribution > 0
    target_probs = smoothed_distribution[contributes]
    model_log_probs = log_probabilities[contributes]

    return (target_probs * (-model_log_probs)).sum()

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    # TODO: divide total_loss by the count of non-pad tokens in gold_token_ids
    non_pad_count = (gold_token_ids != pad_id).sum()
    return total_loss / non_pad_count.clamp_min(1)

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    # TODO: argmax over vocab, compare to gold, average over non-pad positions only
    predicted_ids = log_probabilities.argmax(dim=-1)
    non_pad = gold_token_ids != pad_id
    correct = (predicted_ids == gold_token_ids) & non_pad

    return correct.sum().float() / non_pad.sum().clamp_min(1)

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    """Allocate Adam m, v zero buffers and a step counter t=0."""
    # TODO: allocate zero buffers for first and second moments, plus step counter
    return {
        "m": [torch.zeros_like(p, requires_grad=False) for p in parameter_list],
        "v": [torch.zeros_like(p, requires_grad=False) for p in parameter_list],
        "t": 0,
    }

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    """Return m_t = beta1 * m_prev + (1 - beta1) * grad."""
    # TODO: apply the Adam first-moment EMA update and return the new tensor
    return beta1 * m_prev + (1.0 - beta1) * grad

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    """Return v_t = beta2 * v_prev + (1 - beta2) * grad ** 2."""
    # TODO: apply Adam's EMA update for the second moment of the gradient
    return beta2 * v_prev + (1 - beta2) * grad ** 2

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    """Return bias-corrected (m_hat, v_hat) for Adam at the given step."""
    # TODO: divide each moment by (1 - beta**step) using its respective beta
    m_hat = m_t / (1.0 - beta1 ** step)
    v_hat = v_t / (1.0 - beta2 ** step)
    return m_hat, v_hat

# Step 68 - compute_adam_parameter_update
import torch

def compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon):
    """Return delta = learning_rate * m_hat / (sqrt(v_hat) + epsilon); the caller subtracts it."""
    # TODO: compute the Adam step from the bias-corrected moments without tracking gradients
    return  learning_rate * m_hat / ((v_hat ** 0.5) + epsilon)

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9):
    # TODO: increment t, then for each param with a grad update m, v, bias-correct, and subtract delta in place.
    optimizer_state["t"] += 1
    step = optimizer_state["t"]

    with torch.no_grad():
        for i, param in enumerate(parameter_list):
            grad = param.grad
            if grad is None:
                continue

            m_t = update_adam_first_moment(optimizer_state["m"][i], grad, beta1)
            v_t = update_adam_second_moment(optimizer_state["v"][i], grad, beta2)
            optimizer_state["m"][i] = m_t
            optimizer_state["v"][i] = v_t

            m_hat, v_hat = apply_adam_bias_correction(m_t, v_t, beta1, beta2, step)
            delta = compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon)
            param.sub_(delta)

    return optimizer_state

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    """Clear the .grad of every parameter tensor before the next backward pass."""
    # TODO: clear the accumulated gradient on every parameter tensor in the list
    for param in parameter_list:
        param.grad = None

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    """One teacher-forced forward pass -> label-smoothed KL loss averaged over non-pad tokens.

    model_params (read only; the same dict run_transformer_forward takes):
      src_embedding, tgt_embedding, output_projection, encoder_layers, decoder_layers
    config keys:
      pad_id, start_id, vocab_size, smoothing, num_heads
    """
    # TODO: shift targets right, run the forward pass, build smoothed targets, and average the KL loss over non-pad tokens.
    pad_id = config["pad_id"]
    smoothing = config["smoothing"]

    decoder_input = shift_targets_right_with_start_token(tgt_batch, config["start_id"])
    log_probs = run_transformer_forward(
        src_batch, decoder_input, model_params, config["num_heads"], pad_id
    )

    target_dist = build_uniform_smoothing_distribution(
        log_probs.shape, config["vocab_size"], smoothing
    ).to(device=log_probs.device)
    target_dist = set_confidence_on_gold_tokens(
        target_dist, tgt_batch, 1.0 - smoothing
    )
    target_dist = zero_pad_column_and_pad_token_rows(target_dist, tgt_batch, pad_id)

    total_loss = compute_label_smoothed_kl_loss(log_probs, target_dist)
    return average_loss_over_non_pad_tokens(total_loss, tgt_batch, pad_id)

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, optimizer_state, step_number, config):
    """Run one training iteration: zero grads, forward, backward, Noam LR, Adam step.

    Returns the scalar loss value for the step as a Python float.
    """
    # TODO: zero grads, compute loss, backward, look up Noam LR, apply Adam step
    zero_all_parameter_gradients(parameter_list)

    loss = compute_batch_training_loss(src_batch, tgt_batch, model_params, config)
    loss.backward()

    learning_rate = compute_noam_learning_rate(
        step_number, config["d_model"], config["warmup_steps"]
    )
    adam_kwargs = {
        key: config[key]
        for key in ("beta1", "beta2", "epsilon")
        if key in config
    }
    apply_adam_step_to_all_parameters(
        parameter_list, optimizer_state, learning_rate, **adam_kwargs
    )

    return float(loss.item())

# Step 73 - run_training_loop_for_steps
def run_training_loop_for_steps(batches, parameter_list, model_params, optimizer_state, num_steps, config):
    """Run num_steps training iterations, cycling through batches, and return per-step losses."""
    # TODO: iterate for num_steps steps, calling run_training_step_with_backprop each time
    num_batches = len(batches)
    losses = []
    for step_number in range(1, num_steps + 1):
        src_batch, tgt_batch = batches[(step_number - 1) % num_batches]
        loss = run_training_step_with_backprop(
            src_batch, tgt_batch, parameter_list, model_params,
            optimizer_state, step_number, config,
        )
        losses.append(loss)

    return losses

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    """Greedy: return argmax token id per batch row.

    final_step_logits: FloatTensor of shape (batch, vocab_size)
    returns: LongTensor of shape (batch,)
    """
    # TODO: pick the next greedy token id by taking the argmax over the vocab axis
    return final_step_logits.argmax(dim=-1)

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    # TODO: return the Google NMT length penalty for the given sequence_length and alpha.
    return float(((5 + sequence_length) / 6) ** alpha)

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    # TODO: add each beam's running log-prob to its row of next-token log probs.
    return beam_scores.unsqueeze(-1) + next_token_log_probs

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    # TODO: pick the top k (beam_index, token_id, score) triples from candidate_scores
    vocab_size = candidate_scores.size(-1)
    scores, flat_indices = candidate_scores.flatten().topk(k, largest=True, sorted=True)

    return {
        "beam_indices": flat_indices // vocab_size,
        "token_ids": flat_indices % vocab_size,
        "scores": scores,
    }

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    # TODO: gather parent beam rows and append the new token ids as the last column
    parents = beam_sequences.index_select(0, beam_indices)
    return torch.cat((parents, token_ids.unsqueeze(-1)), dim=-1)

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    # TODO: return updated boolean finished flags for each beam given the new token ids
    return finished_flags | (token_ids == end_token_id)

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    # TODO: return the finished beam with the highest length-penalized score
    scored_beams = (
        (sequence, float(raw_score) / compute_length_penalty(len(sequence), alpha))
        for sequence, raw_score in zip(finished_sequences, finished_scores)
    )
    sequence, score = max(scored_beams, key=lambda beam: beam[1])
    return {"sequence": sequence, "score": score}

