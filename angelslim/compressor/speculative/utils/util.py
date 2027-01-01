import json
import os
import random
from collections import deque
from collections.abc import Mapping
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import torch
from safetensors import safe_open
from transformers.generation.logits_process import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
except ImportError:
    hf_hub_download = None
    EntryNotFoundError = None
    LocalEntryNotFoundError = None

DEFAULT_EMBED_WEIGHT_KEY = "model.embed_tokens.weight"
_VLM_EMBED_WEIGHT_FALLBACK_KEYS = (
    DEFAULT_EMBED_WEIGHT_KEY,
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
)
_TIED_LM_HEAD_WEIGHT_KEY = "lm_head.weight"
_MISSING_FILE_EXCEPTIONS: Tuple[type, ...] = tuple(
    exc
    for exc in (FileNotFoundError, EntryNotFoundError, LocalEntryNotFoundError)
    if exc is not None
)


class MomentumScorePredictor:
    def __init__(self, window_size=10):
        if window_size < 2:
            raise ValueError("Window size must be at least 2")
        self.scores = deque(maxlen=window_size)
        self.delta_window_size = window_size - 1
        self.deltas = deque(maxlen=self.delta_window_size)
        self.last_score = None

    def add_score(self, score):
        self.scores.append(score)
        if len(self.scores) > 1:
            delta = score - self.scores[-2]
            self.deltas.append(delta)
        self.last_score = score

    def predict_next_score(self):
        if len(self.deltas) < self.delta_window_size:
            return None
        average_delta = sum(self.deltas) / len(self.deltas)
        return self.last_score + average_delta


class EWMAScorePredictor:
    def __init__(self, alpha=0.2, initial_score=None):
        if not 0 < alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")
        self.alpha = alpha
        self.ewma = initial_score

    def add_score(self, score):
        if self.ewma is None:
            self.ewma = score
        else:
            self.ewma = self.alpha * score + (1 - self.alpha) * self.ewma

    def predict_next_score(self):
        return self.ewma


class MeanScorePredictor:
    def __init__(self, window_size=100):
        self.scores = deque(maxlen=window_size)

    def add_score(self, score):
        self.scores.append(score)

    def predict_next_score(self):
        if len(self.scores) == 0:
            return None
        return sum(self.scores) / len(self.scores)

    def clear_before(self):
        if len(self.scores) == 0:
            return
        score = self.scores[-1]
        self.scores.clear()
        self.scores.append(score)


def prepare_logits_processor(
    temperature: float = 0.0,
    repetition_penalty: float = 0.0,
    top_p: float = 0.0,
    top_k: int = 0,
) -> LogitsProcessorList:
    processor_list = LogitsProcessorList()
    if temperature > 1e-5:
        if temperature >= 1e-5 and temperature != 1.0:
            processor_list.append(TemperatureLogitsWarper(temperature))
        if repetition_penalty > 1.0:
            processor_list.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))
        if 1e-8 <= top_p < 1.0:
            processor_list.append(TopPLogitsWarper(top_p))
        if top_k > 0:
            processor_list.append(TopKLogitsWarper(top_k))
    return processor_list


def initialize_tree(input_ids, inputs_embeds, model, past_key_values, logits_processor):
    outputs, orig, hidden_states = model(
        input_ids, inputs_embeds, past_key_values=past_key_values, output_orig=True
    )

    if logits_processor is not None:
        logits = orig[:, -1]
        logits = logits_processor(None, logits)
        probabilities = torch.nn.functional.softmax(logits, dim=1)
        token = torch.multinomial(probabilities, 1)
    else:
        token = torch.argmax(orig[:, -1])
        token = token[None, None]
    input_ids = torch.cat((input_ids, token.to(input_ids.device)), dim=1)
    # add embedding
    add_inputs_embeds = None
    if inputs_embeds is not None:
        add_inputs_embeds = torch.cat(
            [inputs_embeds, model.eagle_layer.embed_tokens(token)], dim=1
        )

    # Clone the output hidden states
    eagle_device = next(model.eagle_layer.parameters()).device
    if outputs["hidden_states"][0].device != eagle_device:
        outputs["hidden_states"] = [x.to(eagle_device) for x in outputs["hidden_states"]]
    hidden_states = torch.cat(outputs["hidden_states"], dim=-1)
    draft_tokens, retrieve_indices, tree_mask, tree_position_ids, _ = (
        model.eagle_layer.topK_genrate(
            hidden_states, input_ids, add_inputs_embeds, logits_processor
        )
    )
    return (
        draft_tokens,
        retrieve_indices,
        tree_mask,
        tree_position_ids,
        orig,
        hidden_states,
        token,
    )


def reset_tree_mode(
    model,
):
    model.base_model.model.tree_mask = None
    model.base_model.model.tree_mode = None


def tree_decoding(
    model,
    tree_candidates,
    past_key_values,
    tree_position_ids,
    input_ids,
    retrieve_indices,
):
    position_ids = tree_position_ids + input_ids.shape[1]
    if position_ids is not None and position_ids.dim() == 1:
        position_ids = position_ids.unsqueeze(0)
    outputs, tree_logits, hidden_state = model(
        input_ids=tree_candidates,
        output_orig=True,
        past_key_values=past_key_values,
        position_ids=position_ids,
    )

    eagle_device = next(model.eagle_layer.parameters()).device
    if outputs["hidden_states"][0].device != eagle_device:
        outputs["hidden_states"] = [x.to(eagle_device) for x in outputs["hidden_states"]]
    hidden_state = torch.cat(outputs["hidden_states"], dim=-1)

    logits = tree_logits[0, retrieve_indices]
    return logits, hidden_state, outputs


def evaluate_posterior(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    logits_processor,
):
    """
    Evaluate the posterior probabilities of the candidates based on the provided
    logits and choose the best candidate.

    Depending on the temperature value, the function either uses greedy decoding or
    evaluates posterior probabilities to select the best candidate.

    Args:
    - logits (torch.Tensor):
        Predicted logits of shape (batch_size, sequence_length, vocab_size).
    - candidates (torch.Tensor): Candidate token sequences.
    - temperature (float):
        Softmax temperature for probability scaling. A value of 0 indicates
        greedy decoding.
    - posterior_threshold (float): Threshold for posterior probability.
    - posterior_alpha (float): Scaling factor for the threshold.

    Returns:
    - best_candidate (torch.Tensor): Index of the chosen best candidate.
    - accept_length (int): Length of the accepted candidate sequence.
    - sample_token (torch.Tensor): Target model recover token of the best candidate.
    """
    # Greedy decoding based on temperature value
    if logits_processor is None:
        # Find the tokens that match the maximum logits for each position
        # in the sequence
        posterior_mask = (
            candidates[:, 1:].to(logits.device) == torch.argmax(logits[:, :-1], dim=-1)
        ).int()
        candidates_accept_length = (torch.cumprod(posterior_mask, dim=1)).sum(dim=1)
        accept_length = candidates_accept_length.max()
        # Choose the best candidate
        if accept_length == 0:
            # Default to the first candidate if none are accepted
            best_candidate = torch.tensor(0, dtype=torch.long, device=candidates.device)
        else:
            best_candidate = torch.argmax(candidates_accept_length).to(torch.long)
        sample_p = logits[best_candidate, accept_length]
        sample_token = torch.argmax(sample_p)
        sample_token = sample_token[None, None]
        return best_candidate, accept_length, sample_token

    else:
        accept_length = 1
        accept_cand = candidates[0][:1]
        best_candidate = 0
        for i in range(1, candidates.shape[1]):
            if i != accept_length:
                break
            adjustflag = False
            is_eq = (candidates[:, :accept_length] == accept_cand).all(dim=1)
            fi = torch.nonzero(is_eq, as_tuple=True)[0][0]
            gt_logits = logits[fi, i - 1][None]
            gt_logits = logits_processor(None, gt_logits)[0]
            gtp = torch.softmax(gt_logits, dim=0)
            candidates_set = []
            for j in range(candidates.shape[0]):
                if is_eq[j]:
                    x = candidates[j, i]
                    xi = x.item()
                    if xi in candidates_set or xi == -1:
                        continue
                    candidates_set.append(xi)
                    r = random.random()
                    px = gtp[xi]
                    qx = 1.0
                    acp = px / qx
                    if r <= acp:
                        accept_cand = torch.cat((accept_cand, x[None]), dim=0)
                        accept_length += 1
                        best_candidate = j
                        break
                    else:
                        gtp[xi] = 0
                        gtp = gtp / gtp.sum()
                        adjustflag = True
        if adjustflag and accept_length != candidates.shape[1]:
            sample_p = gtp
        else:
            gt_logits = logits[best_candidate, accept_length - 1][None]
            gt_logits = logits_processor(None, gt_logits)[0]
            sample_p = torch.softmax(gt_logits, dim=0)
        sample_token = torch.multinomial(sample_p, 1)
        sample_token = sample_token[None]
        return torch.tensor(best_candidate), accept_length - 1, sample_token


@torch.no_grad()
def update_inference_inputs(
    input_ids,
    inputs_embeds,
    candidates,
    best_candidate,
    accept_length,
    retrieve_indices,
    logits_processor,
    new_token,
    past_key_values_data_list,
    current_length_data,
    model,
    hidden_state_new,
    sample_token,
):
    if inputs_embeds is not None:
        assert input_ids.shape[1] == inputs_embeds.shape[1]
    prev_input_len = input_ids.shape[1]
    # Map the best candidate indices to the original indices in the sequence
    select_indices = retrieve_indices[best_candidate, : accept_length + 1] + prev_input_len
    # Append the tokens from the best candidate to the input sequence
    input_ids = torch.cat(
        [
            input_ids,
            candidates[None, best_candidate, : accept_length + 1].to(input_ids.device),
        ],
        dim=-1,
    )

    # add embedding
    if inputs_embeds is not None:
        add_inputs_embeds = model.eagle_layer.embed_tokens.weight[
            candidates[None, best_candidate, : accept_length + 1].squeeze(0).tolist()
        ].unsqueeze(0)
        inputs_embeds = torch.cat([inputs_embeds, add_inputs_embeds], dim=1)
    # Update the past key values based on the selected tokens
    # Source tensor that contains relevant past information based
    # on the selected candidate
    for past_key_values_data in past_key_values_data_list:
        tgt = past_key_values_data[..., select_indices.to(past_key_values_data.device), :]
        # Destination tensor where the relevant past information will be stored
        dst = past_key_values_data[..., prev_input_len : prev_input_len + tgt.shape[-2], :]
        # Copy relevant past information from the source to the destination
        dst.copy_(tgt, non_blocking=True)

    # Update the current length tensor (currently only support batch size is 1)
    current_length_data.fill_(prev_input_len + tgt.shape[-2])

    retrieve_hidden_state_new = hidden_state_new[:, retrieve_indices]
    accept_hidden_state_new = retrieve_hidden_state_new[:, best_candidate, : accept_length + 1]

    # add embedding
    tmp_inputs_embeds = None
    if inputs_embeds is not None:
        add_inputs_embeds = model.eagle_layer.embed_tokens.weight[
            sample_token.squeeze(0).tolist()
        ].unsqueeze(0)
        tmp_inputs_embeds = torch.cat([inputs_embeds, add_inputs_embeds], dim=1)

    draft_tokens, retrieve_indices, tree_mask, tree_position_ids, early_stop_signal = (
        model.eagle_layer.topK_genrate(
            accept_hidden_state_new,
            input_ids=torch.cat((input_ids, sample_token.to(input_ids.device)), dim=1),
            inputs_embeds=tmp_inputs_embeds,
            logits_processor=logits_processor,
        )
    )

    new_token += accept_length + 1

    return (
        input_ids,
        inputs_embeds,
        draft_tokens,
        retrieve_indices,
        tree_mask,
        tree_position_ids,
        new_token,
        early_stop_signal,
    )


@torch.no_grad()
def padding(tensor, left=True):
    zeropadding = torch.zeros_like(tensor[:, -1:, ...])
    if left:
        tensor = torch.cat((zeropadding, tensor[:, :-1, ...]), dim=1)
    else:
        tensor = torch.cat((tensor[:, 1:, ...], zeropadding), dim=1)
    return tensor


def _is_local_path_like(model_name_or_path: Union[str, os.PathLike]) -> bool:
    if isinstance(model_name_or_path, os.PathLike):
        return True
    path_str = str(model_name_or_path)
    if not path_str or not path_str.strip() or any(ch.isspace() for ch in path_str):
        return True
    if len(path_str) >= 2 and path_str[0].isalpha() and path_str[1] == ":":
        return True
    if os.path.isabs(path_str) or os.path.splitdrive(path_str)[0]:
        return True
    if path_str.startswith((".", "~")):
        return True
    if "\\" in path_str or path_str.endswith("/") or path_str.count("/") > 1:
        return True
    return False


def _resolve_model_source(
    model_name_or_path: Union[str, os.PathLike],
) -> Tuple[str, bool]:
    if model_name_or_path is None:
        raise ValueError("model_name_or_path must not be None.")
    path_str = os.fspath(model_name_or_path)
    expanded = os.path.expanduser(path_str)
    if os.path.isdir(expanded):
        return expanded, True
    if os.path.exists(expanded):
        raise FileNotFoundError(
            f"Expected a model directory, got non-directory path: {model_name_or_path!r}."
        )
    if _is_local_path_like(model_name_or_path):
        raise FileNotFoundError(f"Local model directory not found: {model_name_or_path!r}.")
    return path_str, False


def _resolve_checkpoint_file(source: str, filename: str, is_local_dir: bool) -> str:
    if is_local_dir:
        candidate = os.path.join(source, filename)
        if not os.path.isfile(candidate):
            raise FileNotFoundError(f"Checkpoint file not found: {candidate}")
        return candidate
    if hf_hub_download is None:
        raise ImportError(
            "huggingface_hub is required to download checkpoints from HuggingFace Hub."
        )
    return hf_hub_download(repo_id=source, filename=filename)


def _has_tied_word_embeddings(source: str, is_local_dir: bool) -> bool:
    try:
        config_path = _resolve_checkpoint_file(source, "config.json", is_local_dir)
    except _MISSING_FILE_EXCEPTIONS:
        return False
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        return False
    if config.get("tie_word_embeddings") is True:
        return True
    text_config = config.get("text_config")
    return isinstance(text_config, dict) and text_config.get("tie_word_embeddings") is True


def _select_embed_weight_key(
    available_keys: Iterable[str],
    embed_weight_key: str,
    source: str,
    is_local_dir: bool,
    context_label: str,
) -> str:
    key_set = set(available_keys)
    if embed_weight_key != DEFAULT_EMBED_WEIGHT_KEY:
        if embed_weight_key in key_set:
            return embed_weight_key
        raise KeyError(f"Embedding weight key {embed_weight_key!r} not found in {context_label}.")

    for candidate_key in _VLM_EMBED_WEIGHT_FALLBACK_KEYS:
        if candidate_key in key_set:
            return candidate_key

    if _TIED_LM_HEAD_WEIGHT_KEY in key_set and _has_tied_word_embeddings(source, is_local_dir):
        return _TIED_LM_HEAD_WEIGHT_KEY

    raise KeyError(
        f"Embedding weight key {embed_weight_key!r} (and VLM fallbacks) "
        f"not found in {context_label}."
    )


def _load_index_weight_map(index_path: str) -> Dict[str, str]:
    with open(index_path, "r", encoding="utf-8") as f:
        index_json = json.load(f)
    if not isinstance(index_json, dict):
        raise ValueError(f"Expected JSON object in index file {index_path}.")
    if "weight_map" not in index_json:
        raise KeyError(f"Missing 'weight_map' in index file {index_path}.")
    weight_map = index_json["weight_map"]
    if not isinstance(weight_map, dict):
        raise ValueError(f"Expected 'weight_map' to be a JSON object in {index_path}.")
    return weight_map


def _validate_expected_shape(
    expected_shape: Optional[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    if expected_shape is None:
        return None
    normalized = tuple(expected_shape)
    if len(normalized) != 2:
        raise ValueError(f"expected_shape must be 2D, got {normalized}.")
    return normalized


def _validate_embed_shape(
    shape: Tuple[int, ...],
    key: str,
    expected_shape: Optional[Tuple[int, int]],
) -> None:
    if len(shape) != 2:
        raise ValueError(f"Expected 2D embedding weight for key {key!r}, got shape {shape}.")
    if expected_shape is not None and shape != expected_shape:
        raise ValueError(
            f"Embedding weight shape mismatch for key {key!r}: "
            f"got {shape}, expected {expected_shape}."
        )


def _read_slice_from_safetensors_handle(
    handle: Any,
    key: str,
    expected_shape: Optional[Tuple[int, int]],
) -> torch.Tensor:
    tensor_slice = handle.get_slice(key)
    shape = tuple(tensor_slice.get_shape())
    _validate_embed_shape(shape, key, expected_shape)
    return tensor_slice[:, : shape[1]].float()


def _read_safetensors_embed_tensor(
    safetensors_path: str,
    key: str,
    expected_shape: Optional[Tuple[int, int]],
) -> torch.Tensor:
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        if key not in f.keys():
            raise KeyError(f"Embedding weight key {key!r} not found in {safetensors_path}.")
        return _read_slice_from_safetensors_handle(f, key, expected_shape)


def _extract_pytorch_embed_tensor(
    weights: object,
    key: str,
    expected_shape: Optional[Tuple[int, int]],
    context_label: str,
) -> torch.Tensor:
    if not isinstance(weights, Mapping):
        raise ValueError(
            f"Expected a state dict mapping in {context_label}, got {type(weights).__name__}."
        )
    if key not in weights:
        raise KeyError(f"Embedding weight key {key!r} not found in {context_label}.")
    tensor = weights[key]
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"Expected torch.Tensor for key {key!r} in {context_label}, "
            f"got {type(tensor).__name__}."
        )
    _validate_embed_shape(tuple(tensor.shape), key, expected_shape)
    return tensor.float()


def _validate_index_shard_name(shard_name: object, matched_key: str, index_path: str) -> str:
    if not isinstance(shard_name, str) or not shard_name or not shard_name.strip():
        raise ValueError(
            f"Invalid shard path for key {matched_key!r} in {index_path}: {shard_name!r}."
        )
    normalized = shard_name.replace("\\", "/")
    has_drive = bool(os.path.splitdrive(shard_name)[0]) or (
        len(normalized) >= 2 and normalized[0].isalpha() and normalized[1] == ":"
    )
    if (
        os.path.isabs(shard_name)
        or normalized.startswith("/")
        or has_drive
        or ".." in os.path.normpath(normalized).replace("\\", "/").split("/")
    ):
        raise ValueError(
            f"Unsafe shard path for key {matched_key!r} in {index_path}: {shard_name!r}."
        )
    return shard_name


def _resolve_indexed_shard(
    source: str,
    index_filename: str,
    embed_weight_key: str,
    is_local_dir: bool,
) -> Optional[Tuple[str, str]]:
    try:
        index_path = _resolve_checkpoint_file(source, index_filename, is_local_dir)
    except _MISSING_FILE_EXCEPTIONS:
        return None
    weight_map = _load_index_weight_map(index_path)
    matched_key = _select_embed_weight_key(
        weight_map.keys(), embed_weight_key, source, is_local_dir, index_path
    )
    shard_name = _validate_index_shard_name(weight_map[matched_key], matched_key, index_path)
    shard_path = _resolve_checkpoint_file(source, shard_name, is_local_dir)
    return shard_path, matched_key


def _load_embed_from_safetensors(
    model_name_or_path: Union[str, os.PathLike],
    embed_weight_key: str = DEFAULT_EMBED_WEIGHT_KEY,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> Optional[torch.Tensor]:
    normalized_shape = _validate_expected_shape(expected_shape)
    source, is_local_dir = _resolve_model_source(model_name_or_path)

    # 1. Sharded safetensors index
    indexed = _resolve_indexed_shard(
        source, "model.safetensors.index.json", embed_weight_key, is_local_dir
    )
    if indexed is not None:
        shard_path, matched_key = indexed
        return _read_safetensors_embed_tensor(shard_path, matched_key, normalized_shape)

    # 2. Single-shard model.safetensors
    try:
        single_path = _resolve_checkpoint_file(source, "model.safetensors", is_local_dir)
    except _MISSING_FILE_EXCEPTIONS:
        single_path = None
    if single_path is not None:
        with safe_open(single_path, framework="pt", device="cpu") as f:
            matched_key = _select_embed_weight_key(
                f.keys(), embed_weight_key, source, is_local_dir, single_path
            )
            return _read_slice_from_safetensors_handle(f, matched_key, normalized_shape)

    # 3. Header-scanned local *.safetensors shards without index
    if is_local_dir:
        shard_files = sorted(
            os.path.join(source, entry)
            for entry in os.listdir(source)
            if entry.endswith(".safetensors")
            and entry != "model.safetensors"
            and os.path.isfile(os.path.join(source, entry))
        )
        if shard_files:
            key_to_shard: Dict[str, str] = {}
            for shard_path in shard_files:
                with safe_open(shard_path, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        key_to_shard.setdefault(key, shard_path)
            matched_key = _select_embed_weight_key(
                key_to_shard.keys(), embed_weight_key, source, is_local_dir, source
            )
            return _read_safetensors_embed_tensor(
                key_to_shard[matched_key], matched_key, normalized_shape
            )

    return None


def _load_embed_from_pytorch_bin(
    model_name_or_path: Union[str, os.PathLike],
    embed_weight_key: str = DEFAULT_EMBED_WEIGHT_KEY,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> Optional[torch.Tensor]:
    normalized_shape = _validate_expected_shape(expected_shape)
    source, is_local_dir = _resolve_model_source(model_name_or_path)

    # 4. Sharded pytorch_model.bin index
    indexed = _resolve_indexed_shard(
        source, "pytorch_model.bin.index.json", embed_weight_key, is_local_dir
    )
    if indexed is not None:
        shard_path, matched_key = indexed
        weights = torch.load(shard_path, map_location="cpu", weights_only=True)
        return _extract_pytorch_embed_tensor(weights, matched_key, normalized_shape, shard_path)

    # 5. Single-shard pytorch_model.bin
    try:
        single_path = _resolve_checkpoint_file(source, "pytorch_model.bin", is_local_dir)
    except _MISSING_FILE_EXCEPTIONS:
        single_path = None
    if single_path is not None:
        weights = torch.load(single_path, map_location="cpu", weights_only=True)
        if not isinstance(weights, Mapping):
            raise ValueError(
                f"Expected a state dict mapping in {single_path}, got {type(weights).__name__}."
            )
        matched_key = _select_embed_weight_key(
            weights.keys(), embed_weight_key, source, is_local_dir, single_path
        )
        return _extract_pytorch_embed_tensor(weights, matched_key, normalized_shape, single_path)

    return None


def load_embed_weights_from_pretrained(
    model_name_or_path: Union[str, os.PathLike],
    embed_weight_key: str = DEFAULT_EMBED_WEIGHT_KEY,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Load 2D token embedding weights from local or HuggingFace Hub checkpoints.

    Probes checkpoint formats in strict order:
    ``model.safetensors.index.json`` -> ``model.safetensors`` ->
    header-scanned ``*.safetensors`` -> ``pytorch_model.bin.index.json`` ->
    ``pytorch_model.bin``.
    """
    tensor = _load_embed_from_safetensors(
        model_name_or_path,
        embed_weight_key=embed_weight_key,
        expected_shape=expected_shape,
    )
    if tensor is None:
        tensor = _load_embed_from_pytorch_bin(
            model_name_or_path,
            embed_weight_key=embed_weight_key,
            expected_shape=expected_shape,
        )
    if tensor is None:
        raise FileNotFoundError(
            f"Could not find embedding weights in {model_name_or_path!r}. "
            "Expected safetensors or pytorch_model.bin checkpoint files."
        )
    return tensor
