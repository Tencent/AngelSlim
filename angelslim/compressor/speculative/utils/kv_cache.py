from __future__ import annotations

import torch


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


class KVCache:
    """
    A key-value cache for the model.

    This class provides a mechanism to maintain a growing cache of keys and values,
    particularly useful for models that benefit from caching previous states,
    like transformers during autoregressive decoding.

    Attributes:
        data (torch.Tensor): The tensor storing keys and values.
        current_length (torch.Tensor): 0-D CPU tensor tracking the current length.
    """

    def __init__(self, data, current_length):
        """
        Initialize the KVCache.

        Args:
            data (torch.Tensor): Initial tensor to store the keys and values.
            current_length (torch.Tensor): 0-D CPU tensor tracking current length.
        """
        self.data = data
        self.current_length = current_length
        self._dim = 2

    @property
    def shape(self):
        """Return the shape of the data tensor with updated length."""
        cur = int(self.current_length.item())
        return tuple(cur if i == self._dim else s for i, s in enumerate(self.data.shape))

    def copy(self, indices: torch.Tensor, prev_length: int, dim: int = 2):
        """
        Copy values from the current data at specified indices to a new location.

        Args:
            indices (torch.Tensor): Indices of the data tensor to be copied.
            prev_length (int): Previous length before adding new data.
            dim (int, optional): Dimension along which copying should be performed.
                Default is 2.
        """
        _validate_non_negative_int(prev_length, "prev_length")
        tgt = self.data.index_select(dim, indices.to(self.data.device))
        dst = self.data.narrow(dim, prev_length, tgt.shape[dim])
        dst.copy_(tgt, non_blocking=True)
        self._dim = dim % self.data.ndim
        self.current_length.fill_(prev_length + tgt.shape[dim])

    def cat(self, tensor: torch.Tensor, dim: int = 2):
        """
        Concatenate the given tensor with the current data.

        Args:
            tensor (torch.Tensor): The tensor to be concatenated.
            dim (int, optional): The dimension along which concatenation
                should be done. Default is 2.

        Returns:
            torch.Tensor: The data tensor after concatenation up to the current length.
        """
        if self.data.device.type == "meta" and tensor.device.type != "meta":
            raise NotImplementedError(
                "Cannot concatenate a non-meta tensor into a meta-device KVCache"
            )
        start = int(self.current_length.item())
        if start < 0:
            raise ValueError(f"current_length must be non-negative, got {start}")
        dst = self.data.narrow(dim, start, tensor.shape[dim])
        dst.copy_(tensor)
        new_length = start + tensor.shape[dim]
        self._dim = dim % self.data.ndim
        self.current_length.fill_(new_length)
        out = torch.narrow(self.data, dim, 0, new_length)
        return out if out.device == tensor.device else out.to(tensor.device)


def _resolve_layer_devices(model, num_hidden_layers: int) -> list[torch.device]:
    """Return the ``torch.device`` of each decoder layer's ``self_attn.q_proj``."""
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if layers is None:
        layers = model.layers
    return [
        torch.device(layers[i].self_attn.q_proj.weight.device) for i in range(num_hidden_layers)
    ]


def initialize_past_key_values(model, max_length=2200):
    """
    Initialize past key and value states for a given transformer model.

    This function prepares key-value cache structures for the model, allowing it to
    store and reuse past key and value states during autoregressive decoding,
    which can improve efficiency.

    Args:
        model (nn.Module): The transformer model for which past key-value states
            need to be initialized.
        max_length (int, optional): Maximum sequence length capacity per layer.
            Defaults to 2200.

    Returns:
        tuple:
            - past_key_values (list):
                A list of KVCache objects for each layer in the model.
            - past_key_values_data (list[torch.Tensor]):
                Contiguous per-device-segment tensors storing keys and values.
            - current_length_data (torch.Tensor):
                A CPU tensor tracking the current length of keys/values in the cache.
    """
    _validate_non_negative_int(max_length, "max_length")

    config = model.config
    batch_size = 1
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    num_kv_heads = getattr(config, "num_key_value_heads", None)
    if num_kv_heads is None:
        num_kv_heads = config.num_attention_heads

    num_layers = config.num_hidden_layers
    # [IMPORTANT] Kept on CPU for quick access and updates.
    current_length_data = torch.zeros(num_layers * 2, dtype=torch.long, device="cpu")
    if num_layers == 0:
        return [], [], current_length_data

    devices = _resolve_layer_devices(model, num_layers)

    # Group contiguous layers on the same torch.device once so segment buffer
    # allocation and KVCache slice assignment stay in lockstep across
    # non-contiguous, descending, interleaved, and CPU-offloaded device maps.
    segments: list[tuple[torch.device, list[int]]] = []
    for layer_idx, device in enumerate(devices):
        if segments and segments[-1][0] == device:
            segments[-1][1].append(layer_idx)
        else:
            segments.append((device, [layer_idx]))

    past_key_values_data_list = []
    past_key_values = []
    for segment_device, layer_indices in segments:
        past_key_values_data = torch.zeros(
            len(layer_indices) * 2,
            batch_size,
            num_kv_heads,
            max_length,
            head_dim,
            device=segment_device,
            dtype=model.dtype,
        )
        past_key_values_data_list.append(past_key_values_data)
        for bias, layer_idx in enumerate(layer_indices):
            past_key_values.append(
                [
                    KVCache(
                        past_key_values_data[2 * bias + j],
                        current_length_data[layer_idx * 2 + j],
                    )
                    for j in range(2)
                ]
            )

    return past_key_values, past_key_values_data_list, current_length_data
