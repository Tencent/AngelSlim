# Copyright 2025 Tencent Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from typing import Dict, List

import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from transformers import ProcessorMixin

from .base_dataset import BaseDataset


class TextDataset(BaseDataset):
    """Dataset for text-only data in Parquet or JSONL formats"""

    def __init__(
        self,
        data_path: str,
        processor: ProcessorMixin,
        device: str = "cpu",
        max_length: int = 4096,
        num_samples: int = -1,
        is_sft_data: bool = False,
    ):
        super().__init__(processor, device, max_length)
        self.is_sft_data = is_sft_data
        self._load_data(data_path, num_samples)

    def _load_data(self, data_path: str, num_samples: int):
        if not os.path.isfile(data_path):
            self._load_hf_dataset(data_path, num_samples)
            return

        if ".parquet" in data_path.lower():
            self._load_parquet_data(data_path, num_samples)
        else:
            self._load_jsonl_data(data_path, num_samples)

    def _load_hf_dataset(self, data_path: str, num_samples: int, block_size: int = 2048):
        # Retain the usual packing width for larger contexts, but never exceed
        # a shorter sequence limit supplied by the data loader.
        if self.max_length is not None and self.max_length > 0:
            block_size = min(block_size, self.max_length)
        parts = data_path.split(",")
        dataset = load_dataset(*parts)["train"]
        concatenated = {}
        for sample in dataset:
            tokenized = self.processor(sample["text"])
            for key in tokenized.keys():
                if key not in concatenated:
                    concatenated[key] = []
                concatenated[key].extend(tokenized[key])
            # The limit counts packed blocks, not source rows.
            if num_samples > 0 and len(concatenated["input_ids"]) >= num_samples * block_size:
                break

        if not concatenated:
            return

        total = len(concatenated["input_ids"])
        if num_samples > 0:
            total = min(total, num_samples * block_size)
        if total >= block_size:
            total = (total // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total, block_size)]
            for k, t in concatenated.items()
        }
        for i in range(len(result["input_ids"])):
            inputs = {
                "input_ids": torch.tensor(result["input_ids"][i]).unsqueeze(0).to(self.device)
            }
            # HF CausalLM models shift labels internally; feed labels == input_ids.
            inputs["labels"] = inputs["input_ids"].clone()
            inputs["attention_mask"] = (
                torch.tensor(result["attention_mask"][i]).unsqueeze(0).to(self.device)
            )
            self.data.append(inputs)

    def _load_parquet_data(self, data_path: str, num_samples: int):
        table = pq.read_table(data_path)
        df = table.to_pandas()

        for i in range(len(df)):
            if num_samples > 0 and len(self.data) >= num_samples:
                break
            text = df["text"].iloc[i]
            model_inputs = self.processor(
                [text],
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
            )

            # Handle potential labels
            if "labels" in df.columns:
                labels = torch.tensor(df["labels"].iloc[i]).unsqueeze(0)
            else:
                # HF CausalLM models shift labels internally; feed labels == input_ids.
                labels = model_inputs["input_ids"].clone()
                # Mask padding tokens, same as the JSONL loader.
                labels[model_inputs["attention_mask"] == 0] = -100
                if (labels != -100).sum().item() == 0:
                    # Empty text: nothing to supervise.
                    continue

            data_item = {
                "input_ids": model_inputs["input_ids"].to(self.device),
                "attention_mask": model_inputs["attention_mask"].to(self.device),
                "labels": labels.to(self.device),
            }
            self.data.append(data_item)

    def _load_jsonl_data(self, data_path: str, num_samples: int):
        line_count = 0
        with open(data_path, "r", encoding="utf-8-sig") as f:
            for line in f:
                if num_samples > 0 and line_count >= num_samples:
                    break
                if line.isspace():
                    continue

                data = json.loads(line)

                # Validate format
                assert (
                    "messages" in data
                    or "input" in data
                    or "conversations" in data
                    or "applied_message" in data
                ), "JSON format error"

                # Fast path for data that has already been chat-templated.
                # `applied_message` is a single string that the producer
                # generated via `apply_chat_template(...)` ahead of time;
                # we just tokenize it as-is and skip all message / chat-
                # template / thinking-mode logic below.
                if "applied_message" in data:
                    text = data["applied_message"]
                    model_inputs = self.processor(
                        text=[text],
                        return_tensors="pt",
                        max_length=self.max_length,
                        truncation=True,
                        padding="max_length",
                        # The chat template has already added the special tokens.
                        add_special_tokens=False,
                    )
                    input_ids = model_inputs["input_ids"]
                    attention_mask = model_inputs["attention_mask"]
                    labels = input_ids.clone()
                    # Mask padding tokens; HF CausalLM shifts labels itself.
                    labels[attention_mask == 0] = -100
                    if not (labels != -100).any():
                        continue
                    self.data.append(
                        {
                            "input_ids": input_ids.to(self.device),
                            "attention_mask": attention_mask.to(self.device),
                            "labels": labels.to(self.device),
                        }
                    )
                    line_count += 1
                    continue

                # Prepare messages
                messages = self._prepare_messages(data)

                # Find the LAST assistant turn — loss is computed ONLY on
                # this reply. Everything before it (system + user(s) +
                # earlier assistant(s)) serves as prompt context.
                last_assistant_idx = None
                for idx, item in enumerate(messages):
                    if item["role"] == "assistant":
                        last_assistant_idx = idx
                if last_assistant_idx is None:
                    # No assistant turn -> nothing to supervise; skip.
                    continue
                prompt_messages = messages[:last_assistant_idx]
                assistant_msg = messages[last_assistant_idx]

                # Collect optional chat-template kwargs. Two shapes are
                # supported so we can consume both legacy and new records:
                #   (a) top-level fields on ``data`` (legacy):
                #       ``tools`` / ``reasoning_effort`` / ``is_ai_search``
                #   (b) grouped under ``apply_chat_template_kwargs`` (new
                #       agent SFT / rollout format), which may also carry
                #       fields like ``interleaved_thinking`` etc.
                tpl_kwargs = dict(data.get("apply_chat_template_kwargs") or {})
                for legacy_key in ("tools", "reasoning_effort", "is_ai_search"):
                    if legacy_key in data and legacy_key not in tpl_kwargs:
                        tpl_kwargs[legacy_key] = data[legacy_key]
                # ``tools`` in the template is invoked as a positional arg
                # in the legacy path; keep it separate so we can pass it in
                # the same way when present.
                tools = tpl_kwargs.pop("tools", None)

                # Tokenize the prompt (up to the generation marker) and the
                # full conversation separately so we know exactly where the
                # assistant reply starts. The two calls MUST use the same
                # kwargs, otherwise the tokenized prefix of ``full_text``
                # will not align with ``prompt_text`` and the label mask
                # below would be off by a few tokens.
                prompt_text = self._apply_chat_template_safe(
                    prompt_messages,
                    tools=tools,
                    add_generation_prompt=True,
                    **tpl_kwargs,
                )
                full_messages = prompt_messages + [assistant_msg]
                full_text = self._apply_chat_template_safe(
                    full_messages,
                    tools=tools,
                    add_generation_prompt=False,
                    **tpl_kwargs,
                )

                # Legacy branch: thinking-style data without a chat template.
                # It can only join plain text, so records with an assistant
                # turn whose content is null (a tool call) keep the template.
                replies = [m.get("content") for m in messages if m["role"] == "assistant"]
                thinking_data = None not in replies and any(
                    "<think>" in reply and "</think>" in reply for reply in replies
                )
                if thinking_data:
                    bos = self.processor.bos_token or ""
                    prompt_text = bos
                    for m in prompt_messages:
                        if m["role"] == "system":
                            prompt_text += m["content"]
                        elif m["role"] == "user":
                            prompt_text += "<｜User｜>" + m["content"] + "<｜Assistant｜>"
                        elif m["role"] == "assistant":
                            prompt_text += m["content"] + self.processor.eos_token
                    full_text = prompt_text + assistant_msg["content"] + self.processor.eos_token

                # Token-level prompt length: count tokens in ``prompt_text``
                # without special-token insertion so it aligns with the
                # prefix of the tokenization of ``full_text``.
                prompt_ids = self.processor(
                    prompt_text,
                    add_special_tokens=False,
                    return_tensors=None,
                )["input_ids"]
                prompt_len = len(prompt_ids)

                model_inputs = self.processor(
                    text=[full_text],
                    return_tensors="pt",
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length",
                    add_special_tokens=False,
                )

                # Build labels: HF CausalLM shifts labels internally, so
                # the label at position ``t`` supervises the prediction of
                # ``input_ids[t+1]``. Positions before (and at) the end of
                # the prompt are set to -100 so they contribute no loss.
                input_ids = model_inputs["input_ids"]
                attention_mask = model_inputs["attention_mask"]
                labels = input_ids.clone()
                if self.is_sft_data:
                    labels[:, :prompt_len] = -100
                # Also mask padding tokens.
                labels[attention_mask == 0] = -100
                if (labels != -100).sum().item() == 0:
                    # Fully truncated prompt / empty assistant targets make
                    # HF CE unstable (mean over no labels) and add no KD
                    # signal. Skip such samples instead of emitting NaNs.
                    continue

                self.data.append(
                    {
                        "input_ids": input_ids.to(self.device),
                        "attention_mask": attention_mask.to(self.device),
                        "labels": labels.to(self.device),
                    }
                )

                line_count += 1

    def _apply_chat_template_safe(
        self,
        messages: List[Dict],
        tools=None,
        add_generation_prompt: bool = False,
        **extra_kwargs,
    ) -> str:
        """Apply chat template with graceful fallback.

        Newer Hy3-style tokenizers accept extra kwargs such as
        ``reasoning_effort`` / ``is_ai_search`` / ``interleaved_thinking``
        and a positional ``tools`` argument, while stock HF tokenizers
        may not. Try the richest signature first and progressively drop
        unsupported arguments so this loader stays compatible with both.
        """

        # Filter out None values so we don't push unnecessary kwargs
        # through — some templates treat ``None`` differently from
        # missing.
        kwargs = {k: v for k, v in extra_kwargs.items() if v is not None}
        base = dict(
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        # Preserve legacy behavior: signal that we are producing training
        # text so templates that vary between train/eval render the
        # correct branch.
        base["is_training"] = True

        # Attempt 1: full signature (tools + all extras).
        try:
            if tools is not None:
                return self.processor.apply_chat_template(messages, tools, **base, **kwargs)
            return self.processor.apply_chat_template(messages, **base, **kwargs)
        except TypeError:
            pass

        # Attempt 2: drop is_training, keep the rest.
        base.pop("is_training", None)
        try:
            if tools is not None:
                return self.processor.apply_chat_template(messages, tools, **base, **kwargs)
            return self.processor.apply_chat_template(messages, **base, **kwargs)
        except TypeError:
            pass

        # Attempt 3: drop all optional extras (reasoning_effort etc.).
        try:
            if tools is not None:
                return self.processor.apply_chat_template(messages, tools, **base)
            return self.processor.apply_chat_template(messages, **base)
        except TypeError:
            # Attempt 4: also drop ``tools`` — final fallback for stock
            # HF tokenizers that don't understand tool-call templates.
            return self.processor.apply_chat_template(messages, **base)

    def _prepare_messages(self, data: Dict) -> List[Dict]:
        """Prepare chat messages from data entry"""
        if "messages" in data:
            messages = data["messages"]
            # Add system prompt if available
            if (
                "system_prompt" in data
                and data["system_prompt"]
                and messages[0]["role"] != "system"
            ):
                messages = [{"role": "system", "content": data["system_prompt"]}] + messages
        elif "conversations" in data:
            # ShareGPT-style record: a list of multi-turn entries keyed by
            # ``from``/``value``. Keep every turn and carry its role through so
            # the normalization below maps each one. The previous code read
            # only the first two turns and assumed a fixed user/assistant
            # ordering, which silently dropped longer conversations and
            # mislabeled system-led ones.
            messages = []
            for turn in data["conversations"]:
                content = turn.get("content", turn.get("value"))
                if content is None:
                    # Skip malformed turns that carry no text payload.
                    continue
                role = turn.get("role", turn.get("from", ""))
                messages.append({"role": role, "content": content})
            # ShareGPT keeps an optional system prompt alongside the turns
            # rather than inside ``conversations``.
            system_prompt = data.get("system") or data.get("system_prompt")
            if system_prompt and (not messages or messages[0]["role"] != "system"):
                messages = [{"role": "system", "content": system_prompt}] + messages
        else:
            messages = [
                {"role": "user", "content": data["input"]},
                {"role": "assistant", "content": data["output"]},
            ]
            if "system_prompt" in data and data["system_prompt"]:
                messages = [{"role": "system", "content": data["system_prompt"]}] + messages

        # Normalize role names
        for item in messages:
            if "role" not in item and "from" in item:
                item["role"] = item["from"]
            if "content" not in item and "value" in item:
                item["content"] = item["value"]
            role = item.get("role") or ""
            if "human" in role:
                item["role"] = "user"
            elif "gpt" in role:
                item["role"] = "assistant"

        return messages
