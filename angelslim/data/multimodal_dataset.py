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
from typing import Dict, List, Union

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
from transformers import ProcessorMixin

from ..utils.lazy_imports import qwen_vl_utils
from .base_dataset import BaseDataset


class MultiModalDataset(BaseDataset):
    """Dataset for multimodal (text + image) data"""

    def __init__(
        self,
        processor: ProcessorMixin,
        device: str = "cpu",
        max_length: int = 4096,
        num_samples: int = -1,
        data_source: Union[str, Dict] = None,
        is_hf_dataset: bool = False,
        model_name: str = None,
        quantization_config: str = None,
    ):
        super().__init__(processor, device, max_length)
        self.is_hf_dataset = is_hf_dataset
        self.model_name = model_name
        self.quant_algo = quantization_config.name if quantization_config else None

        if is_hf_dataset:
            self._load_hf_dataset(data_source, num_samples)
        else:
            self._load_file_based_dataset(data_source, num_samples)

    def _load_file_based_dataset(self, data_path: str, num_samples: int):
        """Load dataset from local file system"""
        self.data_path = data_path
        line_count = 0

        with open(data_path, "r", encoding="utf-8-sig") as f:
            for line in f:
                if num_samples > 0 and line_count >= num_samples:
                    break
                if line.isspace():
                    continue

                data = json.loads(line.strip())

                # Validate format
                assert "messages" in data or "question" in data, "JSON format error"

                try:
                    # Prepare messages
                    messages, tools = self._prepare_messages(data)

                    self._process_and_append(messages, tools)
                    line_count += 1
                except Exception as e:
                    print(f"Warning: processing data: {e}, continue to next data")

    def _prepare_messages(self, data: Dict) -> List[Dict]:
        image_dir = os.path.join(os.path.dirname(self.data_path), "images")
        if "question" in data:
            # Prepare chat messages with image
            messages = []
            if "system_prompt" in data:
                messages.extend(
                    [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": data["system_prompt"]}],
                        }
                    ]
                )
            if "img_path" in data:
                image_path = os.path.join(image_dir, data["img_path"])
                messages.extend(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image_path},
                                {
                                    "type": "text",
                                    "text": data["question"].replace("<image>", ""),
                                },
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": data["answer"]}],
                        },
                    ]
                )
            else:
                messages.extend(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": data["question"]},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": data["answer"]}],
                        },
                    ]
                )
        elif "messages" in data:
            messages = data["messages"]
            for message in messages:
                if message["role"] == "user":
                    if isinstance(message["content"], str):
                        message["content"] = [{"type": "text", "text": message["content"]}]
                    for content in message["content"]:
                        if content["type"] == "image":
                            content["image"] = os.path.join(image_dir, content["image"])
        else:
            raise ValueError("Invalid data format")

        # adapt to hunyuan_vl
        if self.model_name in ["HunyuanVL"]:
            for message in messages:
                if message["role"] in ("assistant", "system") and isinstance(
                    message["content"], list
                ):
                    message["content"] = message["content"][0]["text"]

        # extract tools if exist
        try:
            tools = data.get("tools", None)
            if tools is not None:
                tools = json.loads(tools)
        except Exception as e:
            print(f"Error extracting tools: {e}")
        return messages, tools

    def _load_hf_dataset(self, dataset: str, num_samples: int):
        """Load dataset from Hugging Face format"""
        dataset = load_dataset(dataset, split="test")
        total_samples = (
            min(num_samples, len(dataset["query"])) if num_samples > 0 else len(dataset["query"])
        )

        for i in tqdm(range(total_samples), desc="Processing HF Dataset"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": dataset["image"][i]},
                        {"type": "text", "text": dataset["query"][i]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": dataset["label"][i][0]}],
                },
            ]
            self._process_and_append(messages)

    def _process_and_append(self, messages: List[Dict], tools=None):
        """Process messages and append to dataset"""

        # max_length padding for int4 gptq, gptaq and awq
        if self.quant_algo and "int4_" in self.quant_algo:
            padding = "max_length"
        else:
            padding = True

        if self.model_name in ["Qwen3VL", "Qwen3VLMoE", "Qwen3_5"]:
            inputs = self.processor.apply_chat_template(
                messages,
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                padding=padding,
                truncation=True,
                return_tensors="pt",
                max_length=self.max_length,
            )
        elif self.model_name in ["HunyuanVL"]:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, _ = self._extract_vision_info(messages)

            # Process inputs
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                padding=padding,
                truncation=True,
                return_tensors="pt",
                max_length=self.max_length,
            )
        else:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            # Extract vision info
            image_inputs, video_inputs = qwen_vl_utils.process_vision_info(messages)

            # Process inputs
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=padding,
                truncation=True,
                return_tensors="pt",
                max_length=self.max_length,
            )

        labels = inputs["input_ids"].roll(shifts=-1, dims=-1)
        labels[:, -1] = -100
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            # Both the predicting position and its next-token target must be valid.
            valid = attention_mask.bool()
            labels[:, :-1].masked_fill_(~(valid[:, :-1] & valid[:, 1:]), -100)
        inputs["labels"] = labels

        self.data.append(inputs)

    def _extract_vision_info(self, messages: List[Dict]) -> tuple:
        """Extract image and video paths from messages"""
        image_paths = []
        video_paths = []

        for message in messages:
            content = message.get("content", [])
            if not isinstance(content, list):
                continue

            for item in content:
                if item.get("type") == "image":
                    # Handle both file paths and PIL images
                    if isinstance(item["image"], str):
                        try:
                            img = Image.open(item["image"])
                            image_paths.append(img)
                        except (ValueError, OSError) as e:
                            raise ValueError(f"Could not open image file: {item['image']}, {e}")
                    elif isinstance(item["image"], Image.Image):
                        image_paths.append(item["image"])
                elif item.get("type") == "video":
                    video_paths.append(item["video"])

        return image_paths, video_paths
