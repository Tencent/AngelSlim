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

from .audio import *  # noqa: F401 F403
from .diffusion import *  # noqa: F401 F403
from .llm import *  # noqa: F401 F403
from .llm.qwen import Qwen3MoeR1
from .model_factory import SlimModelFactory  # noqa: F401
from .omni import *  # noqa: F401 F403
from .vlm import *  # noqa: F401 F403
from .vlm.hy4 import Hy4R1

# Offline checkpoint planners do not require a runtime model loader.
R1_MODELS = {"hy4": Hy4R1, "qwen": Qwen3MoeR1, "qwen3_moe": Qwen3MoeR1}
