# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

from dataclasses import dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES

from ..rtc.configuration_rtc import RTCConfig


@PreTrainedConfig.register_subclass("smolvla")
@dataclass
class SmolVLAConfig(PreTrainedConfig):
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    # ACTIONは上流と同じMEAN_STDを既定にする。速度指令(action_dim=2の[dx_body, dyaw])では
    # dyawがmean≈0/std≈0.02と情報がばらつき側にしかなく、正規化しないと旋回量が学習されにくい
    # (実機でカーブが膨らむ形で現れた)。ここを黙ってIDENTITYにすると、明示指定を忘れた学習が
    # 静かに別物になるため、既定は安全側に倒す。
    #
    # waypoint形式([x,y,cos,sin]の絶対姿勢chunk / action_dim=4)を使う場合だけIDENTITYにすること。
    # WaypointRebaseProcessorStepが独自スケール(WAYPOINT_POS_SCALE)で正規化するので、
    # データセット統計ベースのMEAN_STDと二重にかかる。meta/stats.jsonのaction統計は生の絶対座標で
    # 巨大な値になりうるため、rebase後の小さな相対オフセットのスケールと噛み合わず学習が破綻する。
    # 指定方法: --policy.normalization_mapping='{"VISUAL":"IDENTITY","STATE":"MEAN_STD","ACTION":"IDENTITY"}'
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Shorter state and action vectors will be padded
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Image preprocessing
    resize_imgs_with_padding: tuple[int, int] = (512, 512)

    # Add empty images. Used by smolvla_aloha_sim which adds the empty
    # left and right wrist cameras in addition to the top camera.
    empty_cameras: int = 0

    # Converts the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model.
    adapt_to_pi_aloha: bool = False

    # Converts joint dimensions to relative values with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions_aloha: bool = False

    # Tokenizer
    tokenizer_max_length: int = 48

    # ══════════════════════════════════════════════════════════════════════════
    # Decoding — フローマッチングのODE dx/dt = v(x, t, obs) を t=1→0 へ積分する
    #
    # 解法は Heun法(2段2次の陽的ルンゲクッタ)に固定している。
    #   ① 予測子 x* = x + h*v(x, t)
    #   ② 再評価 v* = v(x*, t-h)
    #   ③ 修正子 x_next = x + h*(v + v*)/2
    #
    # ★ 推論時間は「ステップ数」ではなく「速度場の評価回数」に比例する。
    #   Heun は1ステップ2評価なので **評価回数 = 2 * num_steps**。
    #   num_steps=4 なら評価8回で、以前の陽的オイラー法 num_steps=10(評価10回)より速い。
    #
    # 実測(RTX A4500 / smolvla_orne_tc_ms_rec5 / 実データ32フレーム×3ノイズ、
    # 同じノイズを固定して参照解 Heun N=100 との dyaw 誤差を測定):
    #   評価6回  euler N=6  誤差0.1144  vs  heun N=3  誤差0.0809   -> heunが約1.4分の1
    #   評価8回  euler N=8  誤差0.0876  vs  heun N=4  誤差0.0469   -> heunが約2分の1
    #   評価10回 euler N=10 誤差0.0733  vs  heun N=5  誤差0.0331   -> heunが約2.2分の1
    # 収束次数も実測で euler 0.86〜0.93 / heun 1.73〜1.83 と理論値(1 / 2)の85〜93%が出ており、
    # この動作点は漸近域に入っている。
    #
    # ⚠ num_steps を 2 以下にする場合は注意。評価4回以下ではステップ幅が大きすぎて
    #   修正子が割に合わず、1次のオイラー法のほうが正確になる領域に入る
    #   (評価2回: euler N=2 が heun N=1 より 1.4〜1.5倍正確)。
    #   その領域を使いたい場合は解法を選べる feat/heun-solver 以前の版を参照のこと。
    # ══════════════════════════════════════════════════════════════════════════
    num_steps: int = 4

    # Attention utils
    use_cache: bool = True

    # 行動の出し方(2026-12-07)。flow = フローマッチング(今まで通り)。
    # regression = 構造は変えず，行動側の入力を「0 の行動列 + 時刻 1」に固定して出力をそのまま行動列とする(1 回の計算，初期ノイズ・num_steps は使わない)
    action_head: str = "flow"
    regression_loss: str = "l2"  # regression の損失。l2(二乗誤差，flow と同じ) か l1

    # Finetuning settings
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    train_state_proj: bool = True

    # Training presets
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # Select the VLM backbone.
    load_vlm_weights: bool = False  # Set to False in case of training the expert from scratch. True when init from pretrained SmolVLA weights

    add_image_special_tokens: bool = False  # Whether to use special image tokens around image features.

    attention_mode: str = "cross_attn"

    prefix_length: int = -1

    pad_language_to: str = "longest"  # "max_length"

    # Path to a JSON file mapping each dataset task string to a list of paraphrases
    # (same landmark/direction words, different wording). When set, a random pick from
    # [original, *paraphrases] replaces the task text each time a frame is sampled, so a
    # frame gets a different phrasing on different epochs instead of one fixed string for
    # the whole run. None (default) disables this -- the task text passes through unchanged.
    paraphrase_augment_path: str | None = None

    num_expert_layers: int = -1  # Less or equal to 0 is the default where the action expert has the same number of layers of VLM. Otherwise the expert have less layers.
    num_vlm_layers: int = 16  # Number of layers used in the VLM (first num_vlm_layers layers)
    self_attn_every_n_layers: int = 2  # Interleave SA layers each self_attn_every_n_layers
    expert_width_multiplier: float = 0.75  # The action expert hidden size (wrt to the VLM)

    min_period: float = 4e-3  # sensitivity range for the timestep used in sine-cosine positional encoding
    max_period: float = 4.0

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None

    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode

    def __post_init__(self):
        super().__post_init__()
        if self.action_head not in ("flow", "regression"):
            raise ValueError(f"action_head は flow か regression: {self.action_head}")
        if self.regression_loss not in ("l2", "l1"):
            raise ValueError(f"regression_loss は l2 か l1: {self.regression_loss}")

        """Input validation (not exhaustive)."""
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.use_delta_joint_actions_aloha:
            raise NotImplementedError(
                "`use_delta_joint_actions_aloha` is used by smolvla for aloha real models. It is not ported yet in LeRobot."
            )

    def validate_features(self) -> None:
        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGES}.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, 480, 640),
            )
            self.input_features[key] = empty_camera

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
