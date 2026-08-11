#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""SmolVLA のフローマッチング積分器(Heun法)の数値的な検証。

`sample_actions()` は ODE `dx/dt = v(x, t, obs)` を t=1 から t=0 まで積分する。
ここでは速度場を **v(x, t) = a * x** に差し替える。この線形常微分方程式の厳密解は

    x(0) = x(1) * exp(-a)

なので、積分器の実装が正しいかを解析解と突き合わせて検証できる。
比較対象の陽的オイラー法は反復式が閉じた形で書けるため、モデルを走らせずに
`_euler_error()` で解析的に求めている。

モデル本体(VLM/action expert)は一切呼ばないので CPU で高速に回る。
"""

import math

import pytest
import torch

from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

BSIZE = 2
CHUNK = 4
ADIM = 3
DECAY = 1.0  # 速度場 v(x, t) = DECAY * x
EXACT = math.exp(-DECAY)  # 厳密解 x(0) = x(1) * exp(-DECAY)、x(1)=1 とする


class _FakeVLM:
    """`vlm_with_expert.forward()` のうち prefix KV 作成だけを模した最小の代役。"""

    def forward(self, **kwargs):
        return None, {}


class _FakeRTC:
    """RTC 有効時のパスを通すための最小の代役。素の速度をそのまま返す。"""

    def denoise_step(self, x_t, original_denoise_step_partial, **kwargs):
        return original_denoise_step_partial(x_t)

    def is_debug_enabled(self):
        return False


def _make_model(num_steps: int, rtc_enabled: bool = False):
    """重い初期化を避けて `sample_actions` に必要な属性だけを持つ実体を作る。"""
    model = object.__new__(VLAFlowMatching)

    class _Cfg:
        chunk_size = CHUNK
        max_action_dim = ADIM
        use_cache = True

    cfg = _Cfg()
    cfg.num_steps = num_steps
    model.config = cfg
    model.vlm_with_expert = _FakeVLM()
    model.rtc_processor = _FakeRTC() if rtc_enabled else None
    model._rtc_enabled = lambda: rtc_enabled
    model.calls = []

    def embed_prefix(images, img_masks, lang_tokens, lang_masks, state=None, **kwargs):
        pad = torch.ones(BSIZE, 2, dtype=torch.bool)
        att = torch.zeros(BSIZE, 2, dtype=torch.long)  # 全トークンが相互に見える
        return torch.zeros(BSIZE, 2, 1), pad, att

    def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
        # v(x, t) = DECAY * x。時刻には依存しない自励系。
        model.calls.append(float(timestep[0]))
        return DECAY * x_t

    model.embed_prefix = embed_prefix
    model.denoise_step = denoise_step
    return model


def _integrate(num_steps: int, rtc_enabled: bool = False):
    model = _make_model(num_steps, rtc_enabled)
    out = model.sample_actions(
        images=[torch.zeros(BSIZE, 3, 8, 8)],
        img_masks=[torch.ones(BSIZE, dtype=torch.bool)],
        lang_tokens=torch.zeros(BSIZE, 2, dtype=torch.long),
        lang_masks=torch.ones(BSIZE, 2, dtype=torch.bool),
        state=torch.zeros(BSIZE, 2),
        noise=torch.ones(BSIZE, CHUNK, ADIM),
    )
    return out, model.calls


def _heun_error(num_steps: int) -> float:
    """実装した Heun法の、厳密解からのずれ。"""
    out, _ = _integrate(num_steps)
    return float((out - EXACT).abs().max())


def _euler_error(num_steps: int) -> float:
    """比較用の陽的オイラー法の誤差。この速度場では反復式が閉じた形で書ける。

    x <- x + dt * (a*x) = x * (1 + a*dt) を num_steps 回。
    """
    dt = -1.0 / num_steps
    return abs((1.0 + DECAY * dt) ** num_steps - EXACT)


def test_default_is_four_steps_eight_evaluations():
    """既定は num_steps=4。Heun は1ステップ2評価なので速度場の評価は8回。

    以前の陽的オイラー法 num_steps=10(評価10回)より少ない評価回数で、
    かつ実測で誤差が約半分になることを確認したうえでこの値にしている。
    """
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    cfg = SmolVLAConfig()
    assert cfg.num_steps == 4
    _, calls = _integrate(cfg.num_steps)
    assert len(calls) == 8


def test_matches_hand_computed_recurrence():
    """Heun法は x <- x * (1 + a*dt + (a*dt)^2/2) の反復と一致するはず。"""
    n = 5
    out, _ = _integrate(n)
    dt = -1.0 / n
    expected = (1.0 + DECAY * dt + (DECAY * dt) ** 2 / 2.0) ** n
    assert out.allclose(torch.full_like(out, expected), atol=1e-6)


def test_costs_two_evaluations_per_step():
    """推論時間は評価回数に比例する。Heun は1ステップ2回。"""
    _, calls = _integrate(6)
    assert len(calls) == 12


def test_never_evaluates_below_the_trained_time_range():
    """学習時の時刻分布の下限は 0.001。最終ステップの予測子が t=0 を見ないこと。"""
    _, calls = _integrate(4)
    assert min(calls) >= 1e-3 - 1e-9


def test_converges_to_the_analytic_solution():
    """ステップを細かくすれば厳密解に収束する。"""
    assert _heun_error(200) < 1e-4


def test_convergence_order_is_second():
    """ステップ数を2倍にすると誤差は約1/4(2次)になること。

    1次のオイラー法なら約1/2にしかならない。ここが解法を変えた理由そのもの。
    """
    ratio = _heun_error(16) / _heun_error(32)
    assert ratio == pytest.approx(4.0, rel=0.15)


def test_more_accurate_than_euler_at_the_same_cost():
    """同じ評価回数なら Heun のほうが正確。評価6回以上で成立する。"""
    for nfe in (6, 8, 10, 20):
        heun = _heun_error(nfe // 2)
        euler = _euler_error(nfe)
        assert heun < euler, f"評価{nfe}回: heun={heun:.3e} euler={euler:.3e}"


def test_euler_wins_at_the_coarsest_setting():
    """ステップ幅が大きすぎると修正子が割に合わず、1次のオイラー法に負ける。

    num_steps を下げすぎるとこの領域に入る、という注意書き
    (configuration_smolvla.py の num_steps のコメント)の裏付け。

    なお **この合成テストの境界と実データの境界は一致しない**。ここでの速度場
    v(x,t)=a*x は実際の学習済み速度場よりはるかに滑らかなので、Heun の優位が
    早く出る(評価4回で既に Heun が勝つ)。実データでの実測では評価2回で euler 勝ち、
    4回で互角、6回以上で Heun 有利だった。境界の位置そのものは実測に従うこと。
    """
    assert _euler_error(2) < _heun_error(1)


def test_rtc_path_stays_first_order():
    """RTC 有効時は修正子の挟み方が自明でないため、1次のまま残してある。

    評価回数が1ステップ1回であることと、オイラー法の反復式に一致することを確認する。
    """
    n = 5
    out, calls = _integrate(n, rtc_enabled=True)
    assert len(calls) == n
    dt = -1.0 / n
    expected = (1.0 + DECAY * dt) ** n
    assert out.allclose(torch.full_like(out, expected), atol=1e-6)
