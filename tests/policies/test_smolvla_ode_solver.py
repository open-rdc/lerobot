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

"""SmolVLA のフローマッチング積分器(euler / heun)の数値的な検証。

`sample_actions()` は ODE `dx/dt = v(x, t, obs)` を t=1 から t=0 まで積分する。
ここでは速度場を **v(x, t) = a * x** に差し替える。この線形常微分方程式の厳密解は

    x(0) = x(1) * exp(-a)

なので、積分器の実装が正しいかを解析解と突き合わせて検証できる。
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


class _FakeVLM:
    """`vlm_with_expert.forward()` のうち prefix KV 作成だけを模した最小の代役。"""

    def forward(self, **kwargs):
        return None, {}


def _make_model(num_steps: int, solver: str, rtc_enabled: bool = False):
    """重い初期化を避けて `sample_actions` に必要な属性だけを持つ実体を作る。"""
    model = object.__new__(VLAFlowMatching)

    class _Cfg:
        chunk_size = CHUNK
        max_action_dim = ADIM
        use_cache = True

    cfg = _Cfg()
    cfg.num_steps = num_steps
    cfg.ode_solver = solver
    model.config = cfg
    model.vlm_with_expert = _FakeVLM()
    model.rtc_processor = None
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


def _integrate(num_steps: int, solver: str):
    model = _make_model(num_steps, solver)
    x1 = torch.ones(BSIZE, CHUNK, ADIM)
    out = model.sample_actions(
        images=[torch.zeros(BSIZE, 3, 8, 8)],
        img_masks=[torch.ones(BSIZE, dtype=torch.bool)],
        lang_tokens=torch.zeros(BSIZE, 2, dtype=torch.long),
        lang_masks=torch.ones(BSIZE, 2, dtype=torch.bool),
        state=torch.zeros(BSIZE, 2),
        noise=x1,
    )
    return out, model.calls


def _error(num_steps: int, solver: str) -> float:
    """厳密解 x(0) = x(1) * exp(-DECAY) からのずれ。"""
    out, _ = _integrate(num_steps, solver)
    exact = math.exp(-DECAY)
    return float((out - exact).abs().max())


def test_default_is_heun_with_four_steps():
    """既定は (heun, num_steps=4)。

    実測で旧既定 (euler, 10) に対し「評価回数 10→8 に減って誤差は約半分」と
    確認できたため、速度・精度の両方で勝つこの組み合わせを既定にしている。
    num_steps だけ、または ode_solver だけを変えると評価回数が意図せず倍増するので、
    対で固定されていることをテストで守る。
    """
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    cfg = SmolVLAConfig()
    assert cfg.ode_solver == "heun"
    assert cfg.num_steps == 4
    nfe = cfg.num_steps * (2 if cfg.ode_solver == "heun" else 1)
    assert nfe == 8, "既定の評価回数は8回（旧既定 euler N=10 の10回より少ない）"


def test_euler_matches_hand_computed_recurrence():
    """オイラー法は x <- x * (1 + a*dt) の反復と一致するはず。"""
    n = 5
    out, _ = _integrate(n, "euler")
    dt = -1.0 / n
    expected = (1.0 + DECAY * dt) ** n
    assert out.allclose(torch.full_like(out, expected), atol=1e-6)


def test_heun_matches_hand_computed_recurrence():
    """Heun法は x <- x * (1 + a*dt + (a*dt)^2/2) の反復と一致するはず。"""
    n = 5
    out, _ = _integrate(n, "heun")
    dt = -1.0 / n
    expected = (1.0 + DECAY * dt + (DECAY * dt) ** 2 / 2.0) ** n
    assert out.allclose(torch.full_like(out, expected), atol=1e-6)


def test_heun_costs_two_evaluations_per_step():
    """推論時間は評価回数に比例する。Heunは1ステップ2回、Eulerは1回。"""
    _, euler_calls = _integrate(6, "euler")
    _, heun_calls = _integrate(6, "heun")
    assert len(euler_calls) == 6
    assert len(heun_calls) == 12


def test_heun_never_evaluates_below_the_trained_time_range():
    """学習時の時刻分布の下限は 0.001。最終ステップの予測子が t=0 を見ないこと。"""
    _, calls = _integrate(4, "heun")
    assert min(calls) >= 1e-3 - 1e-9


def test_both_solvers_converge_to_the_analytic_solution():
    """ステップを細かくすれば、どちらも厳密解に収束する。"""
    for solver in ("euler", "heun"):
        assert _error(200, solver) < 1e-2, solver


@pytest.mark.parametrize(
    ("solver", "expected_order"),
    [("euler", 1), ("heun", 2)],
)
def test_convergence_order(solver, expected_order):
    """ステップ数を2倍にしたときの誤差の減り方が理論次数と合うこと。

    大域誤差は euler が O(h)、heun が O(h^2) なので、N を2倍にすると
    誤差はそれぞれ約 1/2、約 1/4 になる。
    """
    ratio = _error(16, solver) / _error(32, solver)
    assert ratio == pytest.approx(2**expected_order, rel=0.15)


def test_heun_is_more_accurate_than_euler_at_the_same_cost():
    """同じ評価回数なら Heun のほうが正確。これが解法を変える動機そのもの。"""
    for nfe in (6, 8, 10, 20):
        euler = _error(nfe, "euler")
        heun = _error(nfe // 2, "heun")
        assert heun < euler, f"評価{nfe}回: heun={heun:.3e} euler={euler:.3e}"


def test_unknown_solver_is_rejected():
    with pytest.raises(ValueError, match="ode_solver"):
        _integrate(4, "rk4")


def test_heun_with_rtc_is_rejected():
    """RTC は denoise_step を自前で包むため、修正子の挟み方が自明でない。"""
    model = _make_model(4, "heun", rtc_enabled=True)
    with pytest.raises(NotImplementedError, match="RTC"):
        model.sample_actions(
            images=[torch.zeros(BSIZE, 3, 8, 8)],
            img_masks=[torch.ones(BSIZE, dtype=torch.bool)],
            lang_tokens=torch.zeros(BSIZE, 2, dtype=torch.long),
            lang_masks=torch.ones(BSIZE, 2, dtype=torch.bool),
            state=torch.zeros(BSIZE, 2),
            noise=torch.ones(BSIZE, CHUNK, ADIM),
        )
