#!/usr/bin/env python

"""SmolVLA の回帰の切り替え(action_head="regression")の検証。

回帰は構造を変えず，行動側の入力を「0 の行動列 + 時刻 1」に固定して，出力をそのまま行動列とする。
  - 推論: 行動側の計算(denoise_step)は 1 回だけ。初期ノイズを替えても同じ出力になる
  - 学習: 正解は行動列そのもの。損失は l2(既定)か l1
  - 既定(action_head が無い / "flow")は今まで通り(積分の検証は test_smolvla_ode_solver.py)

モデル本体(VLM/action expert)は呼ばないので CPU で速く回る。
"""

import pytest
import torch

from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

BSIZE, CHUNK, ADIM, WIDTH = 2, 4, 3, 5


def _make_model(action_head: str | None, regression_loss: str = "l2"):
    model = object.__new__(VLAFlowMatching)
    torch.nn.Module.__init__(model)

    class _Cfg:
        chunk_size = CHUNK
        max_action_dim = ADIM
        use_cache = True
        num_steps = 4

    cfg = _Cfg()
    if action_head is not None:
        cfg.action_head = action_head
        cfg.regression_loss = regression_loss
    model.config = cfg
    model.rtc_processor = None
    model._rtc_enabled = lambda: False
    model.calls = []  # (行動側の入力, 時刻)

    class _FakeVLM:
        def forward(self, inputs_embeds=None, **kwargs):
            # 学習の forward からは (prefix, suffix) の埋め込みが来る。suffix をそのまま返す
            return (None, inputs_embeds[1]), {}

    model.vlm_with_expert = _FakeVLM()

    def embed_prefix(images, img_masks, lang_tokens, lang_masks, state=None, **kwargs):
        return torch.zeros(BSIZE, 2, WIDTH), torch.ones(BSIZE, 2, dtype=torch.bool), torch.zeros(BSIZE, 2, dtype=torch.long)

    def embed_suffix(x_t, timestep):
        model.calls.append((x_t.clone(), timestep.clone()))
        emb = torch.zeros(BSIZE, CHUNK, WIDTH)
        emb[..., :ADIM] = x_t
        return emb, torch.ones(BSIZE, CHUNK, dtype=torch.bool), torch.ones(BSIZE, CHUNK)

    def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
        model.calls.append((x_t.clone(), timestep.clone()))
        return x_t + 7.0  # 入力に決まった値を足して返す

    model.embed_prefix, model.embed_suffix, model.denoise_step = embed_prefix, embed_suffix, denoise_step
    model.action_out_proj = lambda h: h[..., :ADIM] + 0.5  # 出力 = 入力の行動列 + 0.5
    return model


def _sample(model, noise):
    return model.sample_actions(
        images=[torch.zeros(BSIZE, 3, 8, 8)], img_masks=[torch.ones(BSIZE, dtype=torch.bool)],
        lang_tokens=torch.zeros(BSIZE, 2, dtype=torch.long), lang_masks=torch.ones(BSIZE, 2, dtype=torch.bool),
        state=torch.zeros(BSIZE, 2), noise=noise,
    )


def test_regression_inference_is_single_pass_and_ignores_noise():
    model = _make_model("regression")
    out1 = _sample(model, torch.ones(BSIZE, CHUNK, ADIM))
    out2 = _sample(model, torch.randn(BSIZE, CHUNK, ADIM))
    assert len(model.calls) == 2  # 1 回の推論につき行動側は 1 回
    for x_t, t in model.calls:
        assert torch.all(x_t == 0) and torch.all(t == 1.0)
    assert out1.shape == (BSIZE, CHUNK, ADIM)
    assert torch.equal(out1, out2) and torch.all(out1 == 7.0)


@pytest.mark.parametrize("head", [None, "flow"])
def test_flow_inference_still_integrates(head):
    model = _make_model(head)
    _sample(model, torch.ones(BSIZE, CHUNK, ADIM))
    assert len(model.calls) == 2 * model.config.num_steps  # Heun 法: 1 ステップ 2 回


@pytest.mark.parametrize("loss,expect", [("l2", (0.5 - 2.0) ** 2), ("l1", abs(0.5 - 2.0))])
def test_regression_training_target_is_action(loss, expect):
    model = _make_model("regression", loss)
    actions = torch.full((BSIZE, CHUNK, ADIM), 2.0)
    losses = model.forward([torch.zeros(BSIZE, 3, 8, 8)], [torch.ones(BSIZE, dtype=torch.bool)],
                           torch.zeros(BSIZE, 2, dtype=torch.long), torch.ones(BSIZE, 2, dtype=torch.bool), torch.zeros(BSIZE, 2), actions)
    x_t, t = model.calls[0]
    assert torch.all(x_t == 0) and torch.all(t == 1.0)  # 入力は 0 の行動列と時刻 1
    # 出力は 0 + 0.5，正解は行動列 2.0
    assert losses.shape == (BSIZE, CHUNK, ADIM) and torch.allclose(losses, torch.full_like(losses, expect))


def test_flow_training_target_is_velocity():
    model = _make_model(None)
    actions = torch.full((BSIZE, CHUNK, ADIM), 2.0)
    noise = torch.full((BSIZE, CHUNK, ADIM), 1.0)
    time = torch.full((BSIZE,), 0.25)
    losses = model.forward([torch.zeros(BSIZE, 3, 8, 8)], [torch.ones(BSIZE, dtype=torch.bool)],
                           torch.zeros(BSIZE, 2, dtype=torch.long), torch.ones(BSIZE, 2, dtype=torch.bool), torch.zeros(BSIZE, 2), actions,
                           noise=noise, time=time)
    x_t = 0.25 * 1.0 + 0.75 * 2.0  # ノイズと行動列を混ぜた入力
    assert torch.allclose(model.calls[0][0], torch.full((BSIZE, CHUNK, ADIM), x_t))
    # 出力は x_t + 0.5，正解は速度 noise - actions = -1
    assert torch.allclose(losses, torch.full_like(losses, (x_t + 0.5 - (-1.0)) ** 2))
