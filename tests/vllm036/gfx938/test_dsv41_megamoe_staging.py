"""Check W4A8 IPC staging and the standalone expert projections on HCU."""
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.hcu, pytest.mark.gfx938]


@pytest.fixture(scope="module", autouse=True)
def require_gfx938():
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires gfx938")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if arch.split(":", 1)[0] != "gfx938":
        pytest.skip(f"requires gfx938, got {arch}")


@pytest.mark.parametrize("contiguous", [False, True])
def test_staging_writes_only_active_rows(contiguous):
    import torch
    from hcu_vllm_das.moe.dsv41_w4a8_megamoe import stage_ct_w4a8

    rows, hidden, topk = 17, 5120, 6
    device = "cuda"
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
    x[:3].zero_()
    x[1, 0] = 1e-12
    x[2, :5] = x.new_tensor([127, 1.5, -1.5, 2.5, -2.5])
    ids = torch.arange(topk, device=device, dtype=torch.int32).expand(rows, -1)
    weights = torch.rand((rows, topk * 2), device=device)[:, ::2]
    if contiguous:
        ids, weights = ids.contiguous(), weights.contiguous()
    buf = SimpleNamespace(
        x=torch.full((rows + 1, hidden), -7, device=device, dtype=torch.int8),
        x_sf=torch.full((rows + 1,), -7., device=device),
        topk_idx=torch.full((rows + 1, topk), -7, device=device, dtype=torch.int64),
        topk_weights=torch.full((rows + 1, topk), -7., device=device),
    )
    from lightop.quant import per_token_quant_int8

    q, sf = per_token_quant_int8(x)
    assert q[2, :5].tolist() == [127, 2, -2, 2, -2]
    stage_ct_w4a8(buf, x, ids, weights)
    for actual, expected in ((buf.x, q), (buf.x_sf, sf.flatten()),
                             (buf.topk_idx, ids.long()), (buf.topk_weights, weights)):
        assert torch.equal(actual[:rows], expected)
        assert torch.all(actual[rows] == -7)


def test_native_megamoe_gate_up_layout():
    import torch
    from hcu_vllm_das.moe.dsv41_w4a8_megamoe import native_w4a8_provider

    mega = native_w4a8_provider()
    scales = torch.arange(2 * 4608, device="cuda", dtype=torch.float32).view(2, 4608)
    tiled = mega.tile256_gate_up(scales).view(2, 9, 512)
    for part in (0, 1):
        torch.testing.assert_close(
            tiled[:, :, part * 256:(part + 1) * 256].reshape(2, -1),
            scales[:, part * 2304:(part + 1) * 2304], rtol=0, atol=0,
        )


def test_standalone_expert_projections_with_lightop():
    import torch
    from hcu_vllm_das.moe.ct_w4a8_runtime import get_ops, validate_ops
    from hcu_vllm_das.moe.dsv41_w4a8_megamoe import pack_ct_hipc
    from hcu_vllm_das.quantization.ct_w4a8_weights import hipc_channel_scale
    from lightop.quant import per_token_quant_int8

    ops = get_ops()
    validate_ops(ops, "deepep_high_throughput", 10.)
    validate_ops(ops, "deepep_low_latency", 10.)

    device = "cuda"
    # The local contiguous HIPC kernel schedules whole 128-row expert tiles.
    rows, h, i = 128, 5120, 2304
    expert_ids = torch.zeros(rows, dtype=torch.int32, device=device)

    def packed_projection(n, k, first_weight, scale):
        # CT offset-binary 0x88888888 represents eight zeros. Only K=0 contributes.
        words = torch.full((1, n, k // 8), -2004318072, device=device, dtype=torch.int32)
        words[:, :, 0] += first_weight
        return pack_ct_hipc(words), hipc_channel_scale(scale.unsqueeze(-1))

    x = torch.zeros(rows, h, device=device, dtype=torch.bfloat16)
    x[:, 0] = torch.arange(rows, device=device) % 17
    gate_scale = torch.ones(1, 2 * i, device=device)
    gate_scale[:, :i] = 2
    down_scale = torch.ones(1, h, device=device)
    down_scale[:, ::2] = 0.5
    l1 = packed_projection(2 * i, h, 1, gate_scale)
    l2 = packed_projection(h, i, -2, down_scale)

    gate_up = x.new_empty(rows, 2 * i)
    ops.gemm_contiguous(per_token_quant_int8(x), l1, gate_up, expert_ids)
    mask = torch.tensor([rows], dtype=torch.int32, device=device)
    act, sf = ops.clamp_quant_ep(gate_up.unsqueeze(0), 10., mask, expect_m=rows)
    y = torch.empty_like(x)
    ops.gemm_contiguous((act[0], sf[0]), l2, y, expert_ids)

    gate = (2 * x[:, :1]).clamp(max=10)
    up = x[:, :1].clamp(-10, 10)
    expected = torch.nn.functional.silu(gate) * up
    torch.testing.assert_close(y, (-2 * expected * down_scale).bfloat16(), atol=0.02, rtol=0.01)
