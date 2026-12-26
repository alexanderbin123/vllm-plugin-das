"""Dense HCU FA2 capture and replay, shared by the two device tiers."""

import os

import pytest
import torch
from test_flash_attention_hcu import _make_impl, _reference_attention

pytestmark = [pytest.mark.hcu, pytest.mark.skipif(
    os.getenv("VLLM036_HCU_TEST") != "1", reason="requires prepared HCU runtime")]


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("nq,nk", [(1, 1024), (3, 1), (1, 1)])
@torch.inference_mode()
def test_dense_varlen_single_token_graph_replay(layout, dtype, nq, nk):
    """Both one-token fast paths must keep the lengths on device."""
    impl = _make_impl(layout, 128)
    torch.manual_seed(11)
    q = torch.randn(nq, 4, 128, device="cuda", dtype=dtype)
    k = torch.randn(nk, 4, 128, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    cuq = torch.tensor([0, nq], dtype=torch.int32, device=q.device)
    cuk = torch.tensor([0, nk], dtype=torch.int32, device=q.device)

    def run():
        return impl._run_flash_attention(
            q=q, k=k, v=v, out=out, cu_seqlens_q=cuq, cu_seqlens_k=cuk,
            max_seqlen_q=nq, max_seqlen_k=nk, causal=nq == 1,
            softmax_scale=128 ** -0.5, dropout_p=0.0,
        )

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    assert result.data_ptr() == out.data_ptr()
    for _ in range(4):
        for tensor in (q, k, v):
            tensor.normal_()
        graph.replay()
        # For one noncausal KV token every query must produce that value.
        ref = _reference_attention(q, k, v) if nq == 1 else v.expand_as(q)
        torch.testing.assert_close(result, ref, rtol=0.025, atol=0.005)
        assert torch.nn.functional.cosine_similarity(
            result.float().flatten(), ref.float().flatten(), dim=0
        ) >= 0.999


@torch.inference_mode()
def test_dense_varlen_graph_replays_different_cumulative_lengths():
    """Two tokens at capture do not imply one token per row at replay."""
    impl = _make_impl("LBNHC", 128)
    torch.manual_seed(23)
    q = torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(512, 4, 128, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    cuq = torch.tensor([0, 1, 2], dtype=torch.int32, device=q.device)
    cuk = torch.tensor([0, 256, 512], dtype=torch.int32, device=q.device)

    def run():
        return impl._run_flash_attention(
            q=q, k=k, v=v, cu_seqlens_q=cuq, cu_seqlens_k=cuk,
            max_seqlen_q=2, max_seqlen_k=256, causal=True,
            return_attn_probs=True,
        )

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result, lse, _ = run()
    for split in (0, 2, 1):
        cuq[1].fill_(split)
        v.normal_()
        graph.replay()
        assert torch.isfinite(lse).all()
        ref = torch.cat([
            _reference_attention(q[:split], k[:256], v[:256]),
            _reference_attention(q[split:], k[256:], v[256:]),
        ])
        torch.testing.assert_close(result, ref, rtol=0.025, atol=0.005)
