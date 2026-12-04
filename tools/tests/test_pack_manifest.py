import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from tools.common.dtypes import bf16_u16_to_f32, dequant_fp8_per_row, f32_to_bf16_u16
from tools.packers.inkling2.pack_weights import (
    DYNAMO_HEADER_BYTES,
    DYNAMO_MAGIC,
    DYNAMO_NAME_MAX,
    DYNAMO_PAGE_ALIGN,
    DYNAMO_TENSOR_ALIGN,
    DYNAMO_TENSOR_DESC_BYTES,
    BundleFlags,
    DraftWeightTier,
    DTypeId,
    DynamoWriterPlan,
    QuantKind,
    SafeTensorReader,
    WeightTier,
    pack_checkpoint_to_dynamo,
    plan_bundle_summary_from_checkpoint,
    write_dynamo_bundle,
)

import os


def _resolve_official_dir() -> Path:
    if env := os.environ.get("DYNAMO_HF_SNAPSHOT"):
        return Path(env)
    hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))
    snaps = hub / "models--thinkingmachines--Inkling-2-Mini" / "snapshots"
    if snaps.is_dir():
        for child in sorted(snaps.iterdir()):
            if child.is_dir() and (child / "model-00001-of-00001.safetensors").exists():
                return child
    return snaps / "main"


OFFICIAL_DIR = _resolve_official_dir()


class TestPackManifest(unittest.TestCase):
    def test_binary_dynamo_header_matches_format_hpp_sizes(self) -> None:
        plan = DynamoWriterPlan()
        e1 = plan.add("embed.weight", DTypeId.U8, QuantKind.NONE, (3,), b"abc")
        e2 = plan.add("unembed.weight", DTypeId.P12_CODES, QuantKind.P12_LOSSLESS, (4, 12), b"\x01" * 16, aux=b"\x02" * 8)
        self.assertEqual(e1.data_offset % DYNAMO_TENSOR_ALIGN, 0)
        self.assertEqual(e2.data_offset % DYNAMO_TENSOR_ALIGN, 0)
        self.assertEqual(e2.aux_offset % DYNAMO_TENSOR_ALIGN, 0)
        self.assertEqual(len(e2.pack_desc()), DYNAMO_TENSOR_DESC_BYTES)

        cfg = {
            "model_type": "inkling2_loop",
            "text_config": {
                "vocab_size": 201024,
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "sliding_window": 1024,
                "sconv_kernel_size": 4,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "local_layer_ids": [i for i in range(24) if i not in (5, 11, 17, 23)],
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
            },
            "mtp_config": {"num_hidden_layers": 3, "intermediate_size": 9216, "markov_rank": 256, "local_layer_ids": [0, 2], "target_layer_ids": [5, 23, 41, 48]},
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "tiny.dynamo"
            write_dynamo_bundle(
                out,
                cfg=cfg,
                weight_tier=WeightTier.P12,
                draft_tier=DraftWeightTier.BF16,
                flags=BundleFlags.DEINTERLEAVED_W13 | BundleFlags.HAS_HEAD_SCREEN,
                plan=plan,
                metadata_json={"ok": True},
            )
            raw = out.read_bytes()
            self.assertGreaterEqual(len(raw), DYNAMO_HEADER_BYTES + 2 * DYNAMO_TENSOR_DESC_BYTES)
            magic, ver, hdr_sz, wt, dt, _res, flags, n_ten, desc_sz, tbl_off, tbl_b, j_off, j_b, d_off, d_b, tot = struct.unpack_from(
                "<8sIIBBHIIIQQQQQQQ", raw, 0
            )
            self.assertEqual(magic, DYNAMO_MAGIC)
            self.assertEqual(ver, 1)
            self.assertEqual(hdr_sz, DYNAMO_HEADER_BYTES)
            self.assertEqual(wt, int(WeightTier.P12))
            self.assertEqual(dt, int(DraftWeightTier.BF16))
            self.assertEqual(n_ten, 2)
            self.assertEqual(desc_sz, DYNAMO_TENSOR_DESC_BYTES)
            self.assertEqual(tbl_off, DYNAMO_HEADER_BYTES)
            self.assertEqual(d_off % DYNAMO_PAGE_ALIGN, 0)
            self.assertEqual(d_b % DYNAMO_PAGE_ALIGN, 0)
            self.assertEqual(tot, d_off + d_b)
            self.assertEqual(raw[d_off + e1.data_offset : d_off + e1.data_offset + 3], b"abc")
            self.assertEqual(raw[d_off + e2.aux_offset : d_off + e2.aux_offset + 8], b"\x02" * 8)

    def test_checkpoint_dry_run_sizes_monotonic(self) -> None:
        if not OFFICIAL_DIR.exists():
            self.skipTest("Official Inkling-2-Mini snapshot not present locally")
        s_native = plan_bundle_summary_from_checkpoint(OFFICIAL_DIR, tier="native")["estimated_data_bytes"]
        s_p12 = plan_bundle_summary_from_checkpoint(OFFICIAL_DIR, tier="p12")["estimated_data_bytes"]
        s_fp8 = plan_bundle_summary_from_checkpoint(OFFICIAL_DIR, tier="fp8_attn", draft_tier="fp8")["estimated_data_bytes"]
        s_turbo = plan_bundle_summary_from_checkpoint(OFFICIAL_DIR, tier="turbo", draft_tier="nvfp4_sidecar", coda_nvfp4=True)["estimated_data_bytes"]
        self.assertLess(s_p12, s_native)
        self.assertLess(s_fp8, s_p12)
        self.assertLess(s_turbo, s_fp8)

    def test_end_to_end_synthetic_pack_all_tiers(self) -> None:
        rng = np.random.default_rng(77)
        d, nh, nkvh, hd, dr, inter, n_exp, rank, v_real = 32, 4, 2, 16, 8, 32, 4, 8, 64
        # Force BF16 in synthetic safetensors? save_file uses uint16->view as BF16 via header rewrite or U16 accepted in test:
        # Test real HF BF16/F8_E4M3 decoding in dedicated test below; here patch synthetic header U16 -> BF16 after save_file!
        cfg = {
            "model_type": "inkling2_loop",
            "text_config": {
                "vocab_size": v_real, "hidden_size": d, "num_hidden_layers": 2,
                "num_attention_heads": nh, "num_key_value_heads": nkvh, "head_dim": hd,
                "d_rel": dr, "rel_extent": 32, "sliding_window": 32, "sconv_kernel_size": 4,
                "n_routed_experts": n_exp, "num_experts_per_tok": 2, "intermediate_size": inter,
                "local_layer_ids": [0], "loop_config": {"core_start": 0, "core_end": 1, "num_passes": 2, "gate_rank": 8},
            },
            "mtp_config": {"num_hidden_layers": 1, "intermediate_size": 32, "markov_rank": rank, "local_layer_ids": [0], "target_layer_ids": [0, 1, 1, 2]},
        }
        bf = lambda *sh: f32_to_bf16_u16(rng.normal(0.0, 0.05, size=sh).astype(np.float32))
        st = {
            "model.llm.embed.weight": bf(v_real, d),
            "model.llm.embed_norm.weight": bf(d),
            "model.llm.norm.weight": bf(d),
            "model.llm.unembed.weight": bf(v_real, d),
            "model.llm.attn_res.attn_queries.0": rng.normal(size=d).astype(np.float32),
            "model.llm.attn_res.mlp_queries.0": rng.normal(size=d).astype(np.float32),
            "model.llm.attn_res.mlp_queries.1": rng.normal(size=d).astype(np.float32),
            "model.llm.attn_res.output_query": rng.normal(size=d).astype(np.float32),
            "model.llm.middle_cycle_cross_pass_queries": rng.normal(size=(2, d)).astype(np.float32),
            "model.llm.middle_cycle_cross_pass_kv_queries": rng.normal(size=(2, d)).astype(np.float32),
        }
        for li in range(2):
            lp = f"model.llm.layers.{li}"
            # Inject strong channel-0 dynamic-range spike and distinct subtensor scales to stress AWQ + amax[4].
            wq_f = rng.normal(0.0, 0.25, size=(nh * hd, d)).astype(np.float32)
            wq_f[:, 0] *= 8.0
            wr_f = rng.normal(0.0, 0.05, size=(nh * dr, d)).astype(np.float32)
            wr_f[:, 0] *= 6.0
            sk_f = rng.normal(0.0, 0.04, size=(nh, d)).astype(np.float32)
            sk_f[:, 0] *= 6.0
            st[f"{lp}.attn.wq_du.weight"] = f32_to_bf16_u16(wq_f)
            st[f"{lp}.attn.wr_du.weight"] = f32_to_bf16_u16(wr_f)
            st[f"{lp}.attn.gate_attn.weight"] = bf(nh * hd, d)
            st[f"{lp}.attn.attn_sink_proj.weight"] = f32_to_bf16_u16(sk_f)
            st[f"{lp}.attn.wk_dv.weight"] = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(nkvh * hd, d)).astype(np.float32))
            st[f"{lp}.attn.wv_dv.weight"] = bf(nkvh * hd, d)
            st[f"{lp}.attn.wo_ud.weight"] = bf(d, nh * hd)
            st[f"{lp}.attn.q_l2_clip.scale"] = bf(nh, hd)
            st[f"{lp}.attn.rel_l2_clip.scale"] = bf(nh, dr)
            st[f"{lp}.attn.rel_logits_proj.proj"] = bf(dr, 32)
            st[f"{lp}.attn_sconv.weight"] = bf(d, 1, 4)
            st[f"{lp}.mlp_sconv.weight"] = bf(d, 1, 4)
            st[f"{lp}.mlp_norm.weight"] = bf(d)
            st[f"{lp}.mlp.gate.weight"] = bf(n_exp, d)
            st[f"{lp}.mlp.gate.bias"] = rng.normal(size=n_exp).astype(np.float32)
            if li == 0:
                st[f"{lp}.attn_norm.weight"] = bf(d)
                st[f"{lp}.attn.k_sconv.weight"] = bf(nkvh * hd, 1, 4)
                st[f"{lp}.attn.v_sconv.weight"] = bf(nkvh * hd, 1, 4)
                for sname in ("attn", "k", "v", "mlp"):
                    st[f"{lp}.controllers.{sname}.down_weight"] = bf(8, 2 * d)
                    st[f"{lp}.controllers.{sname}.gain_weight"] = bf(d, 8)
                    st[f"{lp}.controllers.{sname}.forget_weight"] = bf(d, 8)
                st[f"{lp}.mlp.experts.w13_weight"] = rng.integers(0, 255, size=(n_exp, 2 * inter, d // 2), dtype=np.uint8)
                st[f"{lp}.mlp.experts.w13_weight_scale"] = rng.integers(10, 60, size=(n_exp, 2 * inter, d // 16), dtype=np.uint8)
                st[f"{lp}.mlp.experts.w13_weight_amax"] = np.ones(n_exp, dtype=np.float32)
                st[f"{lp}.mlp.experts.w2_weight"] = rng.integers(0, 255, size=(n_exp, d, inter // 2), dtype=np.uint8)
                st[f"{lp}.mlp.experts.w2_weight_scale"] = rng.integers(10, 60, size=(n_exp, d, inter // 16), dtype=np.uint8)
                st[f"{lp}.mlp.experts.w2_weight_amax"] = np.ones(n_exp, dtype=np.float32)
            else:
                for qkv in ("q", "k", "v"):
                    st[f"{lp}.{qkv}_input_norm.weight"] = bf(d)
                st[f"{lp}.attn.k_sconv.static_w"] = bf(4, nkvh * hd)
                st[f"{lp}.attn.v_sconv.static_w"] = bf(4, nkvh * hd)
                st[f"{lp}.attn.k_sconv.weight_proj"] = bf(nkvh * 4, d)
                st[f"{lp}.attn.v_sconv.weight_proj"] = bf(nkvh * 4, d)
                st[f"{lp}.mlp.experts.w13_weight"] = rng.integers(0, 120, size=(n_exp, 2 * inter, d), dtype=np.uint8)
                st[f"{lp}.mlp.experts.w13_weight_scale"] = np.full((n_exp, 2 * inter, d // 32), 127, dtype=np.uint8)
                st[f"{lp}.mlp.experts.w2_weight"] = rng.integers(0, 120, size=(n_exp, d, inter), dtype=np.uint8)
                st[f"{lp}.mlp.experts.w2_weight_scale"] = np.full((n_exp, d, inter // 32), 127, dtype=np.uint8)
        mtp = {
            "fuse_weight": bf(1, 4),
            "mask_embed": bf(d),
            "norm.weight": bf(d),
            "markov_head.dflare_norm.weight": bf(d),
            "markov_head.hidden_out.weight": bf(d, rank),
            "markov_head.hidden_out.bias": bf(d),
            "markov_head.markov_w1.weight": bf(v_real, rank),
            "markov_head.rnn_proj.weight": bf(3 * rank, 2 * rank + 2 * d),
            "markov_head.rnn_proj.bias": bf(3 * rank),
            "layers.0.input_layernorm.weight": bf(d),
            "layers.0.post_attention_layernorm.weight": bf(d),
            "layers.0.dflare_norm.weight": bf(d),
            "layers.0.self_attn.q_norm.weight": bf(hd),
            "layers.0.self_attn.k_norm.weight": bf(hd),
            "layers.0.self_attn.k_norm_ctx.weight": bf(hd),
            "layers.0.self_attn.q_proj.weight": bf(nh * hd, d),
            "layers.0.self_attn.k_proj.weight": bf(nkvh * hd, d),
            "layers.0.self_attn.v_proj.weight": bf(nkvh * hd, d),
            "layers.0.self_attn.k_proj_ctx.weight": bf(nkvh * hd, d),
            "layers.0.self_attn.v_proj_ctx.weight": bf(nkvh * hd, d),
            "layers.0.self_attn.o_proj.weight": bf(d, nh * hd),
            "layers.0.mlp.gate_proj.weight": bf(32, d),
            "layers.0.mlp.up_proj.weight": bf(32, d),
            "layers.0.mlp.down_proj.weight": bf(d, 32),
        }
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            (mdir / "config.json").write_text(json.dumps(cfg))
            save_file(st, mdir / "model-00001-of-00001.safetensors")
            save_file(mtp, mdir / "mtp.safetensors")
            for tier, dtier, coda in [
                ("native", "bf16", False),
                ("p12", "bf16", False),
                ("fp8_attn", "fp8", False),
                ("turbo", "nvfp4_sidecar", True),
            ]:
                out = mdir / f"{tier}.dynamo"
                pack_checkpoint_to_dynamo(mdir, out, tier=tier, draft_tier=dtier, coda_nvfp4=coda, unpadded_vocab=v_real)
                raw = out.read_bytes()
                self.assertEqual(raw[:8], DYNAMO_MAGIC)
                _, _, _, wt_out, dt_out, _, fl_out, n_ten, _, tbl_off, _, _, _, d_off, d_b, tot = struct.unpack_from(
                    "<8sIIBBHIIIQQQQQQQ", raw, 0
                )
                self.assertEqual(d_off % DYNAMO_PAGE_ALIGN, 0)
                self.assertEqual(tot, d_off + d_b)
                self.assertTrue(bool(fl_out & BundleFlags.LAG_MAJOR_SCONV))
                # Parse tensor descriptor table and verify lag-major sconv, HeadScreen, AWQ wr/sink, and MTP NVFP4 layout.
                descs: dict[str, tuple[int, int, tuple[int, ...], int, int, int, int, float]] = {}
                for ti in range(n_ten):
                    chunk = raw[tbl_off + ti * DYNAMO_TENSOR_DESC_BYTES : tbl_off + (ti + 1) * DYNAMO_TENSOR_DESC_BYTES]
                    (
                        name_b, dt_id, qk_id, ndim, _, _, s0, s1, s2, s3,
                        doff, blen, aux_off, aux_len, sc_scale,
                    ) = struct.unpack_from(f"<{DYNAMO_NAME_MAX}sHHBBH4Q4Qf", chunk, 0)
                    tname = name_b.split(b"\x00", 1)[0].decode("utf-8")
                    descs[tname] = (dt_id, qk_id, (s0, s1, s2, s3)[:ndim], doff, blen, aux_off, aux_len, sc_scale)
                for sconv_k, src_arr in [
                    ("layers.0.attn.k_sconv", st["model.llm.layers.0.attn.k_sconv.weight"][:, 0, :]),
                    ("layers.0.attn.v_sconv", st["model.llm.layers.0.attn.v_sconv.weight"][:, 0, :]),
                    ("layers.0.attn_sconv", st["model.llm.layers.0.attn_sconv.weight"][:, 0, :]),
                    ("layers.1.mlp_sconv", st["model.llm.layers.1.mlp_sconv.weight"][:, 0, :]),
                ]:
                    dt_id, _, sh, doff, blen, _, _, _ = descs[sconv_k]
                    self.assertEqual(dt_id, int(DTypeId.BF16))
                    self.assertEqual(sh, (4, src_arr.shape[0]))
                    got_sc = np.frombuffer(raw, dtype="<u2", count=blen // 2, offset=d_off + doff).reshape(sh)
                    np.testing.assert_array_equal(got_sc[0], src_arr[:, 3])
                    np.testing.assert_array_equal(got_sc[3], src_arr[:, 0])
                self.assertEqual(descs["layers.1.attn.k_sconv_static"][2], (4, nkvh * hd))
                if tier in ("p12", "fp8_attn"):
                    self.assertTrue(bool(fl_out & BundleFlags.HAS_HEAD_SCREEN))
                    self.assertIn("unembed.screen_fp8", descs)
                    self.assertEqual(descs["unembed.weight"][0], int(DTypeId.P12_CODES))
                if tier == "turbo":
                    self.assertFalse(bool(fl_out & BundleFlags.HAS_HEAD_SCREEN))
                    self.assertTrue(bool(fl_out & BundleFlags.CODA_NVFP4))
                    self.assertTrue(bool(fl_out & BundleFlags.AWQ_FOLDED_INTO_NORM))

                    # Regression: `in_proj_main.amax` stores 4 distinct per-subtensor amaxes (not np.full).
                    _, _, am_sh, am_off, am_len, _, _, am_sc = descs["layers.0.attn.in_proj_main.amax"]
                    self.assertEqual(am_sh, (4,))
                    self.assertAlmostEqual(am_sc, 2688.0)
                    am_vals = np.frombuffer(raw, dtype="<f4", count=am_len // 4, offset=d_off + am_off)
                    self.assertGreater(float(am_vals[0]), float(am_vals[2]) * 2.0)

                    # Regression: AWQ norm folding must preserve `wr_du` and `sink_proj` linear output (`norm' @ W'`).
                    x_probe = rng.normal(0.0, 1.0, size=(3, d)).astype(np.float32)
                    n_dt, _, n_sh, n_off, n_len, _, _, _ = descs["layers.0.attn.norm"]
                    self.assertEqual(n_dt, int(DTypeId.BF16))
                    norm_folded = bf16_u16_to_f32(
                        np.frombuffer(raw, dtype="<u2", count=n_len // 2, offset=d_off + n_off).reshape(n_sh)
                    )
                    norm_orig = bf16_u16_to_f32(st["model.llm.layers.0.attn_norm.weight"])
                    for t_name, orig_src in [
                        ("layers.0.attn.wr_du.weight", "model.llm.layers.0.attn.wr_du.weight"),
                        ("layers.0.attn.sink_proj.weight", "model.llm.layers.0.attn.attn_sink_proj.weight"),
                    ]:
                        _, _, w_sh, w_off, w_len, ax_off, ax_len, _ = descs[t_name]
                        wq_u8 = np.frombuffer(raw, dtype="u1", count=w_len, offset=d_off + w_off).reshape(w_sh)
                        wsc_f = np.frombuffer(raw, dtype="<f4", count=ax_len // 4, offset=d_off + ax_off)
                        w_eff = dequant_fp8_per_row(wq_u8, wsc_f)
                        y_got = (x_probe * norm_folded) @ w_eff.T
                        y_ref = (x_probe * norm_orig) @ bf16_u16_to_f32(st[orig_src]).T
                        rel_err = float(np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref))
                        self.assertLess(rel_err, 0.08)

                    # Regression: `mtp.layers.*` NVFP4 sidecar uses uniform .weight/.scale/.amax (`scalar_scale=2688.0`).
                    for sub in ("attn.qkv", "attn.ctx_kv", "attn.o_proj", "mlp.gate_up", "mlp.down"):
                        w_desc = descs[f"mtp.layers.0.{sub}.weight"]
                        s_desc = descs[f"mtp.layers.0.{sub}.scale"]
                        a_desc = descs[f"mtp.layers.0.{sub}.amax"]
                        self.assertEqual(w_desc[0], int(DTypeId.FP4_E2M1_PACKED))
                        self.assertEqual(w_desc[6], 0)  # no `aux` embedded scales
                        self.assertAlmostEqual(w_desc[7], 1.0)
                        self.assertEqual(s_desc[0], int(DTypeId.FP8_E4M3))
                        self.assertEqual(a_desc[0], int(DTypeId.F32))
                        self.assertEqual(a_desc[2], (1,))
                        self.assertAlmostEqual(a_desc[7], 2688.0)

    def test_real_checkpoint_reader_handles_bf16_and_fp8(self) -> None:
        if not OFFICIAL_DIR.exists():
            self.skipTest("Official Inkling-2-Mini snapshot not present locally")
        with SafeTensorReader(OFFICIAL_DIR / "model-00001-of-00001.safetensors") as r:
            emb_norm = r.get_bf16_u16("model.llm.embed_norm.weight")
            self.assertEqual(emb_norm.shape, (2304,))
            self.assertEqual(emb_norm.dtype, np.uint16)
            sc = r.get_tensor("model.llm.layers.0.mlp.experts.w2_weight_scale")
            self.assertEqual(sc.dtype, np.uint8)
            self.assertEqual(sc.shape, (128, 2304, 72))
            mx = r.get_tensor("model.llm.layers.20.mlp.experts.w2_weight")
            self.assertEqual(mx.dtype, np.uint8)
            self.assertEqual(mx.shape, (128, 2304, 1152))
            rb = r.get_f32("model.llm.layers.0.mlp.gate.bias")
            self.assertEqual(rb.dtype, np.float32)
            self.assertEqual(rb.shape, (128,))
        with SafeTensorReader(OFFICIAL_DIR / "mtp.safetensors") as mr:
            fw = mr.get_bf16_u16("fuse_weight")
            self.assertEqual(fw.shape, (4, 4))


if __name__ == "__main__":
    unittest.main()
