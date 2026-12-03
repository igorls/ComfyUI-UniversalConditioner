"""Unit tests for Universal Conditioner (encoder, projector, seq_connector, ridge_math, eval_speech_wer)."""

import http.server
import json
import os
import struct
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import torch
    from safetensors.torch import save_file

    import encoder
    import projector
    import seq_connector
    from tools import eval_speech_wer
    from tools import ridge_math
except ImportError:
    torch = None


def _pack_response(meta, tensor_bf16):
    header = json.dumps(meta).encode("utf-8")
    raw_bytes = tensor_bf16.contiguous().view(torch.uint16).cpu().numpy().tobytes()
    return struct.pack("<Q", len(header)) + header + raw_bytes


@unittest.skipIf(torch is None, "needs torch")
class UniversalConditionerTest(unittest.TestCase):
    def test_decode_hidden_response_and_token_tags(self):
        torch.manual_seed(42)
        h = torch.randn(4, 16, dtype=torch.bfloat16)
        meta = {
            "model": "qwen3.8-27b",
            "seq_len": 4,
            "hidden_size": 16,
            "dtype": "bf16",
            "layer": 48,
            "token_types": [0, 1, 1, 0],
        }
        parsed_meta, tensor = encoder.decode_hidden_response(_pack_response(meta, h))
        self.assertEqual(parsed_meta["layer"], 48)
        self.assertEqual(tuple(tensor.shape), (1, 4, 16))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.allclose(tensor[0], h.float(), atol=1e-4))
        tags = encoder.token_tags_from_types(4, parsed_meta["token_types"])
        self.assertEqual(tags.tolist(), [0, 0, 0, 0])
        toks = ["a", "<|vision_start|>", "<|image_pad|>", "<|image_pad|>", "<|vision_end|>", "b"]
        tags2 = encoder.token_tags_from_types(6, [0, 0, 1, 1, 0, 0], toks)
        self.assertEqual(tags2.tolist(), [1, 0, 0, 0, 0, 1])

    def test_dual_modality_projection_routes_vision_and_text_separately(self):
        d = 8
        proj = {
            "tap": 51,
            "W": torch.eye(d),
            "mean_in": torch.zeros(d),
            "std_in": torch.ones(d),
            "mean_out": torch.zeros(d),
            "std_out": torch.ones(d),
            "sink_out": torch.full((d,), 9.0),
            "W_vis": torch.eye(d) * 2.0,
            "mean_in_vis": torch.zeros(d),
            "std_in_vis": torch.ones(d),
            "mean_out_vis": torch.zeros(d),
            "std_out_vis": torch.ones(d),
        }
        h = torch.ones(1, 4, d)
        tags = torch.tensor([1, 0, 0, 1], dtype=torch.long)
        out = encoder.project_with_modality(h, proj, tags, {})
        self.assertTrue(torch.allclose(out[0, 0], torch.full((d,), 9.0)))
        self.assertTrue(torch.allclose(out[0, 1], torch.full((d,), 2.0)))
        self.assertTrue(torch.allclose(out[0, 2], torch.full((d,), 2.0)))
        self.assertTrue(torch.allclose(out[0, 3], torch.full((d,), 1.0)))

    def test_find_user_span_strips_qwen_chat_wrapper(self):
        toks = ["<|im_start|>", "user", "\n", "red", " car", "<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"]
        self.assertEqual(encoder.find_user_span(toks, len(toks)), (3, 5))
        merged = ["<|im_start|>", "user\n", "red", " car", "<|im_end|>"]
        self.assertEqual(encoder.find_user_span(merged, len(merged)), (2, 4))
        raw = ["red", " car"]
        self.assertEqual(encoder.find_user_span(raw, len(raw)), (0, 2))

    def test_find_qi21_span_drops_system_and_trailing_think(self):
        toks = [
            "<|im_start|>", "system", "\n", "Comprehend", "<|im_end|>", "\n",
            "<|im_start|>", "user", "\n", "a", " cat", "<|im_end|>", "\n",
            "<|im_start|>", "assistant", "\n", "<think>", "\n\n", "</think>", "\n\n",
        ]
        self.assertEqual(encoder.find_qi21_span(toks, len(toks)), (6, 16))
        self.assertEqual(
            toks[6:16],
            ["<|im_start|>", "user", "\n", "a", " cat", "<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"],
        )

    def test_build_parts_text_and_reference_images(self):
        img = torch.zeros(1, 16, 16, 3)
        parts = encoder.build_parts(
            "a cat on a rooftop",
            minimax_ref_items=[{"type": "image", "data": img}, {"type": "audio"}],
        )
        self.assertEqual([p["type"] for p in parts], ["text", "image_url", "text"])
        self.assertEqual(parts[0]["text"], "<Picture 1>: ")
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(parts[2]["text"], "<Audio 1>: a cat on a rooftop")

    def test_remote_clip_roundtrip_and_optional_projection(self):
        seen = {}
        expected = torch.arange(3 * 8, dtype=torch.float32).view(3, 8).to(torch.bfloat16)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                seen["path"] = self.path
                seen["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                meta = {
                    "model": "qwen3.8-27b",
                    "seq_len": 3,
                    "hidden_size": 8,
                    "dtype": "bf16",
                    "layer": seen["body"].get("layer"),
                    "token_types": [0, 0, 0],
                    "prefill_ms": 1.5,
                }
                body = _pack_response(meta, expected)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = "http://127.0.0.1:%d" % port
            clip = encoder.UniCondRemoteCLIP(url=url, model="qwen3.8-27b", layer=48)
            tokens = clip.tokenize("hello world")
            scheduled = clip.encode_from_tokens_scheduled(tokens)
            cond, extra = scheduled[0]
            self.assertEqual(seen["path"], "/v1/hidden_states")
            self.assertEqual(seen["body"]["layer"], 48)
            self.assertEqual(tuple(cond.shape), (1, 3, 8))
            self.assertTrue(torch.allclose(cond[0].cpu(), expected.float(), atol=1e-4))
            self.assertEqual(extra["minimax_token_tags"].tolist(), [1, 1, 1])

            with tempfile.TemporaryDirectory() as folder:
                proj_path = os.path.join(folder, "id.safetensors")
                save_file(
                    {
                        "W": torch.eye(8),
                        "mean_in": torch.zeros(8),
                        "std_in": torch.ones(8),
                        "mean_out": torch.zeros(8),
                        "std_out": torch.ones(8),
                    },
                    proj_path,
                    metadata={"tap": "40"},
                )
                pclip = encoder.UniCondRemoteCLIP(url=url, layer=-1, adapter_path=proj_path)
                pcond = pclip.encode("projected")
                self.assertEqual(seen["body"]["layer"], 40)
                self.assertTrue(torch.allclose(pcond[0].cpu(), expected.float(), atol=1e-4))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_decode_multilayer_hidden_response(self):
        torch.manual_seed(7)
        h = torch.randn(5, 3, 8, dtype=torch.bfloat16)
        meta = {
            "model": "qwen3.8-27b",
            "seq_len": 5,
            "num_layers": 3,
            "hidden_size": 8,
            "dtype": "bf16",
            "layers": [-2, 15, 63],
            "token_types": [0, 0, 0, 0, 0],
        }
        parsed, tensor = encoder.decode_hidden_response(_pack_response(meta, h))
        self.assertEqual(parsed["layers"], [-2, 15, 63])
        self.assertEqual(tuple(tensor.shape), (1, 5, 24))
        self.assertTrue(torch.allclose(tensor[0], h.view(5, 24).float(), atol=1e-4))

    def test_seq_connector_padding_invariance_and_safetensors_roundtrip(self):
        torch.manual_seed(11)
        d_in, d_out = 24, 16
        net = seq_connector.BidirectionalSeqConnector(
            d_in=d_in, d_out=d_out, d_model=32, n_layers=2, n_heads=4, ffn_mult=2, conv_kernel=5, dropout=0.0
        )
        net.eval()
        x = torch.randn(1, 5, d_in)
        self.assertTrue(torch.allclose(net(x), torch.zeros(1, 5, d_out)))
        torch.nn.init.normal_(net.out_proj.weight, std=0.1)
        torch.nn.init.normal_(net.out_proj.bias, std=0.1)
        y_single = net(x)
        x_pad = torch.zeros(2, 9, d_in)
        x_pad[0, :5] = x[0]
        x_pad[0, 5:] = 999.0
        x_pad[1, :3] = torch.randn(3, d_in)
        mask = torch.zeros(2, 9, dtype=torch.bool)
        mask[0, :5] = True
        mask[1, :3] = True
        y_pad = net(x_pad, valid_mask=mask)
        self.assertTrue(torch.allclose(y_pad[0, :5], y_single[0], atol=1e-5))
        self.assertTrue(torch.allclose(y_pad[0, 5:], torch.zeros(4, d_out), atol=1e-6))

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "seq_test.safetensors")
            tensors = {
                "W": torch.zeros(d_in, d_out, dtype=torch.float16),
                "mean_in": torch.zeros(d_in, dtype=torch.float16),
                "std_in": torch.ones(d_in, dtype=torch.float16),
                "mean_out": torch.zeros(d_out, dtype=torch.float16),
                "std_out": torch.ones(d_out, dtype=torch.float16),
            }
            tensors.update(seq_connector.state_dict_prefixed(net, dtype=torch.float32))
            meta = {
                "tap": "63",
                "layers": json.dumps([-2, 15, 63]),
                "seq_config": json.dumps(net.config),
                "target_profile": "qwen_image_21",
            }
            save_file(tensors, path, metadata=meta)
            proj = projector.load_projection(path)
            out = projector.project(x, proj, {})
            self.assertTrue(torch.allclose(out, y_single, atol=1e-4))

    def test_unpack_by_spans_with_info_returns_exact_split_metadata(self):
        # N:1 collapse ([2, 1] -> [3]), 1:1 exact ([3] -> [3]), 1:3 split ([9] -> [4, 2, 3])
        src_h = torch.tensor(
            [[1.0, 0.0], [3.0, 0.0], [10.0, 20.0], [50.0, 60.0]], dtype=torch.float32
        )
        out, sp, sl, non1 = encoder.unpack_by_spans_with_info(src_h, [2, 1, 3, 9], [3, 3, 4, 2, 3], n_to_1="last")
        self.assertEqual(tuple(out.shape), (5, 2))
        self.assertTrue(torch.allclose(out[0], torch.tensor([3.0, 0.0])))
        self.assertTrue(torch.allclose(out[1], torch.tensor([10.0, 20.0])))
        self.assertTrue(torch.allclose(out[2], torch.tensor([50.0, 60.0])))
        self.assertTrue(torch.allclose(out[3], torch.tensor([50.0, 60.0])))
        self.assertTrue(torch.allclose(out[4], torch.tensor([50.0, 60.0])))
        self.assertEqual(sp.tolist(), [0, 0, 1, 2, 3])
        self.assertEqual(sl.tolist(), [0, 0, 3, 3, 3])
        self.assertEqual(non1.tolist(), [True, False, True, True, True])

    def test_seq_connector_split_embeddings_differentiate_subtokens_and_preserve_1to1(self):
        torch.manual_seed(31)
        d = 16
        net = seq_connector.BidirectionalSeqConnector(
            d_in=d, d_out=d, d_model=32, n_layers=1, n_heads=4, ffn_mult=2, conv_kernel=5, dropout=0.0,
            use_split_emb=True,
        )
        self.assertEqual(net.sub_pos_emb.padding_idx, 0)
        self.assertEqual(net.sub_len_emb.padding_idx, 0)
        # Zero-init starts identically at zero
        x = torch.randn(1, 4, d)
        sp = torch.tensor([[0, 1, 2, 3]])
        sl = torch.tensor([[0, 3, 3, 3]])
        net.eval()
        self.assertTrue(torch.allclose(net(x, split_pos=sp, split_len=sl), torch.zeros(1, 4, d)))

        # Activate split embeddings + out_proj: duplicated rows with distinct split_pos produce distinct outputs
        torch.nn.init.normal_(net.out_proj.weight, std=0.2)
        with torch.no_grad():
            net.sub_pos_emb.weight[1:].normal_(std=0.5)
            net.sub_len_emb.weight[1:].normal_(std=0.5)
        dup_x = torch.ones(1, 4, d)
        y_split = net(dup_x, split_pos=sp, split_len=sl)
        self.assertFalse(torch.allclose(y_split[0, 1], y_split[0, 2], atol=1e-4))
        self.assertFalse(torch.allclose(y_split[0, 2], y_split[0, 3], atol=1e-4))
        # When split_pos=0, split_len=0 everywhere, output equals calling without split args
        y_zero_a = net(dup_x, split_pos=torch.zeros_like(sp), split_len=torch.zeros_like(sl))
        y_zero_b = net(dup_x)
        self.assertTrue(torch.allclose(y_zero_a, y_zero_b, atol=1e-5))

    def test_base_plus_emb_projection_and_post_standardization_masking(self):
        torch.manual_seed(43)
        d_out = 8
        d_in = 24  # 16 main + 8 target_emb
        net = seq_connector.BidirectionalSeqConnector(
            d_in=2 * d_out, d_out=d_out, d_model=32, n_layers=1, n_heads=4, ffn_mult=2, conv_kernel=5, dropout=0.0,
            use_split_emb=True,
        )
        torch.nn.init.normal_(net.out_proj.weight, std=0.1)
        with torch.no_grad():
            net.sub_pos_emb.weight[1:].normal_(std=0.3)
            net.sub_len_emb.weight[1:].normal_(std=0.3)
        net.eval()

        proj = {
            "tap": 51,
            "W": torch.zeros(d_in, d_out),
            "mean_in": torch.full((d_in,), 3.0),  # non-zero mean tests post-standardization zeroing on masked gaps!
            "std_in": torch.full((d_in,), 2.0),
            "mean_out": torch.zeros(d_out),
            "std_out": torch.ones(d_out),
            "sink_out": torch.full((d_out,), 11.0),
            "W_vis": torch.eye(16, d_out),
            "mean_in_vis": torch.zeros(16),
            "std_in_vis": torch.ones(16),
            "mean_out_vis": torch.zeros(d_out),
            "std_out_vis": torch.ones(d_out),
            "seq_input": "base_plus_emb",
            "seq_config": json.dumps(net.config),
        }
        proj.update(seq_connector.state_dict_prefixed(net, dtype=torch.float32))

        tags = torch.tensor([1, 1, 0, 0, 1, 1], dtype=torch.long)
        sp = torch.tensor([[0, 0, 0, 0, 1, 2]])
        sl = torch.tensor([[0, 0, 0, 0, 2, 2]])
        h1 = torch.randn(1, 6, d_in)
        h2 = h1.clone()
        h2[0, 2:4] = 9999.0  # mutating vision gap slots must NOT bleed into text tokens via non-zero mean_in!
        y1 = encoder.project_with_modality(h1, proj, tags, {}, split_pos=sp, split_len=sl)
        y2 = encoder.project_with_modality(h2, proj, tags, {}, split_pos=sp, split_len=sl)
        self.assertTrue(torch.allclose(y1[0, 0], torch.full((d_out,), 11.0)))
        self.assertTrue(torch.allclose(y1[0, tags == 1], y2[0, tags == 1], atol=1e-5))

        # Mutating target_emb tail (last d_out channels) changes base_plus_emb output even though W=0
        h3 = h1.clone()
        h3[0, 4, -d_out:] += 5.0
        y3 = encoder.project_with_modality(h3, proj, tags, {}, split_pos=sp, split_len=sl)
        self.assertFalse(torch.allclose(y1[0, 4], y3[0, 4], atol=1e-4))

    def test_seq_connector_with_sink_excludes_token_zero(self):
        torch.manual_seed(19)
        d = 16
        net = seq_connector.BidirectionalSeqConnector(
            d_in=d, d_out=d, d_model=32, n_layers=1, n_heads=4, ffn_mult=2, conv_kernel=5, dropout=0.0
        )
        torch.nn.init.normal_(net.out_proj.weight, std=0.1)
        torch.nn.init.normal_(net.out_proj.bias, std=0.1)
        net.eval()
        proj = {
            "tap": 51,
            "W": torch.eye(d),
            "mean_in": torch.zeros(d),
            "std_in": torch.ones(d),
            "mean_out": torch.zeros(d),
            "std_out": torch.ones(d),
            "sink_out": torch.full((d,), 77.0),
            "seq_input": "base",
            "seq_config": json.dumps(net.config),
        }
        proj.update(seq_connector.state_dict_prefixed(net, dtype=torch.float32))
        x1 = torch.randn(1, 6, d)
        x2 = x1.clone()
        x2[0, 0] = 9999.0
        o1 = projector.project(x1, proj, {})
        o2 = projector.project(x2, proj, {})
        self.assertEqual(tuple(o1.shape), (1, 6, d))
        self.assertTrue(torch.allclose(o1[0, 0], torch.full((d,), 77.0)))
        self.assertTrue(torch.allclose(o1[0, 1:], o2[0, 1:], atol=1e-5))

    def test_clamp_bounds_applied_before_sink_override(self):
        d = 4
        proj = {
            "tap": 51,
            "W": torch.eye(d),
            "mean_in": torch.zeros(d),
            "std_in": torch.ones(d),
            "mean_out": torch.zeros(d),
            "std_out": torch.ones(d),
            "clamp_lo": torch.full((d,), -2.0),
            "clamp_hi": torch.full((d,), 2.0),
            "sink_out": torch.full((d,), 50.0),
        }
        h = torch.tensor([[[10.0, 10.0, 10.0, 10.0], [9.0, -9.0, 0.5, 1.5]]])
        out = projector.project(h, proj, {})
        self.assertTrue(torch.allclose(out[0, 0], torch.full((d,), 50.0)))
        self.assertTrue(torch.allclose(out[0, 1], torch.tensor([2.0, -2.0, 0.5, 1.5])))

    def test_qi21_build_parts_multi_image_spacing_and_empty_prompt(self):
        img = torch.zeros(1, 16, 16, 3)
        p1 = encoder.build_parts("replace X with Y", images=[img], picture_label="<image%d>")
        self.assertEqual([p["type"] for p in p1], ["text", "image_url", "text"])
        self.assertEqual(p1[0]["text"], "<image1>")
        self.assertEqual(p1[2]["text"], "replace X with Y")

        p2 = encoder.build_parts("combine them", images=[img, img], picture_label="<image%d>")
        self.assertEqual([p["type"] for p in p2], ["text", "image_url", "text", "image_url", "text"])
        self.assertEqual(p2[0]["text"], "<image1>")
        self.assertEqual(p2[2]["text"], " <image2>")
        self.assertEqual(p2[4]["text"], "combine them")

        p_empty = encoder.build_parts("", images=[img], picture_label="<image%d>")
        self.assertEqual([p["type"] for p in p_empty], ["text", "image_url"])
        self.assertEqual(p_empty[0]["text"], "<image1>")

    def test_ridge_math_cholesky_matches_fp64_reference(self):
        torch.manual_seed(99)
        X = torch.randn(128, 32)
        W_true = torch.randn(32, 12)
        Y = X @ W_true + 0.05 * torch.randn(128, 12)
        xtx, xty, _, _, _, _ = ridge_math.compute_gram(X, Y, device="cpu")
        W_fast = ridge_math.solve_block_ridge(xtx, xty, d_main=24, lam_main=10.0, lam_emb=2.0, device="cpu")
        reg = torch.full((32,), 10.0, dtype=torch.float64)
        reg[24:] = 2.0
        A = xtx.clone()
        A.diagonal().add_(reg)
        W_ref = torch.linalg.solve(A, xty).float()
        rel_err = (W_fast - W_ref).norm() / W_ref.norm().clamp(min=1e-6)
        self.assertLess(rel_err.item(), 1e-5)

    def test_eval_speech_wer_and_cer_scoring(self):
        metric, rate, edits, ref_len, _, _ = eval_speech_wer.compute_error_rate(
            "¡Qué alegría volver a verte!", "Qué lagría volver a verte", language="es"
        )
        self.assertEqual(metric, "wer")
        self.assertEqual(edits, 1)

        import tempfile
        import wave
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            wp = os.path.join(td, "tone_24k.wav")
            sr = 24000
            samples = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr // 2) / sr) * 32767.0).astype(np.int16)
            with wave.open(wp, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())
            audio_16k = eval_speech_wer._load_wav_16k(wp)
            self.assertEqual(audio_16k.dtype, np.float32)
            self.assertEqual(audio_16k.shape[0], 8000)
            self.assertLessEqual(float(np.abs(audio_16k).max()), 0.3)
        self.assertEqual(ref_len, 5)
        self.assertAlmostEqual(rate, 0.2, places=4)

        metric_ja, rate_ja, edits_ja, ref_len_ja, _, _ = eval_speech_wer.compute_error_rate(
            "京都の朝、おいしい緑茶を用意しました。", "京都の朝おいしい緑茶を用意しました", language="ja"
        )
        self.assertEqual(metric_ja, "cer")
        self.assertEqual(edits_ja, 0)
        self.assertEqual(rate_ja, 0.0)
        self.assertEqual(ref_len_ja, 17)

    def test_api_key_reads_from_env_var_not_node_input(self):
        seen_auth = {}
        expected = torch.ones(2, 8, dtype=torch.bfloat16)

        class AuthHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                seen_auth["auth"] = self.headers.get("Authorization")
                meta = {"model": "m", "seq_len": 2, "hidden_size": 8, "dtype": "bf16", "token_types": [0, 0]}
                body = _pack_response(meta, expected)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), AuthHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        prev = os.environ.get(encoder.API_KEY_ENV)
        try:
            os.environ[encoder.API_KEY_ENV] = "test-secret-token"
            clip = encoder.load(url="http://127.0.0.1:%d" % port)
            clip.encode("hi")
            self.assertEqual(seen_auth["auth"], "Bearer test-secret-token")
        finally:
            if prev is None:
                os.environ.pop(encoder.API_KEY_ENV, None)
            else:
                os.environ[encoder.API_KEY_ENV] = prev
            srv.shutdown()
            srv.server_close()

        # Verify nodes.py source does not expose an api_key input on the ComfyUI node
        with open(os.path.join(ROOT, "nodes.py"), "r", encoding="utf-8") as f:
            nodes_src = f.read()
        self.assertNotIn("api_key", nodes_src)

    def test_calibration_cache_loads_with_weights_only_true(self):
        blob = {
            "layers": [-2, 15, 43, 51, 59],
            "text_seqs": [
                {
                    "x": torch.randn(4, 16, dtype=torch.bfloat16),
                    "y": torch.randn(4, 8, dtype=torch.bfloat16),
                    "typo": torch.tensor([False, True, True, False]),
                    "valid": torch.tensor([True, True, True, True]),
                    "split_pos": torch.tensor([0, 1, 2, 0], dtype=torch.uint8),
                    "split_len": torch.tensor([0, 2, 2, 0], dtype=torch.uint8),
                    "non_1to1": torch.tensor([False, True, True, False]),
                    "token_texts": ["a", "b", "c", "d"],
                    "prompt": "abcd",
                    "prompt_idx": 0,
                }
            ],
            "vis": (torch.empty(0, 8, dtype=torch.bfloat16), torch.empty(0, 8, dtype=torch.bfloat16), torch.empty(0, dtype=torch.long), 0),
            "ref_text_seqs": [],
            "sink_out": torch.zeros(8, dtype=torch.float32),
        }
        with tempfile.TemporaryDirectory() as folder:
            p = os.path.join(folder, "cache.pt")
            torch.save(blob, p)
            loaded = torch.load(p, weights_only=True)
            self.assertEqual(loaded["layers"], [-2, 15, 43, 51, 59])
            self.assertEqual(loaded["text_seqs"][0]["token_texts"], ["a", "b", "c", "d"])
            self.assertTrue(torch.equal(loaded["text_seqs"][0]["split_pos"], blob["text_seqs"][0]["split_pos"]))

    def test_factorized_low_rank_w_and_vis_projection_matches_dense(self):
        torch.manual_seed(123)
        d_in, r, d_out = 24, 6, 12
        W_u = torch.randn(d_in, r) * 0.3
        W_v = torch.randn(r, d_out) * 0.3
        W_dense = W_u @ W_v
        W_vis_u = torch.randn(16, 4) * 0.3
        W_vis_v = torch.randn(4, d_out) * 0.3
        W_vis_dense = W_vis_u @ W_vis_v

        h = torch.randn(1, 5, d_in)
        tags = torch.tensor([1, 0, 0, 1, 1], dtype=torch.long)
        common = {
            "tap": 51,
            "mean_in": torch.randn(d_in) * 0.1,
            "std_in": torch.ones(d_in) * 1.5,
            "mean_out": torch.randn(d_out) * 0.1,
            "std_out": torch.ones(d_out) * 2.0,
            "mean_in_vis": torch.randn(16) * 0.1,
            "std_in_vis": torch.ones(16) * 1.2,
            "mean_out_vis": torch.randn(d_out) * 0.1,
            "std_out_vis": torch.ones(d_out) * 1.8,
            "sink_out": torch.full((d_out,), 3.5),
        }
        p_dense = dict(common, W=W_dense, W_vis=W_vis_dense)
        p_lr = dict(common, W_u=W_u, W_v=W_v, W_vis_u=W_vis_u, W_vis_v=W_vis_v)
        y_dense = encoder.project_with_modality(h, p_dense, tags, {})
        y_lr = encoder.project_with_modality(h, p_lr, tags, {})
        self.assertTrue(torch.allclose(y_dense, y_lr, atol=1e-4))

        with tempfile.TemporaryDirectory() as folder:
            good_path = os.path.join(folder, "lr.safetensors")
            save_file(
                {k: v.half() for k, v in p_lr.items() if torch.is_tensor(v)},
                good_path,
                metadata={"tap": "51", "rank": str(r), "rank_vis": "4"},
            )
            loaded = projector.load_projection(good_path)
            self.assertEqual(loaded["rank"], r)
            y_loaded = encoder.project_with_modality(h, loaded, tags, {})
            self.assertTrue(torch.allclose(y_dense, y_loaded, atol=2e-2))

            bad_path = os.path.join(folder, "partial_lr.safetensors")
            save_file(
                {
                    "W_u": W_u.half(),
                    "mean_in": common["mean_in"].half(),
                    "std_in": common["std_in"].half(),
                    "mean_out": common["mean_out"].half(),
                    "std_out": common["std_out"].half(),
                },
                bad_path,
                metadata={"tap": "51"},
            )
            with self.assertRaises(KeyError):
                projector.load_projection(bad_path)

    def test_dit_weighted_svd_and_readers_loss_backward(self):
        torch.manual_seed(77)
        d_in, d_out, rank = 32, 16, 4
        W = torch.randn(d_in, d_out)
        std_out = torch.ones(d_out)
        # Highly anisotropic DiT reader: first 4 channels have 100x sensitivity!
        scales = torch.cat([torch.full((4,), 100.0), torch.full((12,), 0.1)])
        dit_w = torch.diag(scales)
        lin_reader = ridge_math.LinearDitReader(dit_w, torch.zeros(d_out))
        gram = lin_reader.sensitivity_gram()

        wu_std, wv_std, _ = ridge_math.factorize_low_rank_w(W, rank, std_out=std_out, dit_gram=None, device="cpu")
        wu_dit, wv_dit, en = ridge_math.factorize_low_rank_w(W, rank, std_out=std_out, dit_gram=gram, device="cpu")
        self.assertGreater(en, 0.99)
        err_std = ((W - wu_std @ wv_std) @ dit_w.T).norm().item()
        err_dit = ((W - wu_dit @ wv_dit) @ dit_w.T).norm().item()
        self.assertLess(err_dit, err_std * 0.05)

        # Verify backward gradients through all three DitReader types
        for reader in (
            lin_reader,
            ridge_math.RMSNormLinearDitReader(torch.ones(d_out), dit_w, torch.zeros(d_out)),
            ridge_math.QwenImage21DitReader(torch.zeros(d_out), torch.randn(d_out, d_out) * 0.1, dit_w),
        ):
            y_true = torch.randn(8, d_out)
            y_pred = (y_true + 0.1 * torch.randn(8, d_out)).requires_grad_(True)
            loss = ridge_math.dit_reader_token_loss(y_pred, y_true, reader).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(y_pred.grad).all())
            self.assertGreater(y_pred.grad.norm().item(), 0.0)
            g = reader.sensitivity_gram(y_true)
            self.assertEqual(tuple(g.shape), (d_out, d_out))
            self.assertTrue(torch.isfinite(g).all())

    def test_query_resampler_prefix_out_and_ming_dual_stream_roundtrip(self):
        torch.manual_seed(55)
        d_in, d_direct, n_q, d_cap, l_pref = 16, 12, 8, 10, 3
        resamp = seq_connector.QueryResampler(
            d_ctx=d_direct, d_out=d_cap, n_queries=n_q, d_model=32, n_layers=2, n_heads=4, ffn_mult=2, dropout=0.0
        )
        resamp.eval()
        ctx = torch.randn(1, 5, d_direct)
        self.assertTrue(torch.allclose(resamp(ctx), torch.zeros(1, n_q, d_cap)))

        # Padding invariance once out_proj is active
        torch.nn.init.normal_(resamp.out_proj.weight, std=0.1)
        torch.nn.init.normal_(resamp.out_proj.bias, std=0.05)
        y_single = resamp(ctx)
        ctx_pad = torch.zeros(2, 9, d_direct)
        ctx_pad[0, :5] = ctx[0]
        ctx_pad[0, 5:] = 999.0
        ctx_pad[1, :3] = torch.randn(3, d_direct)
        vm = torch.zeros(2, 9, dtype=torch.bool)
        vm[0, :5] = True
        vm[1, :3] = True
        y_pad = resamp(ctx_pad, valid_mask=vm)
        self.assertTrue(torch.allclose(y_pad[0], y_single[0], atol=1e-5))

        # Full safetensors roundtrip with W_u/W_v + prefix_out + cap_mean/cap_std + QueryResampler
        W_u = torch.randn(d_in, 4) * 0.2
        W_v = torch.randn(4, d_direct) * 0.2
        prefix_out = torch.randn(l_pref, d_direct)
        cap_mean = torch.randn(n_q, d_cap) * 5.0
        cap_std = torch.ones(d_cap) * 0.5
        with tempfile.TemporaryDirectory() as folder:
            ap = os.path.join(folder, "ming_test.safetensors")
            tensors = {
                "W_u": W_u.float(),
                "W_v": W_v.float(),
                "mean_in": torch.zeros(d_in),
                "std_in": torch.ones(d_in),
                "mean_out": torch.zeros(d_direct),
                "std_out": torch.ones(d_direct),
                "prefix_out": prefix_out.float(),
                "cap_mean": cap_mean.float(),
                "cap_std": cap_std.float(),
            }
            tensors.update(seq_connector.state_dict_prefixed(resamp, prefix="cap.", dtype=torch.float32))
            meta = {
                "target_profile": "ming_image",
                "tap": "59",
                "layers": json.dumps([-2, 59]),
                "cap_mode": "direct",
                "cap_input": "base",
                "cap_config": json.dumps(resamp.config),
                "suffix_ids": json.dumps([1, 2]),
            }
            save_file(tensors, ap, metadata=meta)
            proj = projector.load_projection(ap)
            h_in = torch.randn(1, 5, d_in)
            cap_out, direct_out = projector.project_ming_dual(h_in, proj, {})
            self.assertEqual(tuple(cap_out.shape), (1, n_q, d_cap))
            self.assertEqual(tuple(direct_out.shape), (1, l_pref + 5, d_direct))
            self.assertTrue(torch.allclose(direct_out[0, :l_pref], prefix_out, atol=1e-5))
            expected_base = (h_in @ W_u) @ W_v
            self.assertTrue(torch.allclose(direct_out[0, l_pref:], expected_base[0], atol=1e-5))
            self.assertTrue(torch.allclose(cap_out, resamp(expected_base) * cap_std + cap_mean, atol=1e-5))

            # End-to-end UniCondRemoteCLIP roundtrip for ming_image profile
            srv_h = torch.randn(4, d_in, dtype=torch.bfloat16)

            class MingHandler(http.server.BaseHTTPRequestHandler):
                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(length)
                    m = {
                        "model": "qwen3.8-27b",
                        "seq_len": 4,
                        "num_layers": 1,
                        "hidden_size": d_in,
                        "dtype": "bf16",
                        "token_types": [0, 0, 0, 0],
                        "token_texts": ["<|im_start|>", "user\n", "poster", "<|im_end|>"],
                    }
                    body = _pack_response(m, srv_h)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, *args):
                    pass

            srv = http.server.HTTPServer(("127.0.0.1", 0), MingHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                clip = encoder.UniCondRemoteCLIP(url="http://127.0.0.1:%d" % port, adapter_path=ap, profile="auto")
                self.assertEqual(clip.profile, "ming_image")
                out_dict = clip.encode_from_tokens(clip.tokenize("poster"), return_dict=True)
                self.assertEqual(tuple(out_dict["cond"].shape), (1, n_q, d_cap))
                # 1 user token ("poster") + 2 suffix tokens + 3 prefix_out tokens = 6 direct tokens
                self.assertEqual(tuple(out_dict["direct_context"].shape), (1, l_pref + 1 + 2, d_direct))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_dual_block_ridge_matches_primal(self):
        torch.manual_seed(99)
        N, d_main, d_emb, d_out = 28, 48, 16, 10
        X = torch.randn(N, d_main + d_emb) * 2.0 + 0.5
        Y = torch.randn(N, d_out) * 1.5 - 0.25
        xtx, xty, m_in, s_in, m_out, s_out = ridge_math.compute_gram(X, Y, device="cpu")
        W_primal = ridge_math.solve_block_ridge(xtx, xty, d_main, 250.0, 40.0, device="cpu")
        W_dual, mi2, si2, mo2, so2 = ridge_math.solve_dual_block_ridge(
            X, Y, d_main, 250.0, 40.0, device="cpu", col_tile=20
        )
        self.assertTrue(torch.allclose(m_in, mi2, atol=1e-5))
        self.assertTrue(torch.allclose(s_in, si2, atol=1e-5))
        self.assertTrue(torch.allclose(m_out, mo2, atol=1e-5))
        self.assertTrue(torch.allclose(s_out, so2, atol=1e-5))
        self.assertTrue(torch.allclose(W_primal, W_dual, atol=1e-4))

    def test_ming_byte_level_tokenizer_handles_added_tokens_and_real_empty_prompt(self):
        class FakeAddedToken:
            def __init__(self, content):
                self.content = content

            def __str__(self):
                return self.content

        class FakeRawTok:
            def get_added_tokens_decoder(self):
                return {156895: FakeAddedToken("<|role_end|>"), 157151: FakeAddedToken("<role>")}

            def encode(self, text, add_special_tokens=False):
                class Enc:
                    ids = [1, 2]
                return Enc()

            def decode(self, ids, skip_special_tokens=False):
                return "ab"

            def id_to_token(self, tid):
                return {1: "a", 2: "b", 156895: "<|role_end|>"}.get(tid, "")

            def token_to_id(self, tok):
                return {"<|role_end|>": 156895}.get(tok)

        # Regression test for P0 crash when get_added_tokens_decoder returns {int: AddedToken}
        mtok = encoder._MingByteLevelTokenizer(FakeRawTok())
        self.assertEqual(mtok.get_added_vocab(), {"<|role_end|>": 156895, "<role>": 157151})
        blens = encoder.target_token_byte_lens(mtok, [1, 156895])
        self.assertEqual(blens, [1, len("<|role_end|>".encode("utf-8"))])

        # find_user_span must return (start, start) on empty user span (NOT (0, seq_len)!)
        empty_chat = [
            "<|im_start|>", "user", "\n", "<|im_end|>", "\n",
            "<|im_start|>", "assistant", "\n", "<think>", "\n\n", "</think>", "\n\n",
        ]
        self.assertEqual(encoder.find_user_span(empty_chat, len(empty_chat)), (3, 3))

        # _match_orig_segment handles trailing whitespace/newlines, NFC normalization, and split UTF-8
        self.assertEqual(
            encoder._match_orig_segment("  hello ☕\n", [5, 1, 3], ["hello", " ", "\ufffd"], use_bytes=True),
            "hello ☕",
        )
        nfd = "cafe\u0301"
        nfc = "caf\u00e9"
        self.assertEqual(
            encoder._match_orig_segment(nfd, [len(nfc.encode("utf-8"))], [nfc], use_bytes=True),
            nfc,
        )

    def test_ming_empty_prompt_cached_uncond_and_legacy_zero_user_fallback(self):
        torch.manual_seed(61)
        d_in, d_dir, n_q, d_cap, l_pref = 16, 12, 8, 10, 3
        empty_cap = torch.randn(n_q, d_cap)
        empty_dir = torch.randn(l_pref + 2, d_dir)

        # 1. With empty_cap_out + empty_direct_out: 0 HTTP calls, bit-exact cached uncond
        calls = [0]

        class CountHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                calls[0] += 1
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                srv_h = torch.randn(10, d_in, dtype=torch.bfloat16)
                m = {
                    "model": "qwen3.8-27b",
                    "seq_len": 10,
                    "num_layers": 1,
                    "hidden_size": d_in,
                    "dtype": "bf16",
                    "token_types": [0] * 10,
                    "token_texts": [
                        "<|im_start|>", "user", "\n", "<|im_end|>", "\n",
                        "<|im_start|>", "assistant", "\n", "<think>", "</think>",
                    ],
                }
                body = _pack_response(m, srv_h)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), CountHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                ap_cached = os.path.join(folder, "ming_cached_empty.safetensors")
                base_tensors = {
                    "W": torch.zeros(d_in, d_dir),
                    "mean_in": torch.zeros(d_in),
                    "std_in": torch.ones(d_in),
                    "mean_out": torch.zeros(d_dir),
                    "std_out": torch.ones(d_dir),
                    "prefix_out": torch.randn(l_pref, d_dir),
                    "cap_mean": torch.randn(n_q, d_cap),
                }
                meta = {
                    "target_profile": "ming_image",
                    "tap": "59",
                    "layers": json.dumps([-2, 59]),
                    "suffix_ids": json.dumps([1, 2]),
                }
                save_file(dict(base_tensors, empty_cap_out=empty_cap, empty_direct_out=empty_dir), ap_cached, metadata=meta)
                clip = encoder.UniCondRemoteCLIP(url="http://127.0.0.1:%d" % port, adapter_path=ap_cached, profile="auto")
                # clone() shares _proj_cache without duplicating
                clip2 = clip.clone()
                self.assertIs(clip._proj_cache, clip2._proj_cache)
                # Reference images guarded cleanly
                with self.assertRaises(NotImplementedError):
                    clip.tokenize("edit", images=[torch.zeros(1, 16, 16, 3)])

                out_empty = clip.encode_from_tokens(clip.tokenize(""), return_dict=True)
                self.assertEqual(calls[0], 0)
                self.assertTrue(torch.allclose(out_empty["cond"][0].cpu(), empty_cap, atol=1e-5))
                self.assertTrue(torch.allclose(out_empty["direct_context"][0].cpu(), empty_dir, atol=1e-5))
                out_ws = clip.encode_from_tokens(clip.tokenize("  \n"), return_dict=True)
                self.assertEqual(calls[0], 0)
                self.assertTrue(torch.allclose(out_ws["direct_context"][0].cpu(), empty_dir, atol=1e-5))

                # 2. Legacy adapter without empty_*_out: 0 user tokens -> exactly l_pref + n_suf tokens
                ap_legacy = os.path.join(folder, "ming_legacy.safetensors")
                save_file(base_tensors, ap_legacy, metadata=meta)
                clip_leg = encoder.UniCondRemoteCLIP(url="http://127.0.0.1:%d" % port, adapter_path=ap_legacy, profile="auto")
                out_leg = clip_leg.encode_from_tokens(clip_leg.tokenize(""), return_dict=True)
                self.assertEqual(calls[0], 1)
                self.assertEqual(tuple(out_leg["direct_context"].shape), (1, l_pref + 2, d_dir))
                self.assertEqual(tuple(out_leg["cond"].shape), (1, n_q, d_cap))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_sota_seq_connector_and_resampler_cross_rope_and_xn_slice(self):
        torch.manual_seed(73)
        d_in, d_out, d_cap, n_q = 24, 12, 10, 8
        # BidirectionalSeqConnector with qk_norm + rms + layerscale
        snet = seq_connector.BidirectionalSeqConnector(
            d_in=d_out, d_out=d_out, d_model=32, n_layers=2, n_heads=4, ffn_mult=2, conv_kernel=5,
            dropout=0.0, use_split_emb=True, qk_norm=True, norm_type="rms", layerscale_init=0.1,
        )
        snet.eval()
        x = torch.randn(1, 5, d_out)
        self.assertTrue(torch.allclose(snet(x), torch.zeros(1, 5, d_out)))
        torch.nn.init.normal_(snet.out_proj.weight, std=0.1)
        y_s = snet(x)
        x_pad = torch.zeros(2, 8, d_out)
        x_pad[0, :5] = x[0]
        x_pad[0, 5:] = 777.0
        vm = torch.zeros(2, 8, dtype=torch.bool)
        vm[0, :5] = True
        vm[1, :3] = True
        self.assertTrue(torch.allclose(snet(x_pad, valid_mask=vm)[0, :5], y_s[0], atol=1e-5))

        # QueryResampler with cross_rope=False + use_ctx_pos + qk_norm + rms + layerscale + 2D per-slot cap_std
        # Feed refined (12) + xn_slice [8:20] (12) = 24
        cnet = seq_connector.QueryResampler(
            d_ctx=d_out + 12, d_out=d_cap, n_queries=n_q, d_model=32, n_layers=2, n_heads=4,
            dropout=0.0, cross_rope=False, qk_norm=True, norm_type="rms", layerscale_init=0.1,
        )
        cnet.eval()
        self.assertFalse(cnet.config["cross_rope"])
        self.assertTrue(cnet.config["use_ctx_pos"])
        # Empty L=0 context safety
        self.assertTrue(torch.allclose(cnet(torch.zeros(1, 0, d_out + 12)), torch.zeros(1, n_q, d_cap)))
        torch.nn.init.normal_(cnet.out_proj.weight, std=0.1)

        cap_mean = torch.randn(n_q, d_cap) * 100.0
        cap_std_2d = torch.rand(n_q, d_cap) + 0.2
        with tempfile.TemporaryDirectory() as folder:
            ap = os.path.join(folder, "sota_ming.safetensors")
            tensors = {
                "W": torch.randn(d_in, d_out) * 0.1,
                "mean_in": torch.zeros(d_in),
                "std_in": torch.ones(d_in),
                "mean_out": torch.zeros(d_out),
                "std_out": torch.ones(d_out),
                "prefix_out": torch.randn(2, d_out),
                "cap_mean": cap_mean,
                "cap_std": cap_std_2d,
            }
            tensors.update(seq_connector.state_dict_prefixed(snet, prefix="seq.", dtype=torch.float32))
            tensors.update(seq_connector.state_dict_prefixed(cnet, prefix="cap.", dtype=torch.float32))
            meta = {
                "target_profile": "ming_image",
                "tap": "59",
                "seq_input": "base",
                "seq_config": json.dumps(snet.config),
                "cap_input": "refined_plus_xn_slice",
                "cap_xn_slice": json.dumps([8, 20]),
                "cap_config": json.dumps(cnet.config),
            }
            save_file(tensors, ap, metadata=meta)
            proj = projector.load_projection(ap)
            h_in = torch.randn(1, 5, d_in)
            cap_out, dir_out = projector.project_ming_dual(h_in, proj, {})
            self.assertEqual(tuple(cap_out.shape), (1, n_q, d_cap))
            self.assertEqual(tuple(dir_out.shape), (1, 7, d_out))
            expected_yn = (h_in @ tensors["W"]) + snet(h_in @ tensors["W"])
            expected_cap = cnet(torch.cat([expected_yn, h_in[..., 8:20]], dim=-1)) * cap_std_2d + cap_mean
            self.assertTrue(torch.allclose(cap_out, expected_cap, atol=1e-4))

            # Legacy QueryResampler config (no cross_rope / use_ctx_pos keys) still loads strictly
            leg_cnet = seq_connector.QueryResampler(
                d_ctx=d_out, d_out=d_cap, n_queries=n_q, d_model=32, n_layers=1, n_heads=4,
                dropout=0.0, cross_rope=True, use_ctx_pos=False,
            )
            leg_cfg = {k: v for k, v in leg_cnet.config.items() if k not in ("cross_rope", "use_ctx_pos")}
            leg_proj = {"cap_config": json.dumps(leg_cfg)}
            leg_proj.update(seq_connector.state_dict_prefixed(leg_cnet, prefix="cap.", dtype=torch.float32))
            loaded_leg = seq_connector.build_resampler_from_projection(leg_proj, torch.device("cpu"))
            self.assertTrue(loaded_leg.blocks[0].cross_rope)
            self.assertFalse(loaded_leg.use_ctx_pos)

    def test_multi_block_ridge_balanced_svd_and_ming_refiner_reader(self):
        torch.manual_seed(101)
        # 1. Multi-block Ridge primal vs dual exact match
        N, d_out = 30, 8
        block_sizes = [12, 16, 10, 6]
        block_lams = [50.0, 200.0, 800.0, 25.0]
        X = torch.randn(N, sum(block_sizes)) * 1.5
        Y = torch.randn(N, d_out) * 2.0
        xtx, xty, m_in, s_in, m_out, s_out = ridge_math.compute_gram(X, Y, device="cpu")
        W_p = ridge_math.solve_multi_block_ridge(xtx, xty, block_sizes, block_lams, device="cpu")
        W_d, _, _, _, _ = ridge_math.solve_dual_multi_block_ridge(X, Y, block_sizes, block_lams, device="cpu", col_tile=15)
        self.assertTrue(torch.allclose(W_p, W_d, atol=1e-4))

        # fit_multi_block_ridge with inner val split
        res = ridge_math.fit_multi_block_ridge(
            X[:20], Y[:20], X[25:], Y[25:], torch.ones(5, dtype=torch.bool),
            block_sizes=block_sizes,
            X_val=X[20:25], Y_val=Y[20:25], T_val=torch.ones(5, dtype=torch.bool),
            device="cpu", lam_mains=(50.0, 200.0), lam_embs=(25.0, 100.0), n_passes=1,
        )
        self.assertEqual(len(res["block_lambdas"]), len(block_sizes))
        self.assertEqual(tuple(res["W"].shape), (sum(block_sizes), d_out))

        # 2. Balanced low-rank SVD under extreme condition number (1e6) keeps W_u / W_v norms symmetric
        W_lr = torch.randn(40, 16)
        scales = torch.cat([torch.full((4,), 1000.0), torch.full((12,), 1.0)])
        gram = torch.diag(scales ** 2)
        wu, wv, _ = ridge_math.factorize_low_rank_w(W_lr, 6, std_out=torch.ones(16), dit_gram=gram, device="cpu")
        self.assertTrue(torch.allclose(wu.norm(dim=0), wv.norm(dim=1), rtol=1e-4, atol=1e-4))

        # 3. MingContextRefinerReader forward, padding invariance, and direct/cap loss gradients
        dim, d_cap, n_h, hd, ffn_d = 32, 16, 2, 16, 64

        def make_blk():
            return {
                "attention_norm1": torch.ones(dim),
                "attention_norm2": torch.ones(dim),
                "to_q": torch.randn(dim, dim) * 0.1,
                "to_k": torch.randn(dim, dim) * 0.1,
                "to_v": torch.randn(dim, dim) * 0.1,
                "norm_q": torch.ones(hd),
                "norm_k": torch.ones(hd),
                "to_out": torch.randn(dim, dim) * 0.1,
                "to_out_bias": None,
                "ffn_norm1": torch.ones(dim),
                "ffn_norm2": torch.ones(dim),
                "w1": torch.randn(ffn_d, dim) * 0.1,
                "w2": torch.randn(dim, ffn_d) * 0.1,
                "w3": torch.randn(ffn_d, dim) * 0.1,
            }

        ref = ridge_math.MingContextRefinerReader(
            torch.ones(d_cap), torch.randn(dim, d_cap) * 0.1, torch.zeros(dim),
            [make_blk(), make_blk()],
            n_heads=n_h, head_dim=hd, axes_dim_t=8, rope_theta=256.0,
            dtype=torch.float32, use_checkpoint=False,
        )
        gt_cap = torch.randn(2, 6, d_cap)
        prefix = torch.randn(2, dim)
        gt_dir = torch.randn(2, 5, dim)
        vm = torch.tensor([[True, True, True, True, True], [True, True, True, False, False]])
        tp = torch.tensor([[False, True, True, False, False], [True, False, False, False, False]])

        # Padding invariance
        y_single = ref.forward_joint(gt_cap[1:2], torch.cat([prefix.unsqueeze(0), gt_dir[1:2, :3]], dim=1))
        dir_pad = gt_dir.clone()
        dir_pad[1, 3:] = 999.0
        full_vm = torch.cat([torch.ones(2, 8, dtype=torch.bool), vm], dim=1)
        y_batch = ref.forward_joint(gt_cap, torch.cat([prefix.unsqueeze(0).expand(2, -1, -1), dir_pad], dim=1), valid_mask=full_vm)
        self.assertTrue(torch.allclose(y_batch[1, :11], y_single[0], atol=1e-5))
        self.assertTrue(torch.allclose(y_batch[1, 11:], torch.zeros(2, dim), atol=1e-6))

        # Backprop through both direct loss (uncentered + centered) and cap loss
        p_dir = (gt_dir + 0.1 * torch.randn_like(gt_dir)).requires_grad_(True)
        ld = ridge_math.ming_refiner_direct_loss(ref, p_dir, gt_dir, gt_cap, prefix, vm, tp)
        ld.backward()
        self.assertTrue(torch.isfinite(ld) and torch.isfinite(p_dir.grad).all() and p_dir.grad.norm().item() > 0)

        p_dir_c = (gt_dir + 0.1 * torch.randn_like(gt_dir)).detach().requires_grad_(True)
        ld_c = ridge_math.ming_refiner_direct_loss(
            ref, p_dir_c, gt_dir, gt_cap, prefix, vm, tp,
            ref_dir_mean=torch.zeros(1, dim), ref_cap_mean=torch.zeros(1, 6, dim), ref_pref_mean=torch.zeros(1, 2, dim),
        )
        ld_c.backward()
        self.assertTrue(torch.isfinite(ld_c) and torch.isfinite(p_dir_c.grad).all() and p_dir_c.grad.norm().item() > 0)

        p_cap = (gt_cap + 0.1 * torch.randn_like(gt_cap)).requires_grad_(True)
        lc = ridge_math.ming_refiner_cap_loss(
            ref, p_cap, gt_cap, torch.cat([prefix.unsqueeze(0).expand(2, -1, -1), gt_dir], dim=1),
            valid_mask=torch.cat([torch.ones(2, 2, dtype=torch.bool), vm], dim=1),
        )
        lc.backward()
        self.assertTrue(torch.isfinite(lc) and torch.isfinite(p_cap.grad).all() and p_cap.grad.norm().item() > 0)

    def test_calibrate_ming_bilingual_typography_mask(self):
        from tools import calibrate_ming

        toks = ["poster", " with ", "\u201c", "\u9752\u5c9a", "\u8336\u5ba4", "\u201d", " and ", '"', "SALE", '"', " plain"]
        m = calibrate_ming.compute_typography_mask(toks)
        self.assertEqual(m.tolist(), [False, False, True, True, True, True, False, True, True, True, False])

    def test_calibrate_ming_cache_compat_helpers(self):
        from tools import calibrate_ming

        # 1. Backfill missing is_suffix safely for non-empty suffix_ids and guard n_suf == 0
        s_old = {"y_direct": torch.zeros(5, 4)}
        s_existing = {"y_direct": torch.zeros(5, 4), "is_suffix": torch.tensor([True, False, False, False, False])}
        n_bf = calibrate_ming._backfill_is_suffix([s_old, s_existing], [101, 102])
        self.assertEqual(n_bf, 1)
        self.assertEqual(s_old["is_suffix"].tolist(), [False, False, False, True, True])
        self.assertEqual(s_existing["is_suffix"].tolist(), [True, False, False, False, False])

        s_zero = {"y_direct": torch.zeros(4, 4)}
        self.assertEqual(calibrate_ming._backfill_is_suffix([s_zero], []), 1)
        self.assertEqual(s_zero["is_suffix"].tolist(), [False, False, False, False])

        # 2. OOF cache svd_gram validation (including legacy caches without svd_gram key)
        leg_dense = {"layers": [3, 7], "ridge_mode": "multi_block", "rank": 0, "n_tr": 100}
        self.assertTrue(calibrate_ming._oof_cache_matches(leg_dense, [3, 7], "multi_block", 0, 100, "none"))
        leg_lr = {"layers": [3, 7], "ridge_mode": "multi_block", "rank": 1024, "n_tr": 100}
        self.assertTrue(calibrate_ming._oof_cache_matches(leg_lr, [3, 7], "multi_block", 1024, 100, "l0_qkv"))
        self.assertFalse(calibrate_ming._oof_cache_matches(leg_lr, [3, 7], "multi_block", 1024, 100, "full"))
        self.assertFalse(calibrate_ming._oof_cache_matches(leg_lr, [3, 7], "multi_block", 1024, 100, "none"))
        new_full = {**leg_lr, "svd_gram": "full"}
        self.assertTrue(calibrate_ming._oof_cache_matches(new_full, [3, 7], "multi_block", 1024, 100, "full"))
        self.assertFalse(calibrate_ming._oof_cache_matches(new_full, [3, 7], "multi_block", 1024, 100, "l0_qkv"))

    def test_calibrate_ming_end_to_end_pipeline_smoke_cpu(self):
        from tools import calibrate_ming

        torch.manual_seed(123)
        n_seqs, n_layers_src, layer_dim, emb_dim, d_dir, n_q, d_cap, l_pref = 12, 2, 8, 6, 16, 4, 8, 2
        d_in = n_layers_src * layer_dim + emb_dim
        seqs = []
        for i in range(n_seqs):
            L = 4 + (i % 3)
            seqs.append({
                "prompt": f"poster {i}",
                "prompt_idx": i,
                "x": torch.randn(L, d_in, dtype=torch.bfloat16),
                "y_direct": torch.randn(L, d_dir, dtype=torch.bfloat16),
                "pre_conn": torch.randn(n_q, d_cap, dtype=torch.bfloat16),
                "cap_feats": torch.randn(n_q, d_cap, dtype=torch.bfloat16),
                "typo": torch.tensor([j == 1 for j in range(L)], dtype=torch.bool),
                "is_suffix": torch.tensor([j == L - 1 for j in range(L)], dtype=torch.bool),
                "split_pos": torch.zeros(L, dtype=torch.uint8),
                "split_len": torch.zeros(L, dtype=torch.uint8),
                "non_1to1": torch.zeros(L, dtype=torch.bool),
                "var_texts": ["a"] * L,
            })
        tr_seqs, te_seqs = seqs[:10], seqs[10:]
        prefix_out = torch.randn(l_pref, d_dir)
        empty_cap = torch.randn(n_q, d_cap)
        empty_dir = torch.randn(l_pref + 1, d_dir)

        def make_blk():
            return {
                "attention_norm1": torch.ones(d_dir),
                "attention_norm2": torch.ones(d_dir),
                "to_q": torch.randn(d_dir, d_dir) * 0.1,
                "to_k": torch.randn(d_dir, d_dir) * 0.1,
                "to_v": torch.randn(d_dir, d_dir) * 0.1,
                "norm_q": torch.ones(8),
                "norm_k": torch.ones(8),
                "to_out": torch.randn(d_dir, d_dir) * 0.1,
                "to_out_bias": None,
                "ffn_norm1": torch.ones(d_dir),
                "ffn_norm2": torch.ones(d_dir),
                "w1": torch.randn(32, d_dir) * 0.1,
                "w2": torch.randn(d_dir, 32) * 0.1,
                "w3": torch.randn(32, d_dir) * 0.1,
            }

        ref = ridge_math.MingContextRefinerReader(
            torch.ones(d_cap), torch.randn(d_dir, d_cap) * 0.1, torch.zeros(d_dir),
            [make_blk(), make_blk()],
            n_heads=2, head_dim=8, axes_dim_t=4, rope_theta=256.0,
            dtype=torch.float32, use_checkpoint=False,
        )
        direct_dit = ref.direct_layer0_reader()
        cap_dit = ref.cap_reader()

        block_sizes = [layer_dim] * n_layers_src + [emb_dim]
        ridge = calibrate_ming.fit_ming_ridge(
            tr_seqs, te_seqs, block_sizes=block_sizes, ridge_mode="multi_block",
            dit_reader=direct_dit, val_frac=0.0, device="cpu",
        )
        wu, wv, _ = ridge_math.factorize_low_rank_w(
            ridge["W"], 6, std_out=ridge["std_out"], dit_gram=ref.direct_full_sensitivity_gram(), device="cpu"
        )
        ridge["W_u"], ridge["W_v"] = wu, wv
        oof_b, te_b = calibrate_ming.compute_oof_direct_bases(
            tr_seqs, te_seqs, ridge, n_folds=2, rank=6, device="cpu"
        )
        cap_mean_tr = torch.stack([s["cap_feats"].float() for s in tr_seqs], 0).mean(0)
        dnet, dst = calibrate_ming.train_direct_seq_connector(
            tr_seqs, te_seqs, oof_b, te_b, ridge, prefix_out=prefix_out, cap_mean=cap_mean_tr,
            seq_input="base_plus_emb", emb_dim=emb_dim, d_model=16, n_layers=1, n_heads=2,
            epochs=2, batch_size=4, dit_loss_mode="full_refiner", dit_reader=direct_dit, refiner=ref,
            dit_loss_weight=0.5, refiner_pred_cap="mean", device="cpu",
        )
        self.assertTrue(torch.isfinite(torch.tensor(dst["refiner_typo_r2"])))

        tr_ref = calibrate_ming.compute_refined_direct_bases(
            dnet, tr_seqs, oof_b, ridge, seq_input="base_plus_emb", emb_dim=emb_dim, batch_size=4, device="cpu"
        )
        te_ref = calibrate_ming.compute_refined_direct_bases(
            dnet, te_seqs, te_b, ridge, seq_input="base_plus_emb", emb_dim=emb_dim, batch_size=4, device="cpu"
        )
        xn_sls = [[0, 4], [layer_dim, layer_dim + 4]]
        tr_ctx = calibrate_ming.build_cap_contexts(
            tr_seqs, oof_b, tr_ref, ridge, cap_input="refined_plus_xn_slice", cap_xn_slices=xn_sls, emb_dim=emb_dim
        )
        te_ctx = calibrate_ming.build_cap_contexts(
            te_seqs, te_b, te_ref, ridge, cap_input="refined_plus_xn_slice", cap_xn_slices=xn_sls, emb_dim=emb_dim
        )
        cnet, cmean, cstd, rcm, cst = calibrate_ming.train_cap_resampler(
            tr_seqs, te_seqs, tr_ctx, te_ctx, prefix_out=prefix_out,
            d_model=16, n_layers=1, n_heads=2, epochs=2, batch_size=4,
            cap_dit=cap_dit, refiner=ref, dit_loss_mode="full_refiner", dit_loss_weight=0.5, device="cpu",
        )
        self.assertEqual(tuple(cstd.shape), (n_q, d_cap))
        self.assertTrue(torch.isfinite(torch.tensor(cst["refiner_cap_q_r2"])))

        with tempfile.TemporaryDirectory() as folder:
            out_p = os.path.join(folder, "smoke_ming.safetensors")
            calibrate_ming.save_ming_adapter(
                out_p, ridge, prefix_out, [9], torch.full((d_dir,), -50.0), torch.full((d_dir,), 50.0),
                [7, 63], "ming.safetensors", "src", {},
                direct_net=dnet, seq_input="base_plus_emb",
                cap_net=cnet, cap_mean=cmean, cap_std=cstd,
                cap_mode="direct", cap_input="refined_plus_xn_slice", cap_xn_slices=xn_sls,
                empty_cap_out=empty_cap, empty_direct_out=empty_dir, emb_dim=emb_dim,
            )
            proj = projector.load_projection(out_p)
            h_test = te_seqs[0]["x"].float().unsqueeze(0)
            cap_out, dir_out = projector.project_ming_dual(h_test, proj, {})
            self.assertEqual(tuple(cap_out.shape), (1, n_q, d_cap))
            self.assertEqual(tuple(dir_out.shape), (1, l_pref + te_seqs[0]["x"].shape[0], d_dir))
            self.assertTrue(torch.isfinite(cap_out).all() and torch.isfinite(dir_out).all())


if __name__ == "__main__":
    unittest.main()
