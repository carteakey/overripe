"""Unit tests for overripe.workflows.arena."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from overripe.foundry import registry as foundry
from overripe.workflows import arena


def _make_png(path: Path, color: tuple[int, int, int] = (200, 120, 40), size: tuple[int, int] = (64, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="PNG")
    return path


def test_load_arena_v2_spec_contract():
    spec_path = Path(__file__).resolve().parents[1] / "prompts" / "arena_v2.yaml"
    spec = arena.load_arena_spec(spec_path)
    assert spec.arena_id == "arena_v2"
    assert spec.foundry_root_id == "OVR-ARENA-V2"
    assert len(spec.contenders) == 6
    assert len(spec.prompts) == 12
    assert sum(1 for p in spec.prompts if p.anchor_v1) == 5
    assert sum(1 for p in spec.prompts if not p.anchor_v1) == 7
    assert sum(1 for c in spec.contenders if c.tier == "cloud") == 3
    assert sum(1 for c in spec.contenders if c.tier == "local") == 3


def test_comfy_graph_builders_cover_all_local_models():
    g_qwen = arena.build_comfy_graph("qwen-image-2.1", "hello", width=1024, height=1024, seed=7)
    assert g_qwen["1"]["inputs"]["unet_name"] == "qwen_image_2.1_int8_convrot.safetensors"
    assert g_qwen["4"]["class_type"] == "TextEncodeQwenImage21"
    assert g_qwen["6"]["inputs"]["steps"] == 25

    g_mm = arena.build_comfy_graph("minimax-h3-image", "hello", width=1024, height=1024, seed=7)
    assert g_mm["1"]["class_type"] == "UnetLoaderGGUF"
    assert g_mm["2"]["inputs"]["type"] == "minimax"
    assert g_mm["4"]["class_type"] == "MiniMaxH3ImageConditioning"
    assert g_mm["6"]["inputs"]["steps"] == 6

    g_flux = arena.build_comfy_graph("flux-3-klein", "hello", width=1024, height=1024, seed=7)
    assert g_flux["1"]["inputs"]["unet_name"] == "flux3_image_klein_int8_convrot.safetensors"
    assert g_flux["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert g_flux["7"]["inputs"]["steps"] == 16

    with pytest.raises(ValueError):
        arena.build_comfy_graph("unknown-model", "hello")


def test_resolve_comfy_endpoint_precedence():
    url, key = arena.resolve_comfy_endpoint(env={"LLAMA_SWAP_API_KEY": "tok"})
    assert url == "http://127.0.0.1:8080/comfyui"
    assert key == "tok"

    url2, _ = arena.resolve_comfy_endpoint(url="http://127.0.0.1:9999/", env={})
    assert url2 == "http://127.0.0.1:9999"

    url3, _ = arena.resolve_comfy_endpoint(env={})
    assert url3 == "http://127.0.0.1:8188"


def test_blind_order_is_deterministic_and_varies_across_prompts():
    cids = ["nb3_2k", "nb2", "chatgpt_2_6", "qwen_image_2_1", "minimax_h3_image", "flux_3_klein"]
    o1 = arena.blind_order_for_prompt("arena_v2", "kitchen_sign", cids)
    o1_again = arena.blind_order_for_prompt("arena_v2", "kitchen_sign", cids)
    o2 = arena.blind_order_for_prompt("arena_v2", "market_map", cids)
    assert o1 == o1_again
    assert sorted(o1) == sorted(cids)
    assert o1 != o2


def test_manual_import_foundry_registration_export_and_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(foundry, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(foundry, "MANIFEST_DIR", tmp_path / "state" / "manifests")
    monkeypatch.setattr(foundry, "REVIEWS_PATH", tmp_path / "state" / "reviews.json")
    monkeypatch.setattr(foundry, "EVENTS_PATH", tmp_path / "state" / "review_events.jsonl")

    spec_path = Path(__file__).resolve().parents[1] / "prompts" / "arena_v2.yaml"
    spec = arena.load_arena_spec(spec_path)
    out_dir = tmp_path / "arena_out"

    # Seed two prompts with 2 automated contenders + 1 manual drop (as JPEG to test conversion)
    for pid in ("kitchen_sign", "market_map"):
        _make_png(arena.image_output_path(out_dir, pid, "nb3_2k"), (220, 40, 40), (128, 128))
        _make_png(arena.image_output_path(out_dir, pid, "qwen_image_2_1"), (40, 120, 220), (128, 128))

    uploads = arena.manual_uploads_dir(out_dir)
    uploads.mkdir(parents=True, exist_ok=True)
    im_jpg = Image.new("RGB", (96, 96), (40, 200, 80))
    im_jpg.save(uploads / "01_kitchen_sign.jpg", format="JPEG")

    imp = arena.import_manual_uploads(spec, out_dir, register_foundry=True)
    assert imp["imported"] == ["kitchen_sign"]
    assert arena.image_output_path(out_dir, "kitchen_sign", "chatgpt_2_6").exists()
    assert (out_dir / "chatgpt_queue.md").exists()

    # Verify Foundry hierarchical tree: OVR-ARENA-V2 -> OVR-ARENA-V2-KITCHEN-SIGN
    tree = foundry.build_tree("overripe")
    roots = {node["id"]: node for node in tree}
    assert "OVR-ARENA-V2" in roots
    child_ids = {c["id"] for c in roots["OVR-ARENA-V2"]["children"]}
    assert "OVR-ARENA-V2-KITCHEN-SIGN" in child_ids
    assert "OVR-ARENA-V2-MARKET-MAP" in child_ids

    # Export static WebP bundle with opaque filenames
    img_dest = tmp_path / "site_img"
    data_out = tmp_path / "arenaV2.json"
    exp = arena.export_static_arena(
        spec,
        out_dir,
        img_dest_dir=img_dest,
        data_out_path=data_out,
        img_url_prefix="/img/arena-v2",
    )
    assert exp["exported_images"] == 5
    exported = json.loads(data_out.read_text(encoding="utf-8"))
    ks = next(p for p in exported["prompts"] if p["id"] == "kitchen_sign")
    assert len(ks["candidates"]) == 3
    for cand in ks["candidates"]:
        # Opaque filename should not contain the contender name
        assert cand["contender_id"] not in cand["src"]
        assert cand["src"].endswith(".webp")

    # Score blind votes (both grid & knockout)
    votes = {
        "arena_v2": {
            "grid": {
                "kitchen_sign": {"winner": "qwen_image_2_1", "runner_up": "nb3_2k"},
                "market_map": {"winner": "nb3_2k", "runner_up": "qwen_image_2_1"},
            },
            "knockout": {
                "kitchen_sign": {
                    "champion": "qwen_image_2_1",
                    "matches": [{"winner": "qwen_image_2_1", "loser": "nb3_2k"}],
                }
            },
        }
    }
    manifest = json.loads((out_dir / "arena_manifest.json").read_text(encoding="utf-8"))
    board = arena.compute_leaderboard(manifest, votes)
    assert board["voted_grid_prompts"] == 2
    assert board["voted_ko_prompts"] == 1
    assert board["rankings"][0]["contender_id"] == "qwen_image_2_1"
    assert board["rankings"][0]["points"] == 7  # 3 (grid win) + 1 (runner-up) + 2 (ko champ) + 1 (ko match)
    assert board["tier_summary"]["local"]["points"] == 7
    assert board["tier_summary"]["cloud"]["points"] == 4


def test_foundry_server_arena_api_persistence(tmp_path, monkeypatch):
    from overripe.foundry import server as foundry_server

    monkeypatch.setattr(foundry, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(foundry, "MANIFEST_DIR", tmp_path / "state" / "manifests")
    spec_path = Path(__file__).resolve().parents[1] / "prompts" / "arena_v2.yaml"
    spec = arena.load_arena_spec(spec_path)
    out_dir = tmp_path / "arena_out"
    _make_png(arena.image_output_path(out_dir, "kitchen_sign", "nb3_2k"), (220, 40, 40))
    _make_png(arena.image_output_path(out_dir, "kitchen_sign", "flux_3_klein"), (40, 220, 120))
    arena.build_and_save_manifest(spec, out_dir)
    monkeypatch.setenv("OVERRIPE_ARENA_MANIFEST", str(out_dir / "arena_manifest.json"))

    p0 = foundry_server.load_arena_payload()
    assert p0["available"] is True
    assert p0["leaderboard"]["voted_grid_prompts"] == 0

    res = foundry_server.save_arena_vote(
        {"mode": "grid", "prompt_id": "kitchen_sign", "winner": "flux_3_klein", "runner_up": "nb3_2k"}
    )
    assert res["ok"] is True
    assert res["leaderboard"]["rankings"][0]["contender_id"] == "flux_3_klein"
    assert res["leaderboard"]["rankings"][0]["points"] == 3

    res_ko = foundry_server.save_arena_vote(
        {
            "mode": "knockout",
            "prompt_id": "kitchen_sign",
            "champion": "flux_3_klein",
            "matches": [{"winner": "flux_3_klein", "loser": "nb3_2k"}],
        }
    )
    assert res_ko["ok"] is True
    assert res_ko["leaderboard"]["rankings"][0]["points"] == 6

    res_reset = foundry_server.save_arena_vote({"action": "reset"})
    assert res_reset["ok"] is True
    assert res_reset["leaderboard"]["voted_grid_prompts"] == 0

