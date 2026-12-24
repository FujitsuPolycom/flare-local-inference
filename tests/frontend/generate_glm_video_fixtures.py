#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Generate canonical GLM-5.4 video & 3D mRoPE reference fixtures from Transformers."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
import torch
import transformers
from PIL import Image
from transformers import AutoTokenizer
from transformers.models.glm4v.modeling_glm4v import Glm4vModel
from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor
from transformers.models.glm5_next.processing_glm5_next import Glm5NextProcessor
from transformers.models.glm5_next.video_processing_glm5_next import (
    Glm5NextVideoProcessor,
    smart_resize,
)
from transformers.video_utils import VideoMetadata
from transformers.vision_utils import get_vision_position_ids


def frame_pattern(width: int, height: int, frame_idx: int, seed: int) -> np.ndarray:
    """Deterministic textured RGB frame exercising bicubic resize, black padding, and temporal order."""
    y, x = np.indices((height, width))
    r = (x * 7 + frame_idx * 19 + seed * 31) % 256
    g = (y * 11 + frame_idx * 23 + seed * 13) % 256
    b = (x + y * 3 + frame_idx * 29 + seed * 17) % 256
    return np.stack((r, g, b), axis=-1).astype(np.uint8)


def sha256_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def detect_snapshot_revision(snapshot: Path) -> str | None:
    meta = snapshot / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if not meta.exists():
        return None
    first = meta.read_text(encoding="utf-8").splitlines()[0].strip()
    if len(first) == 40 and all(ch in "0123456789abcdef" for ch in first.lower()):
        return first.lower()
    return None


def collect_versions() -> dict[str, str]:
    versions: dict[str, str] = {"torch": torch.__version__}
    try:
        import torchvision

        versions["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    versions["Pillow"] = PIL.__version__
    versions["transformers"] = transformers.__version__
    versions["numpy"] = np.__version__
    return versions


def collect_assets(snapshot: Path) -> dict[str, str]:
    assets: dict[str, str] = {}
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "config.json",
    ):
        asset_path = snapshot / name
        if asset_path.exists():
            assets[name] = hashlib.sha256(asset_path.read_bytes()).hexdigest()
    return assets


def generate(
    snapshot: Path,
    output: Path,
    model_id: str | None = None,
    revision: str | None = None,
) -> None:
    raw_proc = json.loads((snapshot / "processor_config.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    image_processor = Glm5NextImageProcessor(**raw_proc["image_processor"])
    video_processor = Glm5NextVideoProcessor(**raw_proc["video_processor"])
    processor = Glm5NextProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    )

    # 1. Geometry-only cases at default checkpoint budgets (min_image_tokens=16, max_image_tokens=240000).
    geometry_cases = []
    for width, height, num_frames, min_tokens, max_tokens in [
        (32, 32, 2, 16, 240000),
        (32, 32, 20, 16, 240000),
        (100, 100, 2, 16, 240000),
        (100, 100, 20, 16, 240000),
        (120, 80, 4, 16, 240000),
        (640, 360, 4, 16, 240000),
        (1920, 1080, 20, 16, 240000),
        (1920, 1080, 240, 16, 240000),
        (400, 300, 4, 16, 200),
        (6000, 1, 2, 16, 8000),
    ]:
        h, w = smart_resize(
            num_frames=num_frames,
            height=height,
            width=width,
            temporal_factor=2,
            factor=28,
            min_pixels=min_tokens,
            max_pixels=max_tokens,
        )
        geometry_cases.append(
            {
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "min_image_tokens": min_tokens,
                "max_image_tokens": max_tokens,
                "aligned_height": h,
                "aligned_width": w,
                "grid_thw": [num_frames // 2, h // 14, w // 14],
            }
        )

    # 2. Full video preprocessing cases: resized uint8, normalized tubelet pixel_values, 2D vision positions.
    video_cases = []
    for seed, (name, width, height, num_frames, min_tokens, max_tokens, sample_fps) in enumerate(
        [
            ("small_upscale_1chunk", 32, 32, 2, 16, 240000, None),
            ("multi_chunk_clamp", 100, 100, 20, 16, 240000, None),
            ("non_aligned_pad_2chunks", 120, 80, 4, 16, 240000, None),
            ("odd_trailing_frame", 120, 80, 3, 16, 240000, None),
            # Small low-fps odd-frame clip below min_pixels before tail duplication (3*80*80 < 25088 < 4*80*80):
            # Glm5NextVideoProcessor.sample_frames duplicates the final frame (3 -> 4 frames = 2 chunks),
            # matching Helios aligned_frames = chunk_count * temporal_patch_size.
            ("small_odd_sampled_1fps", 80, 80, 3, 16, 240000, 1.0),
            ("downscale_budget", 400, 300, 4, 16, 200, None),
        ]
    ):
        frames_hwc = [frame_pattern(width, height, idx, seed) for idx in range(num_frames)]
        video_thwc = np.stack(frames_hwc, axis=0)  # (T, H, W, C)
        video_tchw = torch.from_numpy(video_thwc).permute(0, 3, 1, 2)  # (T, C, H, W)

        vp = Glm5NextVideoProcessor(
            **{
                **raw_proc["video_processor"],
                "min_image_tokens": min_tokens,
                "max_image_tokens": max_tokens,
            }
        )
        if sample_fps is not None:
            meta = VideoMetadata(
                total_num_frames=num_frames,
                fps=sample_fps,
                width=width,
                height=height,
                duration=num_frames / sample_fps,
            )
            out = vp(videos=[video_tchw], video_metadata=[meta], do_sample_frames=True, return_tensors="pt")
            sampled_indices = vp.sample_frames(meta)
            resized_input = video_tchw[sampled_indices]
        else:
            out = vp(videos=[video_tchw], do_sample_frames=False, return_tensors="pt")
            resized_input = video_tchw
        resized = vp.resize(
            resized_input.unsqueeze(0),
            resample=vp.resample,
            factor=28,
            temporal_factor=2,
            min_image_tokens=min_tokens,
            max_image_tokens=max_tokens,
        )[0].permute(0, 2, 3, 1)  # (T, H_aligned, W_aligned, C)

        grid_thw = out.video_grid_thw[0].tolist()
        chunk_count = grid_thw[0]
        patches_per_chunk = grid_thw[1] * grid_thw[2]
        pixel_values = out.pixel_values_videos  # (chunk_count * patches_per_chunk, 1176)
        chunk_pixel_digests = [
            sha256_tensor(pixel_values[c * patches_per_chunk : (c + 1) * patches_per_chunk])
            for c in range(chunk_count)
        ]
        single_chunk_grid = torch.tensor([[1, grid_thw[1], grid_thw[2]]], dtype=torch.long)
        pos_digest = sha256_tensor(get_vision_position_ids(single_chunk_grid, 2))
        video_cases.append(
            {
                "name": name,
                "seed": seed,
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "min_image_tokens": min_tokens,
                "max_image_tokens": max_tokens,
                "grid_thw": grid_thw,
                "resized_sha256": sha256_tensor(resized),
                "pixels_sha256": sha256_tensor(pixel_values),
                "chunk_pixels_sha256": chunk_pixel_digests,
                "chunk_positions_sha256": pos_digest,
            }
        )

    # 3. Canonical Glm5NextProcessor prompt expansion + real token IDs + Glm4vModel.get_rope_index 3D mRoPE.
    rope_host = SimpleNamespace(
        config=SimpleNamespace(
            vision_config=SimpleNamespace(
                spatial_merge_size=model_cfg["vision_config"]["spatial_merge_size"]
            )
        )
    )
    rope_host.get_vision_position_ids = Glm4vModel.get_vision_position_ids.__get__(rope_host, SimpleNamespace)

    def run_prompt_case(name, raw_text, images_specs, video_specs):
        pil_images = [
            Image.fromarray(frame_pattern(w, h, 0, seed))
            for seed, (w, h) in enumerate(images_specs)
        ] or None
        videos = []
        metadatas = []
        for v_idx, (w, h, timestamps_sec) in enumerate(video_specs):
            # Two frames per chunk; Glm5NextProcessor slices metadata.timestamps[::2]
            num_frames = len(timestamps_sec) * 2
            frames = [frame_pattern(w, h, f, 100 + v_idx) for f in range(num_frames)]
            videos.append(torch.from_numpy(np.stack(frames, axis=0)).permute(0, 3, 1, 2))
            # Build per-frame timestamps so timestamps[::2] == timestamps_sec
            # Use fps=1000 so frames_indices / fps gives exact millisecond timestamps.
            fps = 1000.0
            ts_ms = [int(round(t * 1000)) for t in timestamps_sec]
            frame_indices_ms = []
            for ms in ts_ms:
                frame_indices_ms.extend([ms, ms + 500])
            metadatas.append(
                VideoMetadata(
                    total_num_frames=max(frame_indices_ms) + 1,
                    fps=fps,
                    width=w,
                    height=h,
                    duration=(max(frame_indices_ms) + 1) / fps,
                    frames_indices=frame_indices_ms,
                )
            )
        kwargs = {
            "text": [raw_text],
            "return_tensors": "pt",
            "add_special_tokens": False,
        }
        if pil_images is not None:
            kwargs["images"] = pil_images
        if videos:
            kwargs["videos"] = videos
            kwargs["video_metadata"] = metadatas
            kwargs["do_sample_frames"] = False

        unexpanded_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        batch = processor(**kwargs)
        expanded_ids = batch["input_ids"][0].tolist()
        mm_types = batch["mm_token_type_ids"][0].tolist()
        img_grid = batch.get("image_grid_thw")
        vid_grid = batch.get("video_grid_thw")
        pos_ids, deltas = Glm4vModel.get_rope_index(
            rope_host,
            input_ids=batch["input_ids"],
            mm_token_type_ids=batch["mm_token_type_ids"],
            image_grid_thw=img_grid,
            video_grid_thw=vid_grid,
        )
        # Convert (3, 1, seq) -> list of [t, h, w] per token
        positions_3d = pos_ids[:, 0, :].T.tolist()
        return {
            "name": name,
            "raw_text": raw_text,
            "unexpanded_input_ids": unexpanded_ids,
            "images": [{"width": w, "height": h} for w, h in images_specs],
            "videos": [
                {
                    "width": w,
                    "height": h,
                    "frame_pts_secs": [
                        (int(round(t * 1000)) + offset) / 1000.0
                        for t in ts
                        for offset in (0, 500)
                    ],
                    "chunk_timestamps_ms": [int(round(t * 1000)) for t in ts],
                }
                for w, h, ts in video_specs
            ],
            "image_grid_thw": img_grid.tolist() if img_grid is not None else [],
            "video_grid_thw": vid_grid.tolist() if vid_grid is not None else [],
            "expanded_input_ids": expanded_ids,
            "mm_token_type_ids": mm_types,
            "positions_3d": positions_3d,
            "mrope_position_delta": int(deltas[0, 0].item()),
        }

    prompt_cases = [
        run_prompt_case(
            "image_only_3d_mrope",
            "<|user|>\n<|begin_of_image|><|image|><|end_of_image|>Describe.<|assistant|>\n",
            images_specs=[(112, 168)],
            video_specs=[],
        ),
        run_prompt_case(
            "video_2fps_standard_pts",
            "<|user|>\n<|begin_of_video|><|video|><|end_of_video|>Describe.<|assistant|>\n",
            images_specs=[],
            video_specs=[(112, 168, [0.0, 1.0])],
        ),
        run_prompt_case(
            "video_timestamped_2chunks",
            "<|user|>\n<|begin_of_video|><|video|><|end_of_video|>What happens?<|assistant|>\n",
            images_specs=[],
            video_specs=[(112, 168, [0.2, 1.2])],
        ),
        run_prompt_case(
            "multi_turn_image_and_video",
            "<|user|>\n<|begin_of_image|><|image|><|end_of_image|>Compare with <|begin_of_video|><|video|><|end_of_video|>.<|assistant|>\nOK<|user|>\nNext<|assistant|>\n",
            images_specs=[(112, 112)],
            video_specs=[(168, 112, [0.0, 1.0, 2.5])],
        ),
    ]

    # Collect exact real tokenizer encodings of every timestamp label string used in prompt_cases
    # plus special token IDs so Rust tests can construct a compact exact-ID tokenizer without the 20MB file.
    special_names = [
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
        "<|image|>",
        "<|video|>",
    ]
    special_tokens = {name: tokenizer.convert_tokens_to_ids(name) for name in special_names}
    label_tokens = {}
    for case in prompt_cases:
        for v in case["videos"]:
            for ms in v["chunk_timestamps_ms"]:
                label = f"{ms / 1000.0:.1f} seconds"
                if label not in label_tokens:
                    ids = tokenizer.encode(label, add_special_tokens=False)
                    pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in ids]
                    label_tokens[label] = {"ids": ids, "pieces": pieces}

    payload: dict[str, object] = {}
    if model_id:
        payload["model_id"] = model_id
    resolved_revision = revision or detect_snapshot_revision(snapshot)
    if resolved_revision:
        payload["revision"] = resolved_revision
    payload["versions"] = collect_versions()
    payload["assets"] = collect_assets(snapshot)
    payload.update(
        {
            "processor": raw_proc,
            "special_tokens": special_tokens,
            "timestamp_labels": label_tokens,
            "geometry_cases": geometry_cases,
            "video_cases": video_cases,
            "prompt_cases": prompt_cases,
        }
    )
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-id", default=None, help="Canonical model repository ID recorded in fixture metadata")
    parser.add_argument("--revision", default=None, help="Checkpoint commit revision recorded in fixture metadata")
    args = parser.parse_args()
    generate(args.snapshot, args.output, model_id=args.model_id, revision=args.revision)
