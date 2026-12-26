"""CLI entrypoint for `ytreview` (Lite & Hard hybrid YouTube review toolkit)."""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
from dataclasses import asdict
from pathlib import Path

from yt_tech_review import __version__
from yt_tech_review.config import get_models_dir, load_dotenv_file, probe_environment
from yt_tech_review.diarizers import VALID_ENGINES, diarize_audio, select_engine_order
from yt_tech_review.diarizers.base import DiarizeOptions
from yt_tech_review.formatters import build_initial_prompt, rename_speakers_in_dir
from yt_tech_review.glossary import build_combined_glossary
from yt_tech_review.media import extract_zoom_frames, prepare_media
from yt_tech_review.polish import polish_transcript_in_dir


SEG_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMB_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)


def cmd_doctor(_args: argparse.Namespace) -> int:
    report = probe_environment()
    order = select_engine_order("auto", report)
    payload = {
        "version": __version__,
        "environment": asdict(report),
        "auto_hard_engine_order": order,
        "recommended_profile": "gpu-workstation" if report.has_cuda else "travel-cloud",
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_download_models(args: argparse.Namespace) -> int:
    models_dir = Path(args.models_dir) if args.models_dir else get_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)

    seg_out = models_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    emb_out = models_dir / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

    if args.force or not seg_out.exists():
        tar_path = models_dir / "pyannote-seg-3-0.tar.bz2"
        print(f"Downloading segmentation model -> {models_dir} ...", file=sys.stderr)
        urllib.request.urlretrieve(SEG_MODEL_URL, tar_path)
        with tarfile.open(tar_path, "r:bz2") as tf:
            tf.extractall(models_dir)
        tar_path.unlink(missing_ok=True)

    if args.force or not emb_out.exists():
        print(f"Downloading 3D-Speaker embedding model -> {emb_out} ...", file=sys.stderr)
        urllib.request.urlretrieve(EMB_MODEL_URL, emb_out)

    print(
        json.dumps(
            {
                "models_dir": str(models_dir),
                "segmentation_model": str(seg_out),
                "embedding_model": str(emb_out),
                "ready": seg_out.exists() and emb_out.exists(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    load_dotenv_file()
    out_dir = Path(args.out)
    no_video = args.no_video or args.podcast
    force_audio = args.force_audio or args.podcast or (args.mode == "hard")

    manifest = prepare_media(
        url=args.url,
        out_dir=out_dir,
        no_video=no_video,
        force_audio=force_audio,
        chunk_minutes=args.chunk_minutes,
        max_frames=args.max_frames,
        scene_threshold=args.scene_threshold,
        force=args.force,
    )

    if args.mode == "hard":
        diar_json = out_dir / "transcript_diarized.json"
        if not args.force and diar_json.exists():
            cached = json.loads(diar_json.read_text(encoding="utf-8"))
            manifest["diarization"] = {
                **{k: v for k, v in cached.items() if k != "turns"},
                "cached": True,
            }
        else:
            audio_path_str = (manifest.get("audio") or {}).get("path")
            if not audio_path_str:
                manifest["warnings"].append("Hard mode requested, but audio download failed.")
            else:
                orig_lang = (manifest.get("language") or "").split("-")[0].lower() or None
                custom_gl = Path(args.glossary) if args.glossary else None
                glossary_terms = build_combined_glossary(
                    title=manifest.get("title"),
                    channel=manifest.get("channel"),
                    chapters=manifest.get("chapters"),
                    description=manifest.get("description"),
                    custom_glossary_path=custom_gl,
                    max_total=40,
                )
                prompt = build_initial_prompt(
                    title=manifest.get("title"),
                    channel=manifest.get("channel"),
                    chapters=manifest.get("chapters"),
                )
                if glossary_terms:
                    hint = ", ".join(glossary_terms[:20])
                    prompt = f"{prompt}. {hint}" if prompt else hint
                opts = DiarizeOptions(
                    language=args.language or orig_lang,
                    num_speakers=args.num_speakers,
                    asr_model=args.asr_model,
                    cluster_threshold=args.cluster_threshold,
                    initial_prompt=prompt,
                )
                res = diarize_audio(
                    Path(audio_path_str),
                    out_dir,
                    engine="cloud" if args.cloud and args.diar_engine == "auto" else args.diar_engine,
                    opts=opts,
                    video_title=manifest.get("title"),
                    video_url=args.url,
                    chapters=manifest.get("chapters"),
                )
                manifest["diarization"] = res.to_dict(include_turns=False)

        if args.polish and (out_dir / "transcript_diarized.json").exists():
            manifest["polish"] = polish_transcript_in_dir(
                out_dir,
                model=args.polish_model,
                custom_glossary_path=Path(args.glossary) if args.glossary else None,
                metadata=manifest,
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in manifest.items() if k != "description"}
    summary["manifest_path"] = str(manifest_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_diarize(args: argparse.Namespace) -> int:
    load_dotenv_file()
    opts = DiarizeOptions(
        language=args.language,
        num_speakers=args.num_speakers,
        asr_model=args.asr_model,
        cluster_threshold=args.cluster_threshold,
        initial_prompt=args.initial_prompt,
    )
    res = diarize_audio(
        Path(args.audio),
        Path(args.out_dir),
        engine=args.engine,
        opts=opts,
    )
    print(json.dumps(res.to_dict(include_turns=False), ensure_ascii=False, indent=2))
    return 0


def cmd_rename(args: argparse.Namespace) -> int:
    res = rename_speakers_in_dir(Path(args.out_dir), args.map)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_polish(args: argparse.Namespace) -> int:
    load_dotenv_file()
    stats = polish_transcript_in_dir(
        Path(args.out_dir),
        model=args.polish_model,
        custom_glossary_path=Path(args.glossary) if args.glossary else None,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_zoom(args: argparse.Namespace) -> int:
    frames = extract_zoom_frames(Path(args.out_dir), args.times)
    print(json.dumps({"zoom_frames": frames}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ytreview",
        description="Hybrid YouTube technical video review toolkit (Lite & Hard modes).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect local tools, GPU, API keys, and auto-selected Hard engine")
    p_doc.set_defaults(func=cmd_doctor)

    p_dl = sub.add_parser("download-models", help="Download offline sherpa-onnx diarization models (zero HF_TOKEN)")
    p_dl.add_argument("--models-dir", default=None, help="Target models directory")
    p_dl.add_argument("--force", action="store_true", help="Re-download even if files exist")
    p_dl.set_defaults(func=cmd_download_models)

    p_prep = sub.add_parser("prepare", help="Download video assets and optionally run Hard-mode diarization")
    p_prep.add_argument("url", help="YouTube URL")
    p_prep.add_argument("--out", required=True, help="Output working directory")
    p_prep.add_argument("--mode", choices=("lite", "hard"), default="lite")
    p_prep.add_argument("--podcast", action="store_true", help="Skip 720p video and force audio download")
    p_prep.add_argument("--no-video", action="store_true", help="Skip 720p video download and contact sheets")
    p_prep.add_argument("--force-audio", action="store_true", help="Always download compact audio")
    p_prep.add_argument("--diar-engine", choices=VALID_ENGINES, default="auto")
    p_prep.add_argument("--cloud", action="store_true", help="Cloud-first preset: prefer OpenRouter MAI-2.5 -> Deepgram -> OpenAI without local GPU")
    p_prep.add_argument("--polish", action="store_true", help="Run post-ASR LLM phonetic term & proper-noun correction via OpenRouter")
    p_prep.add_argument("--polish-model", default=None, help="OpenRouter LLM model for --polish (default: google/gemini-3.5-flash-lite)")
    p_prep.add_argument("--glossary", default=None, help="Path to custom domain glossary .txt file (one term per line)")
    p_prep.add_argument("--asr-model", default="large-v3")
    p_prep.add_argument("--language", default=None)
    p_prep.add_argument("--num-speakers", type=int, default=None)
    p_prep.add_argument("--cluster-threshold", type=float, default=0.55)
    p_prep.add_argument("--chunk-minutes", type=int, default=18)
    p_prep.add_argument("--max-frames", type=int, default=24)
    p_prep.add_argument("--scene-threshold", type=float, default=0.22)
    p_prep.add_argument("--force", action="store_true", help="Ignore cached downloads and diarization")
    p_prep.set_defaults(func=cmd_prepare)

    p_diar = sub.add_parser("diarize", help="Run Hard-mode ASR + speaker diarization on an existing audio file")
    p_diar.add_argument("audio", help="Audio file path")
    p_diar.add_argument("--out-dir", required=True)
    p_diar.add_argument("--engine", choices=VALID_ENGINES, default="auto")
    p_diar.add_argument("--asr-model", default="large-v3")
    p_diar.add_argument("--language", default=None)
    p_diar.add_argument("--num-speakers", type=int, default=None)
    p_diar.add_argument("--cluster-threshold", type=float, default=0.55)
    p_diar.add_argument("--initial-prompt", default=None)
    p_diar.set_defaults(func=cmd_diarize)

    p_ren = sub.add_parser("rename", help="Replace SPEAKER_XX labels with real names in transcript_diarized.*")
    p_ren.add_argument("--out-dir", required=True)
    p_ren.add_argument("--map", required=True, help="Comma-separated mapping: 'SPEAKER_00=Alice,SPEAKER_01=Bob'")
    p_ren.set_defaults(func=cmd_rename)

    p_pol = sub.add_parser("polish", help="Run post-ASR LLM phonetic correction on existing transcript_diarized.json")
    p_pol.add_argument("--out-dir", required=True)
    p_pol.add_argument("--polish-model", default=None, help="OpenRouter model (default: google/gemini-3.5-flash-lite)")
    p_pol.add_argument("--glossary", default=None, help="Optional custom glossary .txt file")
    p_pol.set_defaults(func=cmd_polish)

    p_zoom = sub.add_parser("zoom", help="Pass-2 high-res 720p frame extraction at exact timestamps")
    p_zoom.add_argument("--out-dir", required=True)
    p_zoom.add_argument("--times", required=True, help="Comma-separated HH:MM:SS timestamps")
    p_zoom.set_defaults(func=cmd_zoom)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
