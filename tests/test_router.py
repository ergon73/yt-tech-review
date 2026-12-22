from yt_tech_review.config import EnvironmentReport
from yt_tech_review.diarizers import select_engine_order


def _env(**overrides) -> EnvironmentReport:
    base = dict(
        yt_dlp="yt-dlp",
        ffmpeg="ffmpeg",
        deno="deno",
        has_cuda=False,
        gpu_name=None,
        has_hf_token=False,
        has_openrouter_key=False,
        has_deepgram_key=False,
        has_openai_key=False,
        has_whisperx=False,
        has_sherpa=False,
        models_dir="/tmp/models",
        offline_models_ready=False,
    )
    base.update(overrides)
    return EnvironmentReport(**base)


def test_auto_routing_on_gpu_workstation_prefers_local_first() -> None:
    env = _env(
        has_cuda=True,
        gpu_name="RTX 5090",
        has_whisperx=True,
        has_hf_token=True,
        has_sherpa=True,
        offline_models_ready=True,
        has_openrouter_key=True,
        has_deepgram_key=True,
        has_openai_key=True,
    )
    assert select_engine_order("auto", env) == ["whisperx", "sherpa", "openrouter", "deepgram", "openai"]


def test_auto_routing_on_travel_laptop_prefers_openrouter_first() -> None:
    env = _env(
        has_cuda=False,
        has_openrouter_key=True,
        has_deepgram_key=True,
        has_openai_key=True,
        has_sherpa=True,
        offline_models_ready=True,
    )
    assert select_engine_order("auto", env) == ["openrouter", "deepgram", "openai", "sherpa"]


def test_explicit_engine_override() -> None:
    env = _env(has_cuda=True)
    assert select_engine_order("deepgram", env) == ["deepgram"]


def test_cloud_preset_forces_cloud_openrouter_first_even_when_gpu_exists() -> None:
    env = _env(
        has_cuda=True,
        has_whisperx=True,
        has_hf_token=True,
        has_openrouter_key=True,
        has_deepgram_key=True,
        has_openai_key=True,
    )
    assert select_engine_order("cloud", env) == ["openrouter", "deepgram", "openai"]
