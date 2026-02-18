"""Application logic for sonar_llm.rl.model_resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sonar_llm.agents import VLLMClient
from sonar_llm.agents.vllm_client import SamplingParams
from sonar_llm.cli.config import RunConfig
from sonar_llm.rl.artifacts import manifest_path, read_manifest


def resolve_run_trained_model(
    *,
    config: RunConfig,
    client: VLLMClient,
    sampling_seed: int | None = None,
) -> tuple[str, str | None]:
    """Resolve run trained model.
    
    Args:
        config: Runtime configuration object.
        client: Client used by this routine.
        sampling_seed: Sampling seed used by this routine.
    
    Returns:
        Tuple with structured values produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `manifest_path`, `strip`,
        `_trained_model_candidates` to keep validation, transformation, and state updates
        aligned.
    """
    mf_path = manifest_path(config)
    if not mf_path.exists():
        return "", "trained_model_missing"
    try:
        manifest = read_manifest(mf_path)
    except Exception:
        return "", "trained_model_missing"

    merged = str(manifest.merged_model_path).strip()
    if not merged:
        return "", "trained_model_missing"

    candidates = _trained_model_candidates(
        merged_model=merged,
        manifest_file=mf_path,
        eval_metrics=manifest.eval_metrics,
    )

    served_models: list[str] = []
    try:
        served_models = client.list_models()
    except Exception:
        served_models = []
    if served_models:
        matched = _match_candidate_to_served(candidates=candidates, served_models=served_models)
        if matched is not None:
            return matched, None
        return "", "trained_model_not_served"

    probe_sampling = SamplingParams(
        temperature=0.0,
        max_tokens=8,
        top_p=1.0,
        seed=sampling_seed,
    )
    for candidate in candidates:
        if _probe_model(client=client, model=candidate, sampling=probe_sampling):
            return candidate, None
    return "", "trained_model_not_served"


def _trained_model_candidates(
    *,
    merged_model: str,
    manifest_file: Path,
    eval_metrics: dict[str, Any],
) -> list[str]:
    """Handle trained model candidates.
    
    Args:
        merged_model: Merged model used by this routine.
        manifest_file: Filesystem path for manifest file.
        eval_metrics: Mapping that provides eval metrics data.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `_add`, `get`, `isinstance` to keep validation,
        transformation, and state updates aligned.
    """
    candidates: list[str] = []

    def _add(value: str | None) -> None:
        """Add the requested result.
        
        Args:
            value: Input value to validate or transform.
        
        Notes:
            Important flow: this routine coordinates `strip`, `append`, `str` to keep
            validation, transformation, and state updates aligned.
        """
        if value is None:
            return
        normalized = str(value).strip()
        if not normalized:
            return
        if normalized in candidates:
            return
        candidates.append(normalized)

    _add(merged_model)
    candidate_model = eval_metrics.get("candidate_model")
    if isinstance(candidate_model, str):
        _add(candidate_model)

    if _looks_like_path_model_id(merged_model):
        path = Path(merged_model).expanduser()
        try:
            if path.is_absolute():
                _add(str(path.resolve(strict=False)))
            else:
                _add(str((Path.cwd() / path).resolve(strict=False)))
                _add(str((manifest_file.parent / path).resolve(strict=False)))
        except Exception:
            pass

    return candidates


def _match_candidate_to_served(
    *,
    candidates: list[str],
    served_models: list[str],
) -> str | None:
    """Handle match candidate to served.
    
    Args:
        candidates: Collection of candidates values.
        served_models: Collection of served models values.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `strip`, `_normalize_model_id`,
        `_looks_like_path_model_id` to keep validation, transformation, and state updates
        aligned.
    """
    if not served_models:
        return None
    served = [value.strip() for value in served_models if str(value).strip()]
    if not served:
        return None

    served_by_exact = {value: value for value in served}
    for candidate in candidates:
        if candidate in served_by_exact:
            return served_by_exact[candidate]

    served_by_normalized = {}
    served_by_basename = {}
    for value in served:
        normalized = _normalize_model_id(value)
        if normalized:
            served_by_normalized[normalized] = value
        if _looks_like_path_model_id(value):
            served_by_basename[Path(value).name] = value

    for candidate in candidates:
        normalized = _normalize_model_id(candidate)
        if normalized in served_by_normalized:
            return served_by_normalized[normalized]
        if _looks_like_path_model_id(candidate):
            basename = Path(candidate).name
            if basename in served_by_basename:
                return served_by_basename[basename]
    return None


def _probe_model(
    *,
    client: VLLMClient,
    model: str,
    sampling: SamplingParams,
) -> bool:
    """Handle probe model.
    
    Args:
        client: Client used by this routine.
        model: Model identifier to use for inference.
        sampling: Sampling used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    try:
        client.chat(
            model=model,
            messages=[
                {"role": "system", "content": "Health probe. Reply briefly."},
                {"role": "user", "content": "ok"},
            ],
            sampling=sampling,
        )
        return True
    except Exception:
        return False


def _looks_like_path_model_id(value: str) -> bool:
    """Handle looks like path model identifier.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    normalized = str(value).strip()
    return (
        "/" in normalized
        or "\\" in normalized
        or normalized.startswith(".")
        or normalized.startswith("~")
    )


def _normalize_model_id(value: str) -> str:
    """Normalize model identifier.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `strip`, `_looks_like_path_model_id`, `str` to
        keep validation, transformation, and state updates aligned.
    """
    normalized = str(value).strip()
    if not normalized:
        return ""
    if not _looks_like_path_model_id(normalized):
        return normalized
    try:
        return str(Path(normalized).expanduser().resolve(strict=False))
    except Exception:
        return normalized
