"""Application logic for sonar_llm.agents.vllm_client.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib import error as url_error
from urllib import request as url_request


@dataclass
class SamplingParams:
    """Represent sampling params.
    
    Attributes:
        temperature: Temperature used by this routine.
        max_tokens: Max tokens used by this routine.
        top_p: Top p used by this routine.
        seed: Seed value used for deterministic randomization.
    """
    temperature: float = 0.2
    max_tokens: int = 512
    top_p: float = 0.95
    seed: int | None = None


class VLLMClient:
    """Client wrapper for vllm.
    """
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout_s: int = 60,
        enable_tool_calling: bool = False,
    ) -> None:
        """Initialize a VLLMClient instance.
        
        Args:
            base_url: Base URL for the model or service endpoint.
            api_key: API key used to authenticate external requests.
            timeout_s: Timeout in seconds before aborting the wait.
            enable_tool_calling: Enable tool/function-calling requests.
        """
        self._base_url = _normalize_openai_base_url(base_url)
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._enable_tool_calling = bool(enable_tool_calling)

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        sampling: SamplingParams,
        output_schema: type[Any] | None = None,
        tools: list[Any] | None = None,
        require_tool_call: bool = False,
        max_schema_retries: int = 2,
    ) -> str:
        """Handle chat.
        
        Args:
            model: Model identifier to use for inference.
            messages: Messages to route between role inboxes.
            sampling: Sampling used by this routine.
            output_schema: Output schema used by this routine.
            tools: Collection of tools values.
            require_tool_call: Require tool call used by this routine.
            max_schema_retries: Max schema retries used by this routine.
        
        Returns:
            Computed value produced by the routine.
        
        Raises:
            RuntimeError: If the routine cannot produce a valid outcome.
            Exception: If the operation cannot be completed successfully.
        
        Notes:
            Important flow: this routine coordinates `ChatOpenAI`, `_response_to_text`, `lower`
            to keep validation, transformation, and state updates aligned.
        """
        try:
            from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "LangChain wrappers are required. Install 'langchain-openai' and retry."
            ) from exc

        model_kwargs: dict[str, Any] = {"top_p": sampling.top_p}
        if sampling.seed is not None:
            model_kwargs["seed"] = sampling.seed

        llm = ChatOpenAI(
            model=model,
            base_url=self._base_url,
            api_key=self._api_key or "EMPTY",
            temperature=sampling.temperature,
            max_tokens=sampling.max_tokens,
            model_kwargs=model_kwargs,
            timeout=self._timeout_s,
        )

        lc_messages: list[Any] = []
        for message in messages:
            role = str(message.get("role", "")).lower()
            content = str(message.get("content", ""))
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))

        if tools and (require_tool_call or self._enable_tool_calling):
            tool_llm = llm
            if require_tool_call or self._enable_tool_calling:
                # Lower variance during tool-call generation; malformed tool-args JSON
                # is more likely at higher sampling temperatures.
                tool_model_kwargs = dict(model_kwargs)
                tool_model_kwargs["top_p"] = 1.0
                tool_llm = ChatOpenAI(
                    model=model,
                    base_url=self._base_url,
                    api_key=self._api_key or "EMPTY",
                    temperature=0.0,
                    max_tokens=sampling.max_tokens,
                    model_kwargs=tool_model_kwargs,
                    timeout=self._timeout_s,
                )
            try:
                lc_messages = _run_tool_phase(
                    llm=tool_llm,
                    messages=lc_messages,
                    tools=tools,
                    require_tool_call=require_tool_call,
                    tool_message_cls=ToolMessage,
                )
            except RuntimeError as exc:
                if not _is_tool_call_unsupported_error(exc):
                    raise
                # Keep the run alive on endpoints/models without tool-call support.
                lc_messages.append(
                    HumanMessage(
                        content=(
                            "Tool-calling is unavailable on this endpoint/model. "
                            "Proceed without tools and return strict schema-compliant JSON."
                        )
                    )
                )

        if output_schema is not None:
            return _invoke_with_structured_output(
                llm=llm,
                messages=lc_messages,
                output_schema=output_schema,
                max_schema_retries=max(1, max_schema_retries),
                allow_native_tooling=self._enable_tool_calling,
            )

        try:
            response = llm.invoke(lc_messages)
        except Exception as exc:  # pragma: no cover - remote/runtime failure path
            raise RuntimeError(f"LangChain/vLLM request failed: {exc}") from exc
        return _response_to_text(response.content)

    def list_models(self) -> list[str]:
        """Handle list models.
        
        Returns:
            Ordered collection produced by this routine.
        
        Raises:
            RuntimeError: If the routine cannot produce a valid outcome.
        
        Notes:
            Important flow: this routine coordinates `Request`, `get`, `loads` to keep
            validation, transformation, and state updates aligned.
        """
        url = f"{self._base_url}/models"
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = url_request.Request(url=url, headers=headers, method="GET")
        try:
            with url_request.urlopen(request, timeout=self._timeout_s) as response:
                payload = response.read().decode("utf-8", errors="replace")
        except url_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"LangChain/vLLM models request failed: HTTP {exc.code} {body}"
            ) from exc
        except Exception as exc:  # pragma: no cover - network/runtime failure path
            raise RuntimeError(
                f"LangChain/vLLM models request failed: {exc}"
            ) from exc

        try:
            decoded = json.loads(payload)
        except Exception as exc:
            raise RuntimeError(
                "LangChain/vLLM models request failed: invalid JSON response."
            ) from exc
        data = decoded.get("data")
        if not isinstance(data, list):
            raise RuntimeError(
                "LangChain/vLLM models request failed: response missing 'data' list."
            )
        model_ids: list[str] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id", "")).strip()
            if model_id:
                model_ids.append(model_id)
        return model_ids


def _normalize_openai_base_url(base_url: str) -> str:
    """Normalize openai base url.
    
    Args:
        base_url: Base URL for the model or service endpoint.
    
    Returns:
        Computed value produced by the routine.
    """
    normalized = base_url.rstrip("/")
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def _run_tool_phase(
    *,
    llm: Any,
    messages: list[Any],
    tools: list[Any],
    require_tool_call: bool,
    tool_message_cls: Any,
) -> list[Any]:
    """Run tool phase.
    
    Args:
        llm: Llm used by this routine.
        messages: Messages to route between role inboxes.
        tools: Collection of tools values.
        require_tool_call: Require tool call used by this routine.
        tool_message_cls: Tool message cls used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `list`, `bind_tools`, `append` to keep
        validation, transformation, and state updates aligned.
    """
    conversation = list(messages)
    initial_choice = "required" if require_tool_call else "auto"
    llm_with_tools = llm.bind_tools(tools, tool_choice=initial_choice)

    try:
        response = llm_with_tools.invoke(conversation)
    except Exception as exc:
        raise RuntimeError(f"LangChain/vLLM tool-call request failed: {exc}") from exc
    conversation.append(response)
    tool_calls = _extract_tool_calls(response)
    if not tool_calls:
        return conversation

    tool_map = {
        str(getattr(tool, "name", "")).strip(): tool
        for tool in tools
        if str(getattr(tool, "name", "")).strip()
    }
    rounds = 0
    while tool_calls and rounds < 3:
        for tool_call in tool_calls:
            tool_name = str(tool_call.get("name", "")).strip()
            tool = tool_map.get(tool_name)
            args = _normalize_tool_args(tool_call.get("args"))
            if tool is None:
                result_payload: Any = {"error": f"Unknown tool '{tool_name}'."}
            else:
                try:
                    result_payload = tool.invoke(args)
                except Exception as exc:
                    result_payload = {"error": f"Tool '{tool_name}' failed: {exc}"}
            tool_call_id = str(tool_call.get("id") or f"toolcall-{rounds}-{tool_name or 'unnamed'}")
            conversation.append(
                tool_message_cls(
                    content=_tool_payload_to_text(result_payload),
                    tool_call_id=tool_call_id,
                    name=tool_name or None,
                )
            )

        rounds += 1
        llm_with_tools = llm.bind_tools(tools, tool_choice="auto")
        try:
            response = llm_with_tools.invoke(conversation)
        except Exception as exc:
            raise RuntimeError(f"LangChain/vLLM tool-call continuation failed: {exc}") from exc
        conversation.append(response)
        tool_calls = _extract_tool_calls(response)

    return conversation


def _invoke_with_structured_output(
    *,
    llm: Any,
    messages: list[Any],
    output_schema: type[Any],
    max_schema_retries: int,
    allow_native_tooling: bool,
) -> str:
    """Handle invoke with structured output.
    
    Args:
        llm: Llm used by this routine.
        messages: Messages to route between role inboxes.
        output_schema: Output schema used by this routine.
        max_schema_retries: Max schema retries used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `list`, `range`, `RuntimeError` to keep
        validation, transformation, and state updates aligned.
    """
    from langchain_core.messages import HumanMessage

    conversation = list(messages)
    parser_error: Exception | None = None
    structured_llm = None
    if allow_native_tooling:
        try:
            structured_llm = llm.with_structured_output(output_schema)
        except Exception:
            structured_llm = None

    for attempt in range(max_schema_retries):
        if structured_llm is not None:
            try:
                parsed = structured_llm.invoke(conversation)
                normalized = _schema_dump(output_schema, parsed)
                return json.dumps(normalized, ensure_ascii=True)
            except Exception as exc:
                parser_error = exc

        try:
            fallback_response = llm.invoke(conversation)
        except Exception as exc:
            raise RuntimeError(f"LangChain/vLLM request failed: {exc}") from exc
        fallback_text = _response_to_text(fallback_response.content)
        try:
            candidate = _extract_json_object(fallback_text)
            normalized = _schema_dump(output_schema, candidate)
            return json.dumps(normalized, ensure_ascii=True)
        except Exception as exc:
            parser_error = exc
            if attempt >= max_schema_retries - 1:
                break
            conversation.append(fallback_response)
            conversation.append(
                HumanMessage(
                    content=(
                        "Your previous response did not match the required JSON schema. "
                        "Return ONLY a valid JSON object with no markdown and no extra text. "
                        f"Validation error: {exc}"
                    )
                )
            )

    raise RuntimeError(
        "Structured output validation failed after retries. "
        f"Last error: {parser_error}"
    )


def _schema_dump(schema: type[Any], payload: Any) -> dict[str, Any]:
    """Handle schema dump.
    
    Args:
        schema: Schema used by this routine.
        payload: Structured payload consumed by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `getattr`, `callable`, `isinstance` to keep
        validation, transformation, and state updates aligned.
    """
    validator = getattr(schema, "model_validate", None)
    if callable(validator):
        model = validator(payload)
        dumper = getattr(model, "model_dump", None)
        if callable(dumper):
            dumped = dumper(mode="json")
            if isinstance(dumped, dict):
                return dumped
        legacy_dumper = getattr(model, "dict", None)
        if callable(legacy_dumper):
            dumped = legacy_dumper()
            if isinstance(dumped, dict):
                return dumped
    if isinstance(payload, dict):
        return payload
    raise ValueError("Structured payload is not a JSON object.")


def _extract_tool_calls(response: Any) -> list[dict[str, Any]]:
    """Extract tool calls.
    
    Args:
        response: Model or service response payload.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `getattr`, `isinstance`, `get` to keep
        validation, transformation, and state updates aligned.
    """
    calls = getattr(response, "tool_calls", None)
    if isinstance(calls, list):
        return [call for call in calls if isinstance(call, dict)]
    additional = getattr(response, "additional_kwargs", None)
    if not isinstance(additional, dict):
        return []
    nested = additional.get("tool_calls")
    if not isinstance(nested, list):
        return []
    parsed_calls: list[dict[str, Any]] = []
    for item in nested:
        if not isinstance(item, dict):
            continue
        function_blob = item.get("function")
        if isinstance(function_blob, dict):
            parsed_calls.append(
                {
                    "id": item.get("id"),
                    "name": function_blob.get("name"),
                    "args": function_blob.get("arguments"),
                }
            )
    return parsed_calls


def _normalize_tool_args(raw_args: Any) -> dict[str, Any]:
    """Normalize tool args.
    
    Args:
        raw_args: Raw args used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `loads` to keep validation,
        transformation, and state updates aligned.
    """
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _tool_payload_to_text(payload: Any) -> str:
    """Handle tool payload to text.
    
    Args:
        payload: Structured payload consumed by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=True)


def _response_to_text(content: Any) -> str:
    """Handle response to text.
    
    Args:
        content: Content used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `RuntimeError`, `dumps` to keep
        validation, transformation, and state updates aligned.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=True)
    if isinstance(content, list):
        blocks = []
        for block in content:
            if isinstance(block, str):
                blocks.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if text:
                    blocks.append(str(text))
        if blocks:
            return "\n".join(blocks).strip()
    raise RuntimeError(f"Unexpected LangChain response content: {content!r}")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract json object.
    
    Args:
        raw_text: Raw text to parse into structured values.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `strip`, `findall`, `extend` to keep
        validation, transformation, and state updates aligned.
    """
    text = str(raw_text).strip()
    if not text:
        raise ValueError("Empty model response.")

    candidates = [text]
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates.extend(fenced)
    if "{" in text and "}" in text:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Could not parse JSON object from model response.")


def _is_tool_call_unsupported_error(exc: Exception) -> bool:
    """Return whether tool call unsupported error.
    
    Args:
        exc: Raised exception instance to inspect.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    text = str(exc).lower()
    markers = (
        "tool",
        "function",
        "tool_choice",
        "tool_calls",
        "does not support",
        "unsupported",
        "invalid tool",
        "extra_forbidden",
        "error in extracting tool call",
        "jsondecodeerror",
        "expecting value",
        "invalid json",
        "failed to parse tool",
    )
    return any(marker in text for marker in markers)
