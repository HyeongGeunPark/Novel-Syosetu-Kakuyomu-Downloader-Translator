import asyncio
import weakref
from typing import Any, Dict, Iterator, List, Optional, Tuple

import anthropic

from ai.registry import register_ai
from ai.targets import AiTarget
from .base import BaseAiModel, AiResponse

DEFAULT_MODEL = "claude-opus-5-5"
POPULAR_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]

MAX_OUTPUT_TOKENS = 64000

FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACKS = "default"

# Haiku 전용 번역 보정.
# 파이프라인 공통 메시지('번역:\n<원문>')와 기본 effort(medium)로 보내면 Haiku 5.5는 일본어 원문을 그대로
# 돌려주는 경우가 잦았다(low 0/5, medium 약 절반). 지시를 사용자 메시지에도 두고 원문을 태그로 구분한 뒤
# effort를 high로 올리면 8/8 정상 번역했다. Sonnet·Opus는 공통 메시지와 기본 effort로 정상 번역하므로 그대로 둔다.
TRANSLATE_INSTRUCTION = (
    "아래 <source> 태그 안의 일본어 소설 원문을 한국어로 번역하세요. "
    "원문을 반복하지 말고 한국어 번역문만 출력하세요."
)
TRANSLATION_DEFAULT_EFFORT = "high"


BATCH_TRANSIENT_ERROR_TYPES = ("api_error", "overloaded_error", "rate_limit_error", "timeout_error")


class OutputTruncatedError(Exception):
    pass


def is_effort_request_error(text) -> bool:
    low = str(text or "").lower()
    return "effort" in low or "output_config" in low


def classify_batch_failure(kind, detail="", has_effort=False, no_effort=False) -> str:
    if kind == "canceled":
        return "canceled"
    if kind == "refusal":
        return "realtime"
    if kind == "request_error":
        if has_effort and not no_effort and is_effort_request_error(detail):
            return "effort"
        return "fatal"
    return "retry"


def needs_translation_assist(model_name: str) -> bool:
    return "haiku" in str(model_name).lower()


def build_translate_message(source: str) -> str:
    body = source if source.endswith("\n") else source + "\n"
    return f"{TRANSLATE_INSTRUCTION}\n\n<source>\n{body}</source>"


def strip_source_tags(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("<source>"):
        stripped = stripped[len("<source>"):].lstrip("\n")
    if stripped.endswith("</source>"):
        stripped = stripped[: -len("</source>")].rstrip("\n")
    return stripped


# 앱의 추론 콤보 값 -> Claude effort. 부분 문자열로 비교하므로 XHIGH를 HIGH보다 먼저 검사한다.
_EFFORT_MAP = (
    ("XHIGH", "xhigh"),
    ("MINIMAL", "low"),
    ("MEDIUM", "medium"),
    ("HIGH", "high"),
    ("LOW", "low"),
    ("MAX", "max"),
)


def build_effort(thinking_val) -> Optional[str]:
    if thinking_val is None:
        return None
    val = str(thinking_val).strip().upper()
    if val in ("", "기본값", "NONE", "DEFAULT"):
        return None
    for candidate, effort in _EFFORT_MAP:
        if candidate in val:
            return effort
    return None


def _stored_claude_key() -> str:
    try:
        from system.load_save import load_data
        from ai.route import AiRoute

        data = load_data()
        single_k, list_k, idx_k = AiRoute.get_storage_keys(AiTarget.CLAUDE)
        keys = data.get(list_k, [])
        if isinstance(keys, list):
            keys = [str(k).strip() for k in keys if str(k).strip()]
            if keys:
                try:
                    idx = int(data.get(idx_k, 0))
                except (ValueError, TypeError):
                    idx = 0
                return keys[idx] if 0 <= idx < len(keys) else keys[0]
        return str(data.get(single_k, "") or "").strip()
    except Exception:
        return ""


@register_ai(
    target=AiTarget.CLAUDE,
    name="Claude",
    default_model=DEFAULT_MODEL,
    popular_models=POPULAR_MODELS,
    patterns=["claude-"],
    matcher=lambda m: m.startswith("claude-"),
    default_config={
        "rpm": 50,
        "temperature": 0.1,
        "concurrency": 4,
        "br_start": 0,
        "isno_x": False,
        "thinking_budget": "기본값"
    },
)
class ClaudeModel(BaseAiModel):
    def __init__(self, api_key: str = ""):
        super().__init__(api_key)
        self._loop_client_pools = weakref.WeakKeyDictionary()
        self._sync_client_pool: Dict[str, anthropic.Anthropic] = {}

    def _resolve_key(self, api_key: Optional[str] = None) -> str:
        # self.api_key는 쓰지 않는다: AiRoute.set_api()가 모든 어댑터에 기본 공급자(Gemini) 키를 넣기 때문.
        key = (api_key or "").strip()
        return key or _stored_claude_key()

    @staticmethod
    def _new_async_client(key: str) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(api_key=key) if key else anthropic.AsyncAnthropic()

    def _current_pool(self) -> Optional[dict]:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        return self._loop_client_pools.setdefault(loop, {})

    def get_client(self, api_key: Optional[str] = None) -> anthropic.AsyncAnthropic:
        key = self._resolve_key(api_key)
        pool = self._current_pool()
        if pool is None:
            return self._new_async_client(key)
        if key not in pool:
            pool[key] = self._new_async_client(key)
        return pool[key]

    def refresh_client(self, api_key: Optional[str] = None) -> anthropic.AsyncAnthropic:
        key = self._resolve_key(api_key)
        client = self._new_async_client(key)
        pool = self._current_pool()
        if pool is not None:
            pool[key] = client
        return client

    def get_raw_client(self, api_key: Optional[str] = None) -> Any:
        return self.get_client(api_key)

    def _get_sync_client(self, api_key: Optional[str] = None) -> anthropic.Anthropic:
        key = self._resolve_key(api_key)
        if key not in self._sync_client_pool:
            self._sync_client_pool[key] = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        return self._sync_client_pool[key]

    def list_models(self, api_key: Optional[str] = None) -> List[str]:
        client = self._get_sync_client(api_key)
        names = []
        for model in client.models.list():
            model_id = str(getattr(model, "id", "") or "")
            if model_id.startswith("claude-") and model_id not in names:
                names.append(model_id)
        return names

    def check_login(self, api_key: Optional[str] = None, verify: bool = False) -> bool:
        if not self._resolve_key(api_key):
            return False
        if not verify:
            return True
        try:
            return bool(self.list_models(api_key))
        except Exception:
            return False

    @staticmethod
    async def _stream_final(client: anthropic.AsyncAnthropic, params: Dict[str, Any]):
        async with client.beta.messages.stream(**params) as stream:
            return await stream.get_final_message()

    def _build_params(self, message: str, setting: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        model_name = setting.get("model_name") or DEFAULT_MODEL

        source_text = setting.get("source_text")
        assist = (
            isinstance(source_text, str) and bool(source_text.strip())
            and needs_translation_assist(model_name)
        )
        content = build_translate_message(source_text) if assist else message

        params: Dict[str, Any] = {
            "model": model_name,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "messages": [{"role": "user", "content": content}],
        }
        system_instruction = setting.get("system_instruction")
        if system_instruction:
            params["system"] = system_instruction

        effort = build_effort(setting.get("thinking_budget"))
        if effort is None and assist:
            effort = TRANSLATION_DEFAULT_EFFORT
        if setting.get("no_effort"):
            effort = None
        if effort:
            params["output_config"] = {"effort": effort}
        return params, assist

    async def send_text(self, message: str, setting: Optional[Dict[str, Any]] = None) -> AiResponse:
        setting = setting or {}
        client = self.get_client(setting.get("api_key"))

        params, assist = self._build_params(message, setting)
        params["betas"] = [FALLBACK_BETA]
        params["fallbacks"] = FALLBACKS

        # temperature / top_p는 현재 API에서 400이므로 보내지 않는다. safety_settings는 Gemini 전용.

        try:
            message_obj = await self._stream_final(client, params)
        except anthropic.BadRequestError as e:
            if "output_config" in params and is_effort_request_error(e):
                params.pop("output_config")
                message_obj = await self._stream_final(client, params)
            else:
                raise

        if message_obj.stop_reason == "refusal":
            return AiResponse(text="", raw_response=message_obj)

        if message_obj.stop_reason == "max_tokens":
            # 잘린 글을 돌려주면 번역 검증이 마지막 시도에서 줄 수 불일치를 받아들여 잘린 번역이 저장될 수 있다.
            # 예외로 올리면 호출한 쪽의 재시도·분할(번역)이나 다음 회차 재시도(용어집)가 처리한다.
            raise OutputTruncatedError(f"출력이 max_tokens({MAX_OUTPUT_TOKENS})에서 잘렸습니다.")

        text = "".join(block.text for block in message_obj.content if block.type == "text")
        if assist:
            text = strip_source_tags(text)
        return AiResponse(text=text, raw_response=message_obj)

    def build_batch_request(self, custom_id: str, message: str, setting: Dict[str, Any]) -> Dict[str, Any]:
        params, _ = self._build_params(message, setting or {})
        return {"custom_id": custom_id, "params": params}

    def submit_batch(self, requests: List[Dict[str, Any]], api_key: Optional[str] = None) -> str:
        batch = self._get_sync_client(api_key).messages.batches.create(requests=requests)
        return batch.id

    def retrieve_batch(self, batch_id: str, api_key: Optional[str] = None) -> Dict[str, Any]:
        batch = self._get_sync_client(api_key).messages.batches.retrieve(batch_id)
        rc = batch.request_counts
        return {
            "status": batch.processing_status,
            "counts": {
                "processing": int(getattr(rc, "processing", 0) or 0),
                "succeeded": int(getattr(rc, "succeeded", 0) or 0),
                "errored": int(getattr(rc, "errored", 0) or 0),
                "canceled": int(getattr(rc, "canceled", 0) or 0),
                "expired": int(getattr(rc, "expired", 0) or 0),
            },
        }

    def iter_batch_results(self, batch_id: str, api_key: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        client = self._get_sync_client(api_key)
        for item in client.messages.batches.results(batch_id):
            yield self._classify_batch_item(item)

    @staticmethod
    def _classify_batch_item(item: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "custom_id": item.custom_id, "kind": "errored", "text": "", "detail": "", "error_type": "",
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        result = item.result
        rtype = getattr(result, "type", "")

        if rtype == "succeeded":
            msg = result.message
            usage = getattr(msg, "usage", None)
            out["usage"] = {
                "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            }
            stop = getattr(msg, "stop_reason", None)
            if stop == "refusal":
                details = getattr(msg, "stop_details", None)
                out["kind"] = "refusal"
                out["detail"] = str(getattr(details, "category", None) or "refusal")
            elif stop == "max_tokens":
                out["kind"] = "max_tokens"
                out["detail"] = "출력 잘림"
            else:
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                if needs_translation_assist(getattr(msg, "model", "")):
                    text = strip_source_tags(text)
                if text.strip():
                    out["kind"] = "ok"
                    out["text"] = text
                else:
                    out["kind"] = "empty"
        elif rtype == "errored":
            resp = getattr(result, "error", None)
            err = getattr(resp, "error", None) or resp
            etype = str(getattr(err, "type", None) or "error")
            emsg = getattr(err, "message", None) or ""
            out["kind"] = "errored" if etype in BATCH_TRANSIENT_ERROR_TYPES else "request_error"
            out["error_type"] = etype
            out["detail"] = f"{etype}: {emsg}"
        elif rtype in ("canceled", "expired"):
            out["kind"] = rtype
        else:
            out["detail"] = f"unknown result type: {rtype}"
        return out

    def cancel_batch(self, batch_id: str, api_key: Optional[str] = None) -> None:
        self._get_sync_client(api_key).messages.batches.cancel(batch_id)

    def is_rate_limit_error(self, err: Exception) -> bool:
        if isinstance(err, anthropic.RateLimitError):
            return True
        return isinstance(err, anthropic.APIStatusError) and err.status_code == 529

    def extract_retry_delay(self, err: Exception) -> float:
        response = getattr(err, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            try:
                return float(headers.get("retry-after")) + 1.0
            except (TypeError, ValueError):
                pass
        return super().extract_retry_delay(err)

    def is_connection_error(self, err: Exception) -> bool:
        return isinstance(err, anthropic.APIConnectionError)
