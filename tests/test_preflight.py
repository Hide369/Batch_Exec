import dataclasses

import httpx
import pytest

from godoc_agent.config import load_settings
from godoc_agent.preflight import preflight

BASE_URL = "http://127.0.0.1:8000"


def settings_for(model: str, api_key: str = ""):
    return dataclasses.replace(load_settings(), llm_base_url=BASE_URL, model=model, llm_api_key=api_key)


def client_returning(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def models_response(*ids: str):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{BASE_URL}/v1/models"
        return httpx.Response(200, json={"object": "list", "data": [{"id": i} for i in ids]})

    return handler


async def test_passes_when_vllm_serves_the_alias():
    # vLLM の --served-model-name で付けた別名がそのまま一覧に出る
    async with client_returning(models_response("claude-sonnet-4-5")) as client:
        await preflight(settings_for("claude-sonnet-4-5"), client=client)


async def test_passes_for_ollama_tag_without_latest_suffix():
    # Ollama に戻した場合、一覧には :latest 付きで出るが LLM_MODEL はタグなしで書いてある
    async with client_returning(models_response("qwen3-coder-next:latest")) as client:
        await preflight(settings_for("qwen3-coder-next"), client=client)


async def test_missing_model_lists_served_names():
    async with client_returning(models_response("qwen3-coder-next")) as client:
        with pytest.raises(RuntimeError, match="claude-sonnet-4-5.*qwen3-coder-next"):
            await preflight(settings_for("claude-sonnet-4-5"), client=client)


async def test_unreachable_server_is_reported_with_url():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    async with client_returning(handler) as client:
        with pytest.raises(RuntimeError, match="接続できません.*8000"):
            await preflight(settings_for("claude-sonnet-4-5"), client=client)


async def test_http_error_is_reported():
    async with client_returning(lambda r: httpx.Response(500, text="boom")) as client:
        with pytest.raises(RuntimeError, match="500"):
            await preflight(settings_for("claude-sonnet-4-5"), client=client)


async def test_api_key_is_sent_as_bearer_token():
    # LiteLLM は master_key がないと /v1/models も 401 で断る
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") != "Bearer sk-gateway":
            return httpx.Response(401)
        return models_response("claude-opus-4-6")(request)

    async with client_returning(handler) as client:
        await preflight(settings_for("claude-opus-4-6", api_key="sk-gateway"), client=client)


async def test_no_authorization_header_without_api_key():
    # vLLM へ直接つなぐ場合（鍵なし）は、従来どおり認証ヘッダーを送らない
    def handler(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        return models_response("claude-opus-4-6")(request)

    async with client_returning(handler) as client:
        await preflight(settings_for("claude-opus-4-6"), client=client)


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_error_points_to_llm_api_key(status):
    async with client_returning(lambda r: httpx.Response(status)) as client:
        with pytest.raises(RuntimeError, match=f"HTTP {status}.*LLM_API_KEY"):
            await preflight(settings_for("claude-opus-4-6", api_key="wrong"), client=client)


async def test_unexpected_body_is_reported():
    async with client_returning(lambda r: httpx.Response(200, json={"models": []})) as client:
        with pytest.raises(RuntimeError, match="/v1/models"):
            await preflight(settings_for("claude-sonnet-4-5"), client=client)
