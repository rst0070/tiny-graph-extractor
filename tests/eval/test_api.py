import litellm
import pytest

from src.eval.api import MODEL_REGISTRY, APIExtractor


ALIAS = "gemini-2.5-flash-lite"


def _response(content: str | None):
    """Minimal stand-in for a litellm ModelResponse."""

    class Message:
        pass

    class Choice:
        pass

    class Response:
        pass

    msg = Message()
    msg.content = content
    choice = Choice()
    choice.message = msg
    resp = Response()
    resp.choices = [choice]
    return resp


@pytest.fixture
def env_ok(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "validate_environment",
        lambda model: {"keys_in_environment": True, "missing_keys": []},
    )


def test_unknown_alias_raises():
    with pytest.raises(ValueError, match="Unknown API model"):
        APIExtractor(model="not-a-model")


def test_missing_credentials_raise_at_init(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "validate_environment",
        lambda model: {
            "keys_in_environment": False,
            "missing_keys": ["GEMINI_API_KEY"],
        },
    )
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        APIExtractor(model=ALIAS)


def test_extract_batch_parses_and_preserves_order(env_ok, monkeypatch):
    outputs = [
        '```json\n{"entities": ["A", "B"], '
        '"relations": [{"head": "A", "relation": "r", "tail": "B"}]}\n```',
        '{"entities": [], "relations": []}',
    ]
    calls: list[dict] = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return _response(outputs[len(calls) - 1])

    monkeypatch.setattr(litellm, "completion", fake_completion)

    extractor = APIExtractor(model=ALIAS)
    results = extractor.extract_batch(["text one", "text two"])

    assert [r.raw_output for r in results] == outputs
    assert results[0].graph is not None
    assert results[0].graph.entities == ["A", "B"]
    assert results[1].graph is not None
    assert results[1].graph.relations == []

    assert calls[0]["model"] == MODEL_REGISTRY[ALIAS].model
    assert calls[0]["messages"][-1]["content"].endswith("text one")
    for key, value in MODEL_REGISTRY[ALIAS].completion_kwargs.items():
        assert calls[0][key] == value


def test_unparseable_output_is_a_parse_failure(env_ok, monkeypatch):
    monkeypatch.setattr(
        litellm, "completion", lambda **kwargs: _response("not json at all")
    )

    (result,) = APIExtractor(model=ALIAS).extract_batch(["text"])

    assert result.graph is None
    assert result.raw_output == "not json at all"


def test_api_error_becomes_sentinel_not_exception(env_ok, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(litellm, "completion", boom)

    (result,) = APIExtractor(model=ALIAS).extract_batch(["text"])

    assert result.graph is None
    assert result.raw_output.startswith("<api_error>")
    assert "rate limited" in result.raw_output


def test_none_content_is_a_parse_failure(env_ok, monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _response(None))

    (result,) = APIExtractor(model=ALIAS).extract_batch(["text"])

    assert result.graph is None
    assert result.raw_output == ""
