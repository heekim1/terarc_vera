from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from usage.token_usage import TokenUsage, TokenUsageTracker, _anthropic_billed_input_tokens, _parse_llm_output_usage


def test_parse_openai_style_usage():
    inp, out, total = _parse_llm_output_usage(
        {"token_usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}}
    )
    assert (inp, out, total) == (12, 8, 20)


def test_parse_anthropic_raw_usage_with_cache():
    inp, out, total = _parse_llm_output_usage(
        {
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_input_tokens": 5000,
                "cache_creation_input_tokens": 300,
            }
        }
    )
    assert inp == 6300
    assert out == 200
    assert total == 6500


def test_anthropic_billed_input_nested_cache_creation():
    billed = _anthropic_billed_input_tokens(
        {
            "input_tokens": 100,
            "cache_read_input_tokens": 50,
            "cache_creation_input_tokens": 999,
            "cache_creation": {"ephemeral_5m_input_tokens": 400, "ephemeral_1h_input_tokens": 100},
        }
    )
    assert billed == 650  # 100 + 50 + 400 + 100; generic cache_creation ignored


def test_callback_counts_once_per_llm_call():
    tracker = TokenUsageTracker()
    tracker.callback.on_llm_end(
        LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=AIMessage(
                            content="ok",
                            usage_metadata={
                                "input_tokens": 1000,
                                "output_tokens": 50,
                                "total_tokens": 1050,
                            },
                        )
                    )
                ]
            ],
            llm_output={
                "usage": {
                    "input_tokens": 400,
                    "output_tokens": 50,
                    "cache_read_input_tokens": 600,
                }
            },
        )
    )
    data = tracker.to_dict()
    assert data["input_tokens"] == 1000
    assert data["output_tokens"] == 50
    assert data["total_tokens"] == 1050
    assert data["llm_calls"] == 1


def test_tracker_records_query_answer_estimates():
    tracker = TokenUsageTracker()
    tracker.usage.add(100, 50, 150)
    tracker.record_query_answer("What is EZH2?", "EZH2 is a histone methyltransferase.")
    data = tracker.to_dict()
    assert data["input_tokens"] == 100
    assert data["output_tokens"] == 50
    assert data["total_tokens"] == 150
    assert data["query_tokens"] > 0
    assert data["answer_tokens"] > 0
    assert data["llm_calls"] == 1


def test_token_usage_merge():
    usage = TokenUsage()
    usage.add(10, 5, 15)
    usage.add(20, 10, 30)
    assert usage.input_tokens == 30
    assert usage.output_tokens == 15
    assert usage.total_tokens == 45
    assert usage.llm_calls == 2
