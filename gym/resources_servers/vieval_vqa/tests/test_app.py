"""vieval_vqa's tests: the verifier fixture, the reward modes, the multi-reward contract, the /verify
route, and the committed example rows. `gym env test --resources-server vieval_vqa` runs them."""

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from nemo_gym.base_resources_server import BaseRunRequest, ReverifyMode
from nemo_gym.server_utils import ServerClient
from nemo_gym.verifier_fixture import exercise_verifier_fixture
from pydantic import ValidationError

from ..app import (
    VERIFIER_FIXTURE,
    VievalVqaResourcesServer,
    VievalVqaResourcesServerConfig,
    VievalVqaRunRequest,
    VievalVqaVerifier,
    VievalVqaVerifyRequest,
    gymio,
)

SERVER = Path(__file__).resolve().parents[1]
GYM = SERVER.parents[1]
CASES = [
    json.loads(line)
    for line in (SERVER / "tests" / "verifier_cases.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
DOT = "MTVQA reference with a dot: fair 1 (its official scorer gives 0)"
EXAMPLES = sorted(GYM.glob("benchmarks/*/data/example.jsonl")) + [SERVER / "data" / "example.jsonl"]


def raw(name: str) -> dict:
    return json.loads(json.dumps(next(c for c in CASES if c["name"] == name)["request"]))


def request(name: str, answer: str | None = None) -> VievalVqaVerifyRequest:
    req = raw(name)
    if answer is not None:
        req["response"]["output"][-1]["content"][0]["text"] = answer
    return VievalVqaVerifyRequest.model_validate(req)


def response(text: str) -> dict:
    return {
        "id": "r",
        "created_at": 0,
        "model": "test",
        "object": "response",
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
        "output": [
            {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }


def run(mode: str, req: VievalVqaVerifyRequest):
    return asyncio.run(VievalVqaVerifier(mode).verify(req))


def server(mode: str) -> VievalVqaResourcesServer:
    config = VievalVqaResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="", reward_mode=mode)
    return VievalVqaResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def test_the_verifier_fixture_passes() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="unknown"
        )
    )


def test_the_fixture_covers_the_required_cases() -> None:
    kinds = {c["kind"] for c in CASES}
    assert kinds == {"full_reward", "zero_reward", "malformed"}
    assert len(CASES) >= 20


def test_reward_modes_on_an_mtvqa_reference_with_a_dot() -> None:
    req = request(DOT)
    evaluation, official, train = (run(mode, req) for mode in ("eval", "official", "train"))
    assert (evaluation.reward, official.reward, train.reward) == (1.0, 0.0, 1.0)
    assert (evaluation.accuracy_fair, evaluation.accuracy_official) == (1.0, 0.0)
    assert evaluation.vieval_score["metric"] == "substring" and train.vieval_score["metric"] == "exact"


def test_a_rambling_answer_pays_in_eval_but_never_in_train() -> None:
    req = request(DOT, answer="Giá ghi trên bảng là 50.000 đồng cho mỗi ly")
    assert run("eval", req).reward == 1.0  # MTVQA's own rule: the reference is inside the answer
    train = run("train", req)
    assert train.reward == 0.0 and train.reward_components["accuracy_fair"] == 0.0


def test_no_diacritics_scores_zero_in_every_mode_and_shows_in_the_fold_diagnostic() -> None:
    for mode in gymio.REWARD_MODES:
        res = run(mode, request("no diacritics: 0 (the fold diagnostic is 1)"))
        assert res.reward == 0.0 and res.fold_only == 1.0
        assert "fold_only" not in res.reward_components
        assert res.vieval_score["ladder"]["exact"]["fold"] == 1.0


def test_language_fidelity() -> None:
    english = run("eval", request("English answer (vi_fidelity 0)"))
    assert english.vi_fidelity == 0.0 and english.vieval_score["lang_answer"] == "en"
    han = run("eval", request("Han characters leak in (vi_fidelity 0)"))
    assert han.vi_fidelity == 0.0 and han.vieval_score["leaks"] == ["han"]
    assert run("eval", request("tone placement: hoà for hòa")).vi_fidelity == 1.0


def test_closed_answers_are_read_the_vietnamese_way() -> None:
    no = run("eval", request("'không đúng' reads as no"))
    assert no.vieval_score["parsed_value"] == "no" and no.format_ok == 1.0
    letter = run("eval", request("'Đáp án: B' reads as B"))
    assert letter.vieval_score["parsed_value"] == "B" and letter.format_ok == 1.0
    unread = run("eval", request("'Đáp án: B' reads as B", answer="Tôi không biết"))
    assert unread.reward == 0.0 and unread.format_ok == 0.0


def test_an_empty_answer_scores_zero_with_format_ok_zero() -> None:
    for name in ("empty answer", "no assistant message"):
        res = run("eval", request(name))
        assert (res.reward, res.format_ok, res.vi_fidelity) == (0.0, 0.0, 0.0)


def test_the_multi_reward_contract_returns_all_three_forms() -> None:
    res = run("eval", request("exact answer"))
    assert set(res.reward_components) == set(gymio.COMPONENTS)
    for key, value in res.reward_components.items():
        assert getattr(res, key) == value
    assert res.reward == res.accuracy_fair == 1.0


def test_the_server_config_sets_the_reward_mode() -> None:
    res = asyncio.run(server("official").verify(request(DOT)))
    assert res.reward == 0.0 and res.reward_mode == "official"
    with pytest.raises(ValidationError):
        VievalVqaResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="", reward_mode="fold")
    assert VievalVqaResourcesServerConfig.REVERIFY_MODE == ReverifyMode.STATELESS


def test_verify_over_http() -> None:
    from fastapi.testclient import TestClient

    client = TestClient(server("eval").setup_webserver())
    ok = client.post("/verify", json=raw("exact answer"))
    assert ok.status_code == 200 and ok.json()["reward"] == 1.0
    assert ok.json()["reward_components"]["vi_fidelity"] == 1.0
    assert client.post("/verify", json=raw("unknown task")).status_code == 422


def test_a_saved_rollout_sent_back_is_scored_afresh() -> None:
    saved = run("eval", request(DOT)).model_dump(mode="json")  # holds reward, components, vieval_score
    saved["failure_kind"] = "stale"
    again = run("official", VievalVqaVerifyRequest.model_validate(saved))
    assert (again.reward, again.reward_mode, again.failure_kind) == (0.0, "official", None)
    client_res = asyncio.run(server("train").verify(VievalVqaVerifyRequest.model_validate(saved)))
    assert client_res.reward == 1.0 and client_res.vieval_score["metric"] == "exact"


def test_a_response_under_a_json_schema_format_verifies() -> None:
    """A time span asked under vieval's constraint (`export --structured`) sends a JSON schema as
    `text.format`, and the model's Responses object echoes it. Its `schema` field is `schema_` by name, so
    a dump without aliases cannot be validated again: every such rollout failed with HTTP 500, and Gym
    0.7.0 stops the whole collection on one."""
    req = raw("exact answer")
    req["response"]["text"] = {"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}}
    res = run("eval", VievalVqaVerifyRequest.model_validate(req))
    assert res.reward == 1.0 and res.response.text.format.schema_ == {"type": "object"}
    from fastapi.testclient import TestClient

    ok = TestClient(server("eval").setup_webserver()).post("/verify", json=req)
    assert ok.status_code == 200 and ok.json()["response"]["text"]["format"]["schema"] == {"type": "object"}


def test_an_item_without_a_reference_is_measured_not_scored() -> None:
    req = raw("exact answer")
    req["vieval"]["references"] = []
    req["vieval"]["scoring"]["references"] = "withheld"
    res = run("eval", VievalVqaVerifyRequest.model_validate(req))
    assert res.reward == 0.0 and res.mask_sample is True and res.vieval_score["scored"] is False


def test_a_failed_model_call_is_masked_and_named_not_scored_zero() -> None:
    """vLLM's 400 (the prompt and max tokens exceed the context) reaches the verifier as vllm_model's empty
    completion cut for length, without usage: no answer, so masked and named, never a wrong answer for Gym
    to average in. An empty answer the model gave is still an answer."""
    req = raw("exact answer")
    req["response"].update(status="incomplete", incomplete_details={"reason": "max_output_tokens"}, usage=None)
    req["response"]["output"][-1]["content"][0]["text"] = ""
    res = run("eval", VievalVqaVerifyRequest.model_validate(req))
    assert (res.reward, res.mask_sample, res.failure_kind) == (0.0, True, "agent_request_failed")
    assert "context" in res.failure_reason
    empty = run("eval", request("empty answer"))
    assert (empty.reward, empty.mask_sample, empty.failure_kind) == (0.0, False, None)


def test_the_committed_examples_and_fixture_are_what_make_examples_writes() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_examples", GYM / "tools" / "make_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0, "run: python3 gym/tools/make_examples.py"


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.parent.parent.name)
def test_example_rows_are_valid_inputs_and_their_references_score_one(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows
    for row in rows:
        BaseRunRequest.model_validate(row)  # what `gym env validate` checks
        VievalVqaRunRequest.model_validate(row)
        task = row["vieval"]
        assert row["responses_create_params"]["input"][-1]["content"][0]["type"] == "input_image"
        reference = task["references"][0]
        answer = "{" + reference + "}" if task["task"] == "choice" else reference
        res = run("eval", VievalVqaVerifyRequest.model_validate(row | {"response": response(answer)}))
        assert res.reward == 1.0, (task["id"], answer)


def test_a_video_row_reaches_vllm_as_the_request_a_vieval_run_sends(tmp_path: Path) -> None:
    """Gym 0.7.0's Responses schema takes an ``input_video`` part, and the converter vllm_model uses turns it
    into the chat ``video_url`` part: an exported video row, validated and converted the way Gym does it,
    is the request `vieval run` sends, in both media modes, constraints included. Synthetic data only."""
    from nemo_gym.responses_converter import VLLMConverter

    from vieval.data import write_benchmark
    from vieval.run import Endpoint, build_request

    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "a.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)))  # never decoded here
    asks = [
        ("open", "Mô tả khung cảnh ở ngã tư.", ["ngã tư có đèn tín hiệu"], None),
        ("yes_no", "Có va chạm giữa hai xe không?", ["Có"], None),
        ("choice", "Xe nào gây ra va chạm?", ["B"], {"A": "Xe tải trắng", "B": "Xe máy đỏ"}),
        ("temporal", "Va chạm xảy ra khi nào?", ['{"start": "00:01.0", "end": "00:03.0"}'], None),
    ]
    items = [
        {"id": f"clips/test/{n}", "task": task, "question": q, "lang": "vi", "video": "a.mp4", "answers": refs}
        | ({"choices": choices} if choices else {})
        for n, (task, q, refs, choices) in enumerate(asks)
    ]
    card = {"name": "clips", "lang": "vi", "metrics": ["f1", "exact"], "primary": "f1", "media_root": "../videos"}
    bench = write_benchmark(tmp_path / "clips", card, {"test": items})
    converter = VLLMConverter(return_token_id_information=False, uses_reasoning_parser=False)
    for media, mode in (("file", "file"), ("data", "base64")):
        ep = Endpoint(url="http://x/v1", video_mode=mode, thinking=False)
        for row, item in zip(gymio.export_rows(bench, media=media, structured=True), bench.items(), strict=True):
            request = BaseRunRequest.model_validate(row)  # what `gym env validate` checks
            VievalVqaRunRequest.model_validate(row)
            chat = converter.responses_to_chat_completion_create_params(request.responses_create_params)
            body = build_request(bench, item, ep, "m", "vi")
            assert chat.messages[-1]["content"] == body["messages"][-1]["content"], (media, item["task"])
            assert (chat.max_tokens, chat.temperature) == (body["max_tokens"], body["temperature"])
            assert chat.response_format == body.get("response_format")  # the time span's JSON schema
            # vllm_model merges these two metadata strings into the body it sends to vLLM
            assert json.loads(chat.metadata["chat_template_kwargs"]) == body["chat_template_kwargs"]
            extra = json.loads(chat.metadata.get("extra_body", "{}"))
            assert extra.get("structured_outputs") == body.get("structured_outputs")
        url = chat.messages[-1]["content"][0]["video_url"]["url"]
        assert url.startswith("file:///" if media == "file" else "data:video/mp4;base64,")
