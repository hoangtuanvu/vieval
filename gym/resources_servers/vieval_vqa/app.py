"""vieval_vqa: a NeMo Gym verifier for Vietnamese visual question answering, scored by vieval.

Each row is stateless: its ``vieval`` block (written by ``python -m vieval.gymio export``) carries the
item and its benchmark card's scoring fields. ``verify`` takes the final assistant text of the rollout
(reasoning items skipped, a ``<think>`` block removed as vieval's runs remove it) and scores it with
``vieval.score.score_item``, so the reward is the number vieval reports for the same answer.

``reward_mode`` (server config) picks the scalar reward:
  eval      the fair primary score (default)
  official  the benchmark's official scorer as written
  train     the fair score of a metric that never pays for containment (``substring`` / ``contains``)
Every mode also returns the multi-reward contract (``reward_components`` plus one top-level field
each: accuracy_fair, accuracy_official, vi_fidelity, format_ok) and diagnostics in ``vieval_score``.
Diacritic folding is a diagnostic (``fold_only``), never a reward. A failed model call (vLLM's 400 that
vllm_model turns into an empty completion, a response that says it failed) is no answer: reward 0,
``mask_sample`` (Gym leaves it out of its means, as vieval leaves it out of its scores) and
``failure_kind`` agent_request_failed with the reason.
"""

import sys
from pathlib import Path
from typing import Any, ClassVar, Literal

from nemo_gym.base_resources_server import (
    BaseMultiRewardVerifyResponse,
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.verifier_fixture import VerifierFixture
from pydantic import ConfigDict, Field, model_validator

_REPO = Path(__file__).resolve().parents[3]
try:
    from vieval import gymio
except ModuleNotFoundError as missing:  # pragma: no cover - depends on how Gym built this venv
    # requirements.txt installs vieval from this repository (-e ../../..), but NeMo Gym 0.7.0 drops every
    # requirements line holding "../.." when an installed (wheel) Gym builds the venv. vieval is standard
    # library only, so the checkout this server lives in serves as well.
    if missing.name != "vieval" or not (_REPO / "vieval" / "gymio.py").is_file():
        raise
    sys.path.insert(0, str(_REPO))
    from vieval import gymio

if __package__:  # imported as resources_servers.vieval_vqa.app (or vieval_vqa.app in tests)
    from .task_data import VievalTask
else:  # run as a script (python app.py, how Gym starts it) or imported with this folder on sys.path
    from task_data import VievalTask


RewardMode = Literal["eval", "official", "train"]


class VievalVqaResourcesServerConfig(BaseResourcesServerConfig):
    # The reward depends only on the request and this config, so saved rollouts can be verified again.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    reward_mode: RewardMode = "eval"


class CheckedVievalTask(VievalTask):
    @model_validator(mode="after")
    def _vieval_rules(self) -> "CheckedVievalTask":
        gymio.check_task(self.model_dump())  # no fold level, no contains primary, a choice item has options
        return self


class VievalVqaRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    vieval: CheckedVievalTask


class VievalVqaVerifyRequest(VievalVqaRunRequest, BaseVerifyRequest):
    pass


class VievalVqaVerifyResponse(BaseMultiRewardVerifyResponse):
    model_config = ConfigDict(extra="allow")

    vieval: CheckedVievalTask
    reward_mode: RewardMode
    # The reward components, also top-level so Gym's aggregate metrics report each one.
    accuracy_fair: float = 0.0
    accuracy_official: float = 0.0
    vi_fidelity: float = 0.0
    format_ok: float = 0.0
    # Right except for diacritics: a diagnostic, never part of a reward.
    fold_only: float = 0.0
    vieval_score: dict[str, Any] = Field(default_factory=dict)


class VievalVqaScorer:
    """The scoring half, shared by the web server and the standalone verifier; subclasses provide
    ``reward_mode`` (not annotated here, so Pydantic does not take it for a server field)."""

    async def verify(self, body: VievalVqaVerifyRequest) -> VievalVqaVerifyResponse:
        result = gymio.verify(body.vieval.model_dump(), body.response.model_dump(mode="json"), self.reward_mode)
        components = result.pop("components")
        reward = result.pop("reward")
        failed = result.get("error")  # the model call failed: no answer, not a wrong one
        diagnostics = {k: v for k, v in result.items() if k != "mask_sample"}
        # One dict: a saved rollout sent back (it already holds a reward, its components and diagnostics)
        # is scored afresh rather than failing on repeated keyword arguments. By alias: a field such as a
        # JSON-schema text format's `schema` (`schema_` by name) must come back under the name it is read by.
        data = body.model_dump(by_alias=True)
        data.update(
            reward=reward,
            reward_components=components,
            reward_mode=self.reward_mode,
            **components,
            fold_only=float(result["fold_only"]),
            vieval_score=diagnostics,
            mask_sample=result["mask_sample"],
            failure_kind="agent_request_failed" if failed else None,
            failure_reason=failed or (None if result["scored"] else "the item has no reference: measured, not scored"),
        )
        return VievalVqaVerifyResponse(**data)


class VievalVqaVerifier(VievalVqaScorer):
    """The verifier without a web server (the verifier fixture and gym/tools/parity.py use it)."""

    def __init__(self, reward_mode: str = "eval") -> None:
        if reward_mode not in gymio.REWARD_MODES:
            raise ValueError(f"reward_mode {reward_mode!r} is not one of {gymio.REWARD_MODES}")
        self.reward_mode = reward_mode


class VievalVqaResourcesServer(VievalVqaScorer, SimpleResourcesServer):
    ray_enabled = False

    config: VievalVqaResourcesServerConfig

    @property
    def reward_mode(self) -> str:
        return self.config.reward_mode


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=VievalVqaVerifier,
    request_model=VievalVqaVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    VievalVqaResourcesServer.run_webserver()
