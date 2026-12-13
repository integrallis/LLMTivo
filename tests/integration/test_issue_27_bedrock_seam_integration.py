"""#27: what Bedrock itself answers a caller it does not know.

No AWS account is available to this suite, so the credentials are made up and the answer is a
refusal. It is a real one: signed, sent, parsed and raised by boto3."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import boto3
import pytest

from llmtivo.bedrock import patched_bedrock

from .conftest import twice

if TYPE_CHECKING:
    from llmtivo import Recorder

ASK: dict[str, Any] = {
    "modelId": "anthropic.claude-3-haiku-20240307-v1:0",
    "messages": [{"role": "user", "content": [{"text": "Reply with the single word PONG."}]}],
}


@pytest.mark.parametrize("operation", ["converse", "converse_stream"])
def test_a_refusal_by_bedrock_replays(llmtivo, operation):
    def app(recorder: Recorder) -> tuple[str, int]:
        client = boto3.client(
            "bedrock-runtime",
            region_name="us-east-1",
            aws_access_key_id="made-up",
            aws_secret_access_key="made-up",
        )
        with patched_bedrock(recorder), pytest.raises(client.exceptions.ClientError) as error:
            getattr(client, operation)(**ASK)
        return str(error.value), error.value.response["ResponseMetadata"]["HTTPStatusCode"]

    live, replayed = twice(llmtivo, app)
    assert "UnrecognizedClientException" in live[0]
    assert live[1] == 403
    assert replayed == live
