# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--ignore-trace-delays`` on Mooncake traces, with and without fixed schedule."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import orjson
import pytest
from pytest import param

from aiperf.common.models import Turn
from aiperf.config.dataset.resolver import DatasetResolver
from aiperf.dataset.loader.mooncake_trace import MooncakeTraceDatasetLoader
from tests.unit.dataset.loader.conftest import make_weka_run

RECORDED_TIMING = [(100, None), (None, 5_000)]
STRIPPED_TIMING = [(None, None), (None, None)]


@pytest.fixture
def prompt_generator() -> Mock:
    generator = Mock()
    generator.generate.return_value = "Generated prompt"
    generator._build_token_sequence.return_value = [1, 2, 3, 4, 5]
    return generator


def _load_turns(
    tmp_path: Path,
    prompt_generator: Mock,
    content: dict[str, Any],
    *,
    ignore_trace_delays: bool,
    fixed_schedule: bool,
) -> list[Turn]:
    rows = [
        {"session_id": "s1", "timestamp": 100, **content},
        {"session_id": "s1", "delay": 5_000, **content},
    ]
    path = tmp_path / "mooncake.jsonl"
    path.write_bytes(b"\n".join(orjson.dumps(row) for row in rows))
    loader = MooncakeTraceDatasetLoader(
        filename=str(path),
        prompt_generator=prompt_generator,
        run=make_weka_run(
            ignore_trace_delays=ignore_trace_delays,
            fixed_schedule_start_offset=0 if fixed_schedule else None,
        ),
    )
    conversations = loader.convert_to_conversations(loader.load_dataset())
    return conversations[0].turns


def _timing(turns: list[Turn]) -> list[tuple[float | None, float | None]]:
    return [(turn.timestamp, turn.delay) for turn in turns]


@pytest.mark.parametrize(
    "content",
    [
        param({"input_length": 10, "output_length": 5}, id="synthesized"),
        param({"text_input": "hello", "output_length": 5}, id="text-input"),
        param({"payload": {"prompt": "hello"}}, id="payload"),
        param({"messages": [{"role": "user", "content": "hello"}]}, id="messages"),
    ],
)  # fmt: skip
def test_ignore_trace_delays_strips_timing_from_every_row_shape(
    tmp_path: Path, prompt_generator: Mock, content: dict[str, Any]
) -> None:
    turns = _load_turns(
        tmp_path,
        prompt_generator,
        content,
        ignore_trace_delays=True,
        fixed_schedule=False,
    )
    assert _timing(turns) == STRIPPED_TIMING


@pytest.mark.parametrize(
    "ignore_trace_delays,fixed_schedule,expected",
    [
        param(True, True, RECORDED_TIMING, id="fixed-schedule-wins"),
        param(False, True, RECORDED_TIMING, id="not-requested-fixed-schedule"),
        param(False, False, RECORDED_TIMING, id="not-requested"),
    ],
)  # fmt: skip
def test_recorded_timing_is_kept(
    tmp_path: Path,
    prompt_generator: Mock,
    ignore_trace_delays: bool,
    fixed_schedule: bool,
    expected: list[tuple[float | None, float | None]],
) -> None:
    turns = _load_turns(
        tmp_path,
        prompt_generator,
        {"payload": {"prompt": "hello"}},
        ignore_trace_delays=ignore_trace_delays,
        fixed_schedule=fixed_schedule,
    )
    assert _timing(turns) == expected


@pytest.mark.parametrize(
    "ignore_trace_delays,fixed_schedule,warns",
    [
        param(True, True, True, id="fixed-schedule-overrides-flag"),
        param(True, False, False, id="flag-applies"),
        param(False, True, False, id="flag-not-passed"),
    ],
)  # fmt: skip
def test_resolver_warns_only_when_fixed_schedule_overrides_the_flag(
    caplog: pytest.LogCaptureFixture,
    ignore_trace_delays: bool,
    fixed_schedule: bool,
    warns: bool,
) -> None:
    run = make_weka_run(
        ignore_trace_delays=ignore_trace_delays,
        fixed_schedule_start_offset=0 if fixed_schedule else None,
    )
    with caplog.at_level(logging.WARNING):
        DatasetResolver().resolve(run)
    assert ("--ignore-trace-delays has no effect" in caplog.text) is warns
