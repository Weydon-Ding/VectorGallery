#!/usr/bin/env python3
"""Opt-in integration test for the real index CLI command."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

RUN_INTEGRATION = os.getenv("VECTORGALLERY_RUN_INDEX_INTEGRATION") == "1"


@pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason=(
        "Set VECTORGALLERY_RUN_INDEX_INTEGRATION=1, VECTORGALLERY_INTEGRATION_PROJECT_DIR, "
        "and VECTORGALLERY_INDEX_IMAGE_DIR to run the real index command."
    ),
)
def test_index_command():
    """Run the real index command only when an integration environment is configured."""
    project_dir = Path(os.environ["VECTORGALLERY_INTEGRATION_PROJECT_DIR"]).expanduser().resolve()
    image_dir = Path(os.environ["VECTORGALLERY_INDEX_IMAGE_DIR"]).expanduser().resolve()

    assert project_dir.exists(), f"Project directory does not exist: {project_dir}"
    assert image_dir.exists(), f"Image directory does not exist: {image_dir}"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "client.app.main",
            "index",
            "--directory",
            str(image_dir),
        ],
        cwd=project_dir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, (
        f"index command failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
