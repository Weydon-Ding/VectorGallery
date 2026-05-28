#!/usr/bin/env python3
"""Regression tests for image byte upload behavior."""

import io
from unittest.mock import MagicMock, patch

from PIL import Image

from client.adapters.model_client import MultimodalModelClient
from client.config import Config


def test_encode_image_from_bytes_posts_bytes_to_multimodal_server():
    """Image bytes are sent to the current local multimodal server API."""
    image = Image.new("RGB", (64, 64), color="red")
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="JPEG")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"embedding": [0.1] * Config.VECTOR_SIZE}

    client = MultimodalModelClient()
    with patch("requests.post", return_value=mock_response) as mock_post:
        result = client.encode_image_from_bytes(image_buffer.getvalue())

    assert result == [0.1] * Config.VECTOR_SIZE
    mock_post.assert_called_once()
    assert mock_post.call_args.args[0] == f"{Config.MULTIMODAL_SERVER_URL}/embedding/image"
    assert "files" in mock_post.call_args.kwargs
