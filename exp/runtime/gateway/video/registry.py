"""Construct video clients for the native gateway's supported dialects."""

from exp.runtime.gateway.video.provider_http import HttpFactory, default_http_factory
from exp.runtime.gateway.video.providers import VideoProviderClient
from exp.runtime.gateway.video.veo import VeoVideoClient
from exp.runtime.gateway.video.xai import XaiVideoClient


def default_video_clients(
    http: HttpFactory = default_http_factory,
) -> dict[str, VideoProviderClient]:
    """Build the client registry keyed by dialect.

    Args:
        http: The HTTP client factory every client shares.

    Returns:
        One client per supported dialect.
    """
    return {
        VeoVideoClient.dialect: VeoVideoClient(http=http),
        XaiVideoClient.dialect: XaiVideoClient(http=http),
    }
