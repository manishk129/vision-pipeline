"""vision_pipeline package.

Sets the RTSP-over-TCP option before OpenCV is imported anywhere else in
the package. Importing this package first is what makes UDP packet loss
visible as smeared frames go away.
"""

import os

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

__version__ = "0.1.0"

__all__ = ["__version__"]
