"""Performance setup: OpenCV CPU optimizations, multithreading, and OpenCL (GPU) offload."""

import cv2


def setup_performance() -> dict:
    """Configure OpenCV for best performance and report what is active.

    Returns a dict with keys: opencl (bool), device (str), threads (int).
    """
    info = {"opencl": False, "device": "CPU", "threads": 1}

    try:
        cv2.setUseOptimized(True)
    except cv2.error:
        pass

    try:
        cv2.setNumThreads(cv2.getNumberOfCPUs())
    except cv2.error:
        pass
    info["threads"] = cv2.getNumThreads()

    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            if cv2.ocl.useOpenCL():
                info["opencl"] = True
                try:
                    dev = cv2.ocl.Device.getDefault()
                    info["device"] = dev.name()
                except cv2.error:
                    info["device"] = "OpenCL device"
    except cv2.error:
        pass

    return info


def hw_mode_string(info: dict) -> str:
    if info.get("opencl"):
        return f"GPU (OpenCL): {info.get('device', '?')}"
    return f"CPU ({info.get('threads', 1)} threads)"
