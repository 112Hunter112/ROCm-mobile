"""Fail closed on hardware benchmarks if the laptop's telemetry is unavailable."""

import os
from pathlib import Path


def device_path():
    return Path(os.environ.get("NOOKS_DRM_DEVICE", "/sys/class/drm/card1/device"))


def check_gpu(device=None):
    """Return junction temperature in Celsius after checking the run conditions."""
    device = Path(device) if device is not None else device_path()
    try:
        if (device / "vendor").read_text().strip().lower() != "0x1002":
            raise RuntimeError(f"{device} is not an AMD graphics device")
        if (device / "power_dpm_force_performance_level").read_text().strip() != "low":
            raise RuntimeError(f"{device} must be locked to low clocks")
        readings = []
        for label in device.glob("hwmon/hwmon*/temp*_label"):
            if label.read_text().strip().lower() == "junction":
                sensor = label.with_name(label.name.replace("_label", "_input"))
                readings.append(int(sensor.read_text().strip()) / 1000)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot check {device} telemetry: {exc}") from exc
    if not readings or min(readings) <= 0:
        raise RuntimeError(f"no usable junction reading for {device}")
    if max(readings) >= 85:
        raise RuntimeError(f"junction at {max(readings):.1f} C, stopping")
    return max(readings)


if __name__ == "__main__":
    try:
        print(f"{device_path()}: low clocks, junction {check_gpu():.1f} C")
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
