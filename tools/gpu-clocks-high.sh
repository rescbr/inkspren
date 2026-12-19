#!/bin/sh
# Pin the discrete AMD GPUs to the highest DPM level (power_dpm_force_performance_level=high).
# Needs sudo. Restore with tools/gpu-clocks-auto.sh. Fails if a card cannot be set.
# Measured here on RX 9070 XT + RX 9070: slower than the driver's own "auto" (94 vs 108 tok/s
# single-GPU decode), so no recipe uses it by default; kept for A/B runs (gpu-clocks-high).
for card in /sys/class/drm/card[0-9]*; do
    [ -e "$card/device/gpu_busy_percent" ] || continue
    ls "$card"/device/hwmon/hwmon*/power1_average > /dev/null 2>&1 || continue
    printf 'high\n' | sudo -n tee "$card/device/power_dpm_force_performance_level" > /dev/null || exit 1
    echo "$(basename "$card"): $(cat "$card/device/power_dpm_force_performance_level") $(cat "$card/device/pp_dpm_sclk" | tr '\n' ' ')"
done
