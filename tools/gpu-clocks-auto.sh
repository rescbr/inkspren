#!/bin/sh
# Hand clock control back to the driver (power_dpm_force_performance_level=auto). Needs sudo.
# Prints the resulting level per discrete card.
for card in /sys/class/drm/card[0-9]*; do
    [ -e "$card/device/gpu_busy_percent" ] || continue
    ls "$card"/device/hwmon/hwmon*/power1_average > /dev/null 2>&1 || continue
    printf 'auto\n' | sudo -n tee "$card/device/power_dpm_force_performance_level" > /dev/null || exit 1
    echo "$(basename "$card"): $(cat "$card/device/power_dpm_force_performance_level")"
done
