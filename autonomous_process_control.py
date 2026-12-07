"""
Autonomous Process Control - simple base project
-------------------------------------------------
A closed-loop control system that runs without human intervention:

  Sensor  ->  Controller (PID)  ->  Actuator  ->  Process (tank heater)
     ^                                                    |
     +----------------------------------------------------+

Features
  * First-order thermal process model (tank temperature)
  * PID controller with anti-windup and output limits
  * Autonomous supervisor: setpoint schedule, fault detection, safety interlock
  * Random disturbances (cold water inflow) and sensor noise
  * CSV logging + optional plot (matplotlib)

Run:  python autonomous_process_control.py
"""

import csv
import random


# ----------------------------------------------------------------------------
# 1. PROCESS (the "plant") - a tank of water heated by an electric heater
# ----------------------------------------------------------------------------
class TankProcess:
    def __init__(self, ambient=25.0, temp=25.0):
        self.ambient = ambient          # deg C
        self.temp = temp                # deg C (true temperature)
        self.heater_gain = 1.2          # deg C/s at 100% power
        self.loss_coeff = 0.02          # heat loss rate to ambient (1/s)
        self.disturbance = 0.0          # extra cooling (deg C/s)

    def step(self, power_pct, dt):
        """Advance the process by dt seconds. power_pct is 0-100."""
        heating = self.heater_gain * (power_pct / 100.0)
        cooling = self.loss_coeff * (self.temp - self.ambient)
        self.temp += (heating - cooling - self.disturbance) * dt
        return self.temp


# ----------------------------------------------------------------------------
# 2. SENSOR - adds measurement noise and can fail
# ----------------------------------------------------------------------------
class TemperatureSensor:
    def __init__(self, noise_std=0.15):
        self.noise_std = noise_std
        self.failed = False

    def read(self, true_value):
        if self.failed:
            return None                 # no reading -> fault
        return true_value + random.gauss(0, self.noise_std)


# ----------------------------------------------------------------------------
# 3. CONTROLLER - PID with anti-windup and filtered derivative
# ----------------------------------------------------------------------------
class PIDController:
    def __init__(self, kp, ki, kd, out_min=0.0, out_max=100.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self.integral = 0.0
        self.prev_measure = None
        self.d_filtered = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_measure = None
        self.d_filtered = 0.0

    def compute(self, setpoint, measurement, dt):
        error = setpoint - measurement

        # Derivative on measurement (avoids kick on setpoint change), low-pass filtered
        if self.prev_measure is None:
            raw_d = 0.0
        else:
            raw_d = -(measurement - self.prev_measure) / dt
        self.d_filtered = 0.8 * self.d_filtered + 0.2 * raw_d
        self.prev_measure = measurement

        # Tentative output
        p = self.kp * error
        d = self.kd * self.d_filtered
        i_candidate = self.integral + self.ki * error * dt
        output = p + i_candidate + d

        # Anti-windup: only accept the integral if output is not saturated
        # (or if the error would pull the output back out of saturation)
        if self.out_min < output < self.out_max:
            self.integral = i_candidate
        elif (output >= self.out_max and error < 0) or (output <= self.out_min and error > 0):
            self.integral = i_candidate

        output = p + self.integral + d
        return max(self.out_min, min(self.out_max, output))


# ----------------------------------------------------------------------------
# 4. SUPERVISOR - the "autonomous" layer
#    * follows a setpoint schedule
#    * detects sensor faults and over-temperature
#    * trips a safety interlock (heater OFF) and recovers automatically
# ----------------------------------------------------------------------------
class Supervisor:
    MODE_RUN = "RUN"
    MODE_SAFE = "SAFE"

    def __init__(self, schedule, max_temp=90.0, resume_temp=80.0):
        self.schedule = schedule        # list of (start_time_s, setpoint_C)
        self.max_temp = max_temp
        self.resume_temp = resume_temp
        self.mode = self.MODE_RUN
        self.events = []

    def setpoint_at(self, t):
        sp = self.schedule[0][1]
        for start, value in self.schedule:
            if t >= start:
                sp = value
        return sp

    def check(self, t, measurement):
        """Return the current mode after evaluating safety conditions."""
        if measurement is None:
            if self.mode != self.MODE_SAFE:
                self.events.append((t, "SENSOR FAULT -> SAFE MODE"))
            self.mode = self.MODE_SAFE
        elif measurement >= self.max_temp:
            if self.mode != self.MODE_SAFE:
                self.events.append((t, f"OVER-TEMP {measurement:.1f}C -> SAFE MODE"))
            self.mode = self.MODE_SAFE
        elif self.mode == self.MODE_SAFE and measurement <= self.resume_temp:
            self.events.append((t, "Conditions normal -> RUN MODE"))
            self.mode = self.MODE_RUN
        return self.mode


# ----------------------------------------------------------------------------
# 5. MAIN SIMULATION LOOP
# ----------------------------------------------------------------------------
def run_simulation(duration=600, dt=0.5, seed=42):
    random.seed(seed)

    process = TankProcess()
    sensor = TemperatureSensor()
    pid = PIDController(kp=8.0, ki=0.6, kd=10.0)
    supervisor = Supervisor(
        schedule=[(0, 60.0), (200, 75.0), (400, 50.0)],
        max_temp=90.0,
    )

    log = []
    steps = int(duration / dt)

    for k in range(steps):
        t = k * dt

        # ---- scripted disturbances / faults (to show autonomy) ----
        process.disturbance = 0.25 if 120 <= t < 140 else 0.0   # cold water inflow
        sensor.failed = 300 <= t < 310                          # sensor dropout

        # ---- sense ----
        measured = sensor.read(process.temp)

        # ---- supervise ----
        mode = supervisor.check(t, measured)
        setpoint = supervisor.setpoint_at(t)

        # ---- decide ----
        if mode == Supervisor.MODE_RUN:
            power = pid.compute(setpoint, measured, dt)
        else:
            power = 0.0                 # safety interlock: heater off
            pid.reset()

        # ---- act ----
        true_temp = process.step(power, dt)

        log.append({
            "time_s": round(t, 2),
            "setpoint_C": setpoint,
            "measured_C": "" if measured is None else round(measured, 3),
            "true_temp_C": round(true_temp, 3),
            "heater_pct": round(power, 2),
            "mode": mode,
        })

    return log, supervisor


# ----------------------------------------------------------------------------
# 6. REPORTING
# ----------------------------------------------------------------------------
def save_csv(log, filename="process_log.csv"):
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)
    print(f"Log saved to {filename}")


def plot(log, filename="process_plot.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plot (pip install matplotlib)")
        return

    t = [r["time_s"] for r in log]
    sp = [r["setpoint_C"] for r in log]
    temp = [r["true_temp_C"] for r in log]
    heater = [r["heater_pct"] for r in log]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(t, sp, "--", label="Setpoint")
    ax1.plot(t, temp, label="Tank temperature")
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend()
    ax1.grid(True)
    ax1.set_title("Autonomous Process Control - PID Temperature Loop")

    ax2.plot(t, heater, color="tab:red")
    ax2.set_ylabel("Heater power (%)")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    print(f"Plot saved to {filename}")


def summarize(log, supervisor):
    print("\n=== Simulation summary ===")
    for t, msg in supervisor.events:
        print(f"  t={t:6.1f}s  {msg}")
    # Steady-state error just before each setpoint change
    for t_check in (190, 390, 590):
        row = next(r for r in log if r["time_s"] >= t_check)
        err = row["setpoint_C"] - row["true_temp_C"]
        print(f"  t={t_check}s: setpoint={row['setpoint_C']}C, "
              f"temp={row['true_temp_C']}C, error={err:+.2f}C")


if __name__ == "__main__":
    log, supervisor = run_simulation()
    save_csv(log)
    plot(log)
    summarize(log, supervisor)
