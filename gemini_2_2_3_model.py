import numpy as np

# Minimal discrete-step (Euler) example generating intervals in ratio 2 : 2 : 3
dt = 0.01
t = 0.0
x1 = -1.0
threshold = 1.0
onsets = [0.0]

# Effective drift rates chosen so travel time from x1 = -1 to x1 = +1 is 2, 2, then 3 units
# Since Delta_x = 2.0, T = Delta_x / v  =>  v = 2.0 / T
interval_durations = [2.0, 2.0, 3.0]
velocities = [2.0 / d for d in interval_durations]

for v in velocities:
    while x1 < threshold:
        x1 += v * dt
        t += dt
    onsets.append(round(t, 4))
    x1 = -1.0  # reset along the low-dimensional cycle/manifold

print("Onset times:", onsets)
print("Intervals:", np.diff(onsets))
