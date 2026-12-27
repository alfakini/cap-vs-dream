# Instruction: Move the stapler a bit to the left, and then put the sponge in front of it.
stapler = "stapler"
sponge = "sponge"

moved = move(stapler, 0.0, 0.05)  # to the left is +y
if not moved.ok:
    print(f"could not move the stapler: {moved.reason}")

# In front of the stapler means nearer the robot: a smaller x. Where it is now, not where it started.
stapler_now = locate(stapler).pos
target = (stapler_now[0] - 0.08, stapler_now[1])
for _ in range(3):
    if not pick(sponge).ok:
        continue
    if place(target).ok:
        break
