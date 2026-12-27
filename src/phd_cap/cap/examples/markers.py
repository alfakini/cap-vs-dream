# Instruction: Put every marker in the mug.
mug = "mug"

for marker in objects("marker"):  # the names of the markers in the scene, as many as there are
    for attempt in range(3):
        if is_inside(marker, mug):
            break
        if not pick(marker).ok:
            print(f"attempt {attempt}: could not pick the {marker}")
            continue
        placed = place(mug)
        if not placed.ok:
            print(f"attempt {attempt}: the {marker} did not go in, place says {placed.reason}")
