# Instruction: Put the notebook on the tray.
notebook = "notebook"
tray = "tray"

for attempt in range(3):
    picked = pick(notebook)
    if not picked.ok:
        print(f"attempt {attempt}: pick failed, {picked.reason}")
        continue
    placed = place(tray)
    if placed.ok and locate(notebook).pos[2] > locate(tray).pos[2]:
        break
    print(f"attempt {attempt}: the notebook is not on the tray, place says {placed.reason}")
