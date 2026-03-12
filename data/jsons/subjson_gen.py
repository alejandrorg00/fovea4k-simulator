import json

# ----------------------------
# Params
# ----------------------------
json_path = "toys_dict.json"

n_classes = 10
m_objects = 10
class_step = 5

output_json = "toys_dict_example.json"

# ----------------------------
# Load JSON
# ----------------------------
with open(json_path, "r") as f:
    data = json.load(f)

# ----------------------------
# Print number of objects per class
# ----------------------------
print("Objects per class:\n")

for cls, objs in data.items():
    print(f"{cls:20s} -> {len(objs)}")

# ----------------------------
# Select classes
# ----------------------------
selected = {}

classes = list(data.keys())[::class_step][:n_classes]

# ----------------------------
# Select objects
# ----------------------------
for cls in classes:
    selected[cls] = data[cls][:m_objects]

# ----------------------------
# Save subset JSON
# ----------------------------
with open(output_json, "w") as f:
    json.dump(selected, f, indent=2)

print(f"\nSubset saved to {output_json}")

# ----------------------------
# Show selection
# ----------------------------
print("\nSelected subset:\n")

for cls, objs in selected.items():
    print(f"{cls}:")
    for o in objs:
        print(f"   {o}")