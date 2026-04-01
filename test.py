import json
raw = json.load(open("data/snapshots.json"))
print("First snapshot keys:", list(raw[0].keys()))
print("created_at:", raw[0]["created_at"])
print("ex_date:", raw[0]["ex_date"])
print("CE rows:", len(raw[0]["ce"]))
print("First CE row:", raw[0]["ce"][0])