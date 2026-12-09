import json

with open("T01.json","r") as f:
    data=json.load(f)

print( data["defectList"] )