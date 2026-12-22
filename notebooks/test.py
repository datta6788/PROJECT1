import requests

url = "https://api.jikan.moe/v4/"

response = requests.get(url, timeout=10)

print(response.status_code)
print(response.json())