import urllib.request
try:
    response = urllib.request.urlopen("https://api.telegram.org", timeout=5)
    print("✅ Сеть в порядке! Telegram доступен.")
except Exception as e:
    print(f"❌ Ошибка сети: {e}")
    print("Вам нужен VPN или прокси для работы бота.")