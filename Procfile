services:
  - type: worker
    name: telegram-chatbot
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: python bot.py
    envVars:
      - key: TELEGRAM_TOKEN
        sync: false # set token trong dashboard Render
