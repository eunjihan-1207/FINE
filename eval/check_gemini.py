"""Gemini 모델별로 지금 호출이 되는지, 안 되면 이유(한도 초과 등)를 출력. 키는 출력하지 않음
실행: python -m eval.check_gemini
"""
import sys

from google import genai
from google.genai import types

from backend.config import Settings

MODELS = sys.argv[1:] or ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
settings = Settings.from_environment()
# 모델 하나가 답이 없어도 30초 뒤 다음 모델로 넘어감
with genai.Client(vertexai=False, api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=30_000)) as client:
    for name in MODELS:
        print(f"확인 중: {name} ...", flush=True)
        try:
            reply = client.models.generate_content(model=name, contents="한 단어로 답하세요: 하늘은 무슨 색?")
            print(f"[됨] {name}: {(reply.text or '').strip()[:30]}")
        except Exception as error:  # noqa: BLE001
            print(f"[안 됨] {name}: {str(error).replace(settings.gemini_api_key, '***')[:700]}\n")
