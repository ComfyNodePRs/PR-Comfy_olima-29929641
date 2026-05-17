"""
OllamaCloudTranslatorNode v2
─────────────────────────────
ComfyUI 커스텀 노드: Ollama Cloud API로 한국어(또는 기타) → 영어 번역
DeepTranslatorTextNode 스타일.

설치:
  ComfyUI/custom_nodes/Comfy_olima/ 에 폴더째 배치 후 재시작
  의존성: requests (보통 이미 설치됨)

API 키 발급:
  https://ollama.com/settings/keys

엔드포인트:
  Cloud:  https://ollama.com/v1/chat/completions    (Bearer 인증 필요)
  Local:  http://localhost:11434/v1/chat/completions (인증 불필요)
"""

import time
import requests


# ────────────────────────────────────────────────
# Ollama Cloud :cloud 태그 모델 목록
# 실제 cloud-hosted 모델만 포함 (로컬 quantized 모델 제외)
# ────────────────────────────────────────────────
CLOUD_MODELS = [
    "deepseek-v4-flash:cloud",
    "deepseek-v3.1:671b-cloud",
    "gpt-oss:120b-cloud",
    "gpt-oss:20b-cloud",
    "qwen3-coder:480b-cloud",
    "kimi-k2:1t-cloud",
    "glm-4.6:cloud",
    "(custom — use custom_model field)",
]

OLLAMA_CLOUD_BASE = "https://ollama.com/v1"
OLLAMA_LOCAL_BASE = "http://localhost:11434/v1"


def _build_system_prompt(target_lang: str, style: str) -> str:
    """번역 스타일별 시스템 프롬프트 생성"""
    style_hints = {
        "natural":   "Translate naturally and fluently into idiomatic target language.",
        "literal":   "Translate as literally as possible, preserving structure.",
        "sd_prompt": (
            "You are a Stable Diffusion / FLUX prompt engineer. "
            "Convert the input into a comma-separated English prompt. "
            "Use descriptive adjectives, art style keywords, lighting, composition, "
            "and quality tags. Keep booru-style tags if present. "
            "Output ONLY the prompt, no quotes, no explanations, no preamble."
        ),
        "concise":   "Translate concisely. Remove filler words and redundancy.",
        "preserve_tags": (
            "Translate the prose parts to the target language, but keep all "
            "Stable Diffusion-style tags (comma-separated keywords, weights like "
            "(word:1.2), LoRA tags <lora:name:1.0>, and @artist references) UNCHANGED. "
            "Output ONLY the result."
        ),
    }
    hint = style_hints.get(style, style_hints["natural"])
    return (
        f"You are a professional translator. Translate the user's text into {target_lang}. "
        f"{hint} Output ONLY the translated text, nothing else — no quotes, no preamble."
    )


def _strip_quotes(text: str) -> str:
    """LLM이 가끔 결과를 따옴표로 감싸는 것을 제거"""
    text = text.strip()
    if len(text) >= 2:
        if (text[0] == text[-1]) and text[0] in ('"', "'", "`"):
            text = text[1:-1].strip()
    return text


class OllamaCloudTranslatorNode:
    """
    Ollama Cloud / Local API 번역 노드.
    한국어(또는 기타 언어) → 영어(또는 지정 언어) 번역.
    SD/FLUX 프롬프트 최적화 모드 포함.
    """

    CATEGORY = "utils/translation"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("translated_text", "original_text")
    FUNCTION = "translate"
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "여기에 번역할 한국어 텍스트를 입력하세요.",
                        "dynamicPrompts": False,
                    },
                ),
                "model": (
                    CLOUD_MODELS,
                    {"default": "deepseek-v4-flash:cloud"},
                ),
                "target_language": (
                    ["English", "Japanese", "Chinese", "Korean"],
                    {"default": "English"},
                ),
                "translation_style": (
                    ["natural", "sd_prompt", "preserve_tags", "literal", "concise"],
                    {"default": "sd_prompt"},
                ),
                "api_key": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                    },
                ),
            },
            "optional": {
                "custom_model": (
                    "STRING",
                    {"multiline": False, "default": ""},
                ),
                "base_url": (
                    "STRING",
                    {"multiline": False, "default": OLLAMA_CLOUD_BASE},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "max_tokens": (
                    "INT",
                    {"default": 512, "min": 64, "max": 8192, "step": 64},
                ),
                "max_retries": (
                    "INT",
                    {"default": 2, "min": 0, "max": 5, "step": 1},
                ),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFF, "step": 1},
                ),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # seed가 바뀌면 강제로 재실행. 캐시 회피용.
        return kwargs.get("seed", 0)

    def translate(
        self,
        text: str,
        model: str,
        target_language: str,
        translation_style: str,
        api_key: str = "",
        custom_model: str = "",
        base_url: str = OLLAMA_CLOUD_BASE,
        temperature: float = 0.3,
        max_tokens: int = 512,
        max_retries: int = 2,
        seed: int = 0,
    ):
        # 빈 입력 처리
        if not text or not text.strip():
            return ("", text or "")

        # 모델 결정 (custom_model 우선)
        active_model = custom_model.strip() if custom_model.strip() else model
        if active_model.startswith("(custom"):
            return ("[Error] custom_model 필드에 모델명을 입력하세요.", text)

        # URL 정리 — /chat/completions 이미 포함된 경우 중복 방지
        base_url = base_url.rstrip("/")
        for suffix in ["/chat/completions", "/v1/chat/completions"]:
            if base_url.endswith(suffix):
                base_url = base_url[: -len(suffix)]
                break
        # /v1 없으면 자동 추가 (예: https://ollama.com → https://ollama.com/v1)
        if not base_url.endswith("/v1") and not base_url.endswith("/api"):
            base_url = base_url + "/v1"
        endpoint = f"{base_url}/chat/completions"
        print(f"[OllamaTranslator] endpoint: {endpoint}")

        # 시스템 프롬프트
        system_prompt = _build_system_prompt(target_language, translation_style)

        # 헤더 — 로컬은 키 불필요, cloud는 필수
        headers = {"Content-Type": "application/json"}
        is_cloud = "ollama.com" in base_url
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        elif is_cloud:
            return (
                "[Error] Ollama Cloud 사용 시 api_key 필수입니다. "
                "https://ollama.com/settings/keys 에서 발급.",
                text,
            )

        payload = {
            "model": active_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": text},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        # ── 재시도 루프 ─────────────────────────────
        last_err = None
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(endpoint, headers=headers, json=payload, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                translated = data["choices"][0]["message"]["content"]
                translated = _strip_quotes(translated)
                preview = translated[:80].replace("\n", " ")
                print(f"[OllamaTranslator] ✅ ({active_model}) → {preview}...")
                return (translated, text)

            except requests.exceptions.HTTPError as e:
                code = e.response.status_code if e.response is not None else "?"
                try:
                    body = e.response.json()
                except Exception:
                    body = e.response.text if e.response is not None else str(e)
                last_err = f"HTTP {code}: {body}"
                # 4xx는 재시도 무의미 (인증/잘못된 모델 등). 429만 예외.
                if isinstance(code, int) and 400 <= code < 500 and code != 429:
                    break
                print(f"[OllamaTranslator] 재시도 {attempt+1}/{max_retries} — {last_err}")
                time.sleep(1.5 * (attempt + 1))

            except requests.exceptions.Timeout:
                last_err = f"타임아웃 (60s) — {endpoint}"
                print(f"[OllamaTranslator] 재시도 {attempt+1}/{max_retries} — {last_err}")
                time.sleep(1.5 * (attempt + 1))

            except requests.exceptions.ConnectionError:
                last_err = f"연결 실패 — {endpoint}"
                break  # 연결 자체 실패는 재시도 무의미

            except (KeyError, IndexError) as e:
                last_err = f"응답 파싱 실패: {e}"
                break

            except Exception as e:
                last_err = f"예외: {e}"
                break

        err_msg = f"[Translation Error] {last_err}"
        print(f"[OllamaTranslator] ❌ {err_msg}")
        return (err_msg, text)


# ────────────────────────────────────────────────
# 모델 목록 확인용 노드
# ────────────────────────────────────────────────
class OllamaCloudModelListNode:
    """Ollama 서버에서 사용 가능한 모델 목록을 조회합니다."""

    CATEGORY = "utils/translation"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("model_list",)
    FUNCTION = "list_models"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"multiline": False, "default": OLLAMA_CLOUD_BASE}),
            },
            "optional": {
                "api_key": ("STRING", {"multiline": False, "default": ""}),
            },
        }

    def list_models(self, base_url: str, api_key: str = ""):
        base_url = base_url.rstrip("/")
        headers = {}
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        try:
            resp = requests.get(f"{base_url}/models", headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            names = [m["id"] for m in data.get("data", [])]
            result = "\n".join(names) if names else "(empty)"
            print(f"[OllamaTranslator] 모델 목록 ({len(names)}개):\n{result}")
            return (result,)
        except Exception as e:
            msg = f"[Error] {e}"
            print(msg)
            return (msg,)


# ────────────────────────────────────────────────
# ComfyUI 등록
# ────────────────────────────────────────────────
NODE_CLASS_MAPPINGS = {
    "OllamaCloudTranslator": OllamaCloudTranslatorNode,
    "OllamaCloudModelList":  OllamaCloudModelListNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OllamaCloudTranslator": "🌐 Ollama Cloud Translator",
    "OllamaCloudModelList":  "📋 Ollama Cloud Model List",
}
