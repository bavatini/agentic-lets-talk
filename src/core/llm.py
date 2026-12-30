"""OpenAI-compatible language model configuration."""

import os

from openai import OpenAI

from src.core.settings import get_llm_max_retries


def get_llm_client() -> OpenAI:
    base_url = os.environ.get("LLM_API_BASE_URL")
    api_key = os.environ.get("LLM_API_KEY")
    if not base_url:
        raise EnvironmentError(
            "No LLM API base URL found. Set LLM_API_BASE_URL in your .env file."
        )
    return OpenAI(
        base_url=base_url,
        api_key=api_key or "not-required",
        max_retries=get_llm_max_retries(),
    )


def get_model_name() -> str:
    model = os.environ.get("LLM_MODEL")
    if not model:
        raise EnvironmentError(
            "No LLM model configured. Set LLM_MODEL in your .env file."
        )
    return model


def get_ocr_model_name() -> str:
    return os.environ.get("OCR_MODEL", "").strip() or get_model_name()


def get_ocr_llm_client() -> OpenAI:
    base_url = os.environ.get("OCR_API_BASE_URL", "").strip() or os.environ.get(
        "LLM_API_BASE_URL"
    )
    api_key = os.environ.get("OCR_API_KEY", "").strip() or os.environ.get(
        "LLM_API_KEY"
    )
    if not base_url:
        raise EnvironmentError(
            "No LLM API base URL found. Set LLM_API_BASE_URL or OCR_API_BASE_URL in your .env file."
        )
    return OpenAI(
        base_url=base_url,
        api_key=api_key or "not-required",
        max_retries=get_llm_max_retries(),
    )
