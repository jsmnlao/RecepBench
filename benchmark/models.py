"""Minimal Ollama clients for chatbot generation and Jev decision scoring."""
from ollama import Client

from config import (
    JUDGE_MODEL, MAX_OUTPUT_TOKENS, NUM_CTX, OLLAMA_HOST,
    SEED, TEMPERATURE, THINK,
)

client = Client(host=OLLAMA_HOST, timeout=300)


def generate(model_name: str, messages: list[dict]) -> str:
    """Generate a single assistant response with a local Ollama chat model."""
    output = client.chat(
        model=model_name,
        messages=messages,
        stream=False,
        think=THINK,
        options={
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_predict": MAX_OUTPUT_TOKENS,
            "num_ctx": NUM_CTX,
        },
    )
    answer = output.message.content or ""
    if not answer.strip():
        raise RuntimeError(
            f"{model_name} returned an empty response. Check the Ollama version, "
            "thinking setting, and num_predict budget."
        )
    return answer


def judge(state: dict, questions: dict) -> dict[str, float]:
    """Return P(True) for each binary criterion using Jev served by Ollama."""
    output = client.systemone(model=JUDGE_MODEL, state=state, questions=questions)
    probabilities = {}
    for key in questions:
        probability = output.answers[key].noul
        if probability is None or not 0 <= float(probability) <= 1:
            raise ValueError(f"Invalid Jev probability for {key}: {probability}")
        probabilities[key] = float(probability)
    return probabilities
