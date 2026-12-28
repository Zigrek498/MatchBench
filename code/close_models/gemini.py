"""Run Gemini on MatchBench. Pass --dry-run to inspect the protocol offline."""

from util import run_experiment


MODEL = "gemini-3.8-flash"
OPTIONS = {"thinking_config": {"thinking_level": "LOW"}}


def make_predictor(model):
    from google import genai
    from google.genai import types

    client = genai.Client()  # GEMINI_API_KEY
    config = types.GenerateContentConfig(**OPTIONS)

    def predict(parts):
        content = [
            types.Part.from_text(text=part) if isinstance(part, str)
            else types.Part.from_bytes(data=part.read_bytes(), mime_type="image/jpeg")
            for part in parts
        ]
        response = client.models.generate_content(
            model=model,
            contents=[types.Content(role="user", parts=content)],
            config=config,
        )
        return response.text, getattr(response, "model_version", None), getattr(response, "response_id", None)

    return predict


if __name__ == "__main__":
    run_experiment("gemini", MODEL, OPTIONS, make_predictor)
