"""Run GPT on MatchBench. Pass --dry-run to inspect the protocol offline."""

import base64

from util import run_experiment


MODEL = "gpt-6.2-astra"
OPTIONS = {"reasoning": {"effort": "low"}, "text": {"verbosity": "low"}}


def make_predictor(model):
    from openai import OpenAI

    client = OpenAI()  # OPENAI_API_KEY, optional OPENAI_BASE_URL

    def predict(parts):
        content = []
        for part in parts:
            if isinstance(part, str):
                content.append({"type": "input_text", "text": part})
            else:
                encoded = base64.b64encode(part.read_bytes()).decode("ascii")
                content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}"})
        response = client.responses.create(
            model=model, input=[{"role": "user", "content": content}], **OPTIONS
        )
        if response.status != "completed":
            raise RuntimeError(f"Response {response.id} ended with status {response.status}")
        return response.output_text, response.model, response.id

    return predict


if __name__ == "__main__":
    run_experiment("gpt", MODEL, OPTIONS, make_predictor)
