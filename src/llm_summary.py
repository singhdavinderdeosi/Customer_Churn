import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "poolside/laguna-xs-2.1:free"

APPLICATION_NAME = "Customer Churn Prediction System"
APPLICATION_URL = "http://localhost"


# ==========================================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================================

load_dotenv(
    dotenv_path=ENV_FILE,
    override=True,
)


# ==========================================================
# OPENROUTER API KEY
# ==========================================================

def get_openrouter_api_key() -> str:
    """
    Read and validate the OpenRouter API key from the
    project-root .env file.

    Returns:
        str: OpenRouter API key.

    Raises:
        RuntimeError: If the .env file or API key is missing.
    """

    if not ENV_FILE.exists():
        raise RuntimeError(
            "The .env file was not found.\n"
            f"Expected location: {ENV_FILE}"
        )

    api_key = os.getenv("OPENROUTER_API_KEY")

    if api_key is None:
        raise RuntimeError(
            "OPENROUTER_API_KEY was not found in the .env file.\n\n"
            "Add this line to the project-root .env file:\n"
            "OPENROUTER_API_KEY=your_openrouter_api_key"
        )

    api_key = api_key.strip()

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is empty in the .env file."
        )

    if not api_key.startswith("sk-or-"):
        raise RuntimeError(
            "The OpenRouter API key format appears invalid. "
            "A normal OpenRouter API key usually begins with "
            "'sk-or-'."
        )

    return api_key


# ==========================================================
# OPENROUTER CLIENT
# ==========================================================

def create_openrouter_client() -> OpenAI:
    """
    Create and return an OpenAI-compatible OpenRouter client.

    Returns:
        OpenAI: Configured OpenRouter client.
    """

    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=get_openrouter_api_key(),
        timeout=120.0,
        max_retries=2,
        default_headers={
            "HTTP-Referer": APPLICATION_URL,
            "X-OpenRouter-Title": APPLICATION_NAME,
        },
    )


# ==========================================================
# PREDICTION DATA VALIDATION
# ==========================================================

def validate_prediction_data(
    prediction_data: dict[str, Any],
) -> None:
    """
    Validate prediction and SHAP data before sending it
    to the language model.

    Required fields:
        prediction
        probability
        risk_level

    Optional fields:
        confidence
        customer_features
        top_positive_features
        top_negative_features

    Args:
        prediction_data: Prediction and SHAP information.

    Raises:
        TypeError: If the supplied data has invalid types.
        ValueError: If required fields are missing or invalid.
    """

    if not isinstance(prediction_data, dict):
        raise TypeError(
            "prediction_data must be a dictionary."
        )

    if not prediction_data:
        raise ValueError(
            "prediction_data cannot be empty."
        )

    required_fields = {
        "prediction",
        "probability",
        "risk_level",
    }

    missing_fields = required_fields.difference(
        prediction_data.keys()
    )

    if missing_fields:
        raise ValueError(
            "Missing required prediction fields: "
            + ", ".join(sorted(missing_fields))
        )

    prediction = prediction_data["prediction"]

    if not isinstance(prediction, str):
        raise TypeError(
            "prediction must be a string."
        )

    prediction = prediction.strip()

    if prediction not in {"Churn", "No Churn"}:
        raise ValueError(
            "prediction must be either 'Churn' or 'No Churn'."
        )

    probability = prediction_data["probability"]

    if isinstance(probability, bool) or not isinstance(
        probability,
        (int, float),
    ):
        raise TypeError(
            "probability must be numeric."
        )

    if not 0 <= float(probability) <= 100:
        raise ValueError(
            "probability must be between 0 and 100."
        )

    risk_level = prediction_data["risk_level"]

    if not isinstance(risk_level, str):
        raise TypeError(
            "risk_level must be a string."
        )

    if not risk_level.strip():
        raise ValueError(
            "risk_level cannot be empty."
        )

    confidence = prediction_data.get("confidence")

    if confidence is not None:
        if not isinstance(confidence, str):
            raise TypeError(
                "confidence must be a string when provided."
            )

        if not confidence.strip():
            raise ValueError(
                "confidence cannot be empty when provided."
            )

    customer_features = prediction_data.get(
        "customer_features",
        {},
    )

    if not isinstance(customer_features, dict):
        raise TypeError(
            "customer_features must be a dictionary."
        )

    for field_name in (
        "top_positive_features",
        "top_negative_features",
    ):
        feature_list = prediction_data.get(
            field_name,
            [],
        )

        if not isinstance(feature_list, list):
            raise TypeError(
                f"{field_name} must be a list."
            )

        for index, feature_data in enumerate(
            feature_list
        ):
            if not isinstance(feature_data, dict):
                raise TypeError(
                    f"{field_name}[{index}] must be a dictionary."
                )

            feature_name = feature_data.get("feature")

            if not isinstance(feature_name, str):
                raise TypeError(
                    f"{field_name}[{index}]['feature'] "
                    "must be a string."
                )

            if not feature_name.strip():
                raise ValueError(
                    f"{field_name}[{index}]['feature'] "
                    "cannot be empty."
                )

            impact = feature_data.get("impact")

            if impact is None:
                raise ValueError(
                    f"{field_name}[{index}] is missing "
                    "the 'impact' field."
                )

            if isinstance(impact, bool) or not isinstance(
                impact,
                (int, float),
            ):
                raise TypeError(
                    f"{field_name}[{index}]['impact'] "
                    "must be numeric."
                )


# ==========================================================
# DATA NORMALIZATION
# ==========================================================

def normalize_prediction_data(
    prediction_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Create a cleaned copy of prediction data suitable
    for JSON serialization and prompting.

    Args:
        prediction_data: Raw prediction and SHAP information.

    Returns:
        dict: Normalized prediction information.
    """

    validate_prediction_data(
        prediction_data
    )

    normalized_data = {
        "prediction": str(
            prediction_data["prediction"]
        ).strip(),
        "probability": round(
            float(prediction_data["probability"]),
            2,
        ),
        "risk_level": str(
            prediction_data["risk_level"]
        ).strip(),
    }

    confidence = prediction_data.get("confidence")

    if confidence is not None:
        normalized_data["confidence"] = str(
            confidence
        ).strip()

    customer_features = prediction_data.get(
        "customer_features",
        {},
    )

    if customer_features:
        normalized_data["customer_features"] = (
            customer_features
        )

    normalized_data["top_positive_features"] = (
        normalize_feature_list(
            prediction_data.get(
                "top_positive_features",
                [],
            )
        )
    )

    normalized_data["top_negative_features"] = (
        normalize_feature_list(
            prediction_data.get(
                "top_negative_features",
                [],
            )
        )
    )

    return normalized_data


def normalize_feature_list(
    feature_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Normalize a list of SHAP feature explanations.

    Args:
        feature_list: List of SHAP feature dictionaries.

    Returns:
        list: Normalized feature dictionaries.
    """

    normalized_features = []

    for feature_data in feature_list:
        normalized_feature = {
            "feature": str(
                feature_data["feature"]
            ).strip(),
            "impact": round(
                float(feature_data["impact"]),
                6,
            ),
        }

        if "value" in feature_data:
            normalized_feature["value"] = (
                feature_data["value"]
            )

        if "direction" in feature_data:
            normalized_feature["direction"] = str(
                feature_data["direction"]
            ).strip()

        normalized_features.append(
            normalized_feature
        )

    return normalized_features


# ==========================================================
# PROMPT CREATION
# ==========================================================

def build_summary_prompt(
    prediction_data: dict[str, Any],
) -> str:
    """
    Build a grounded prompt for the OpenRouter model.

    The prompt strictly limits the model to the prediction
    and SHAP data supplied by the application.

    Args:
        prediction_data: Prediction and SHAP information.

    Returns:
        str: Completed LLM prompt.
    """

    normalized_data = normalize_prediction_data(
        prediction_data
    )

    prediction_json = json.dumps(
        normalized_data,
        indent=2,
        ensure_ascii=False,
        default=str,
    )

    return f"""
You are a senior customer retention analyst explaining the
output of a machine-learning customer churn model.

Generate a professional and human-readable explanation using
ONLY the prediction and SHAP information provided below.

Strict grounding rules:

- Do not invent customer facts.
- Do not introduce information that is absent from the data.
- Do not change or reinterpret the machine-learning prediction.
- Do not claim that the prediction is guaranteed.
- Do not claim certainty unless an explicit confidence field is
  supplied.
- Treat SHAP values only as contributions to this model's
  prediction.
- Never describe SHAP values as causal proof.
- Never say that a feature caused churn.
- Do not claim that a feature generally correlates with churn
  unless that fact is explicitly supplied.
- Do not use outside statistics, assumptions, benchmarks, or
  industry knowledge.
- Explain technical model output in simple business language.
- Mention the prediction, probability, and risk level.
- Explain the most important risk-increasing model factors.
- Explain the most important protective model factors.
- If no risk-increasing factors are supplied, say that detailed
  risk-driver information is unavailable.
- If no protective factors are supplied, say that no protective
  factors were identified in the supplied SHAP explanation.
- Recommend practical actions that logically relate to the
  supplied factors.
- Phrase recommendations as possible business actions, not as
  guaranteed solutions.
- Complete every section.
- Never end the response in the middle of a sentence.
- Keep the response between 130 and 200 words.
- Use clear professional language suitable for non-technical
  business users.
- Do not add an introduction before the required headings.
- Do not add a conclusion after the required sections.

Use these headings exactly:

Prediction Summary
Key Risk Drivers
Protective Factors
Recommended Actions

Prediction and SHAP data:

{prediction_json}
""".strip()


# ==========================================================
# RESPONSE EXTRACTION
# ==========================================================

def extract_summary_content(
    response: Any,
) -> str:
    """
    Extract and validate the generated summary from an
    OpenAI-compatible response object.

    Args:
        response: OpenRouter completion response.

    Returns:
        str: Generated summary.

    Raises:
        RuntimeError: If the response contains no usable text.
    """

    if response is None:
        raise RuntimeError(
            "OpenRouter returned no response."
        )

    choices = getattr(
        response,
        "choices",
        None,
    )

    if not choices:
        raise RuntimeError(
            "OpenRouter returned no response choices."
        )

    first_choice = choices[0]

    message = getattr(
        first_choice,
        "message",
        None,
    )

    if message is None:
        raise RuntimeError(
            "OpenRouter returned no assistant message."
        )

    content = getattr(
        message,
        "content",
        None,
    )

    if content is None:
        raise RuntimeError(
            "OpenRouter returned an empty summary."
        )

    if not isinstance(content, str):
        raise RuntimeError(
            "OpenRouter returned summary content "
            "in an invalid format."
        )

    content = content.strip()

    if not content:
        raise RuntimeError(
            "OpenRouter returned blank summary text."
        )

    return content


# ==========================================================
# SUMMARY GENERATION
# ==========================================================

def generate_prediction_summary(
    prediction_data: dict[str, Any],
    model: str = OPENROUTER_MODEL,
) -> str:
    """
    Generate a human-readable prediction and SHAP summary.

    Expected input example:

    {
        "prediction": "Churn",
        "probability": 92.4,
        "risk_level": "Very High",
        "top_positive_features": [
            {
                "feature": "Payment Delay",
                "value": 18,
                "impact": 0.42
            }
        ],
        "top_negative_features": [
            {
                "feature": "Total Spend",
                "value": 850,
                "impact": -0.11
            }
        ]
    }

    Args:
        prediction_data: Prediction and SHAP information.
        model: OpenRouter model identifier.

    Returns:
        str: Professional business explanation.

    Raises:
        RuntimeError: If the OpenRouter request fails.
    """

    if not isinstance(model, str):
        raise TypeError(
            "model must be a string."
        )

    model = model.strip()

    if not model:
        raise ValueError(
            "model cannot be empty."
        )

    prompt = build_summary_prompt(
        prediction_data
    )

    client = create_openrouter_client()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You explain machine-learning customer "
                        "churn predictions accurately and clearly "
                        "for business users. Remain fully grounded "
                        "in the supplied data. Never invent facts, "
                        "never make causal claims, and never change "
                        "the model output."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.2,
            max_tokens=900,
        )

    except AuthenticationError as error:
        raise RuntimeError(
            "OpenRouter authentication failed. "
            "Check OPENROUTER_API_KEY in the root .env file."
        ) from error

    except RateLimitError as error:
        raise RuntimeError(
            "The selected OpenRouter model is currently "
            "rate-limited. Wait briefly and try again, or use "
            "another available free model."
        ) from error

    except APITimeoutError as error:
        raise RuntimeError(
            "The OpenRouter request timed out. "
            "Free models may occasionally respond slowly."
        ) from error

    except APIConnectionError as error:
        raise RuntimeError(
            "Unable to connect to OpenRouter. "
            "Check your internet connection."
        ) from error

    except APIStatusError as error:
        raise RuntimeError(
            "OpenRouter API request failed. "
            f"Status code: {error.status_code}. "
            f"Details: {error.message}"
        ) from error

    except Exception as error:
        raise RuntimeError(
            "An unexpected error occurred while generating "
            f"the prediction summary: {error}"
        ) from error

    return extract_summary_content(
        response
    )


# ==========================================================
# LOCAL TEST DATA
# ==========================================================

def create_sample_prediction_data() -> dict[str, Any]:
    """
    Create sample prediction and SHAP information for
    testing the LLM integration.

    Returns:
        dict: Sample prediction data.
    """

    return {
        "prediction": "Churn",
        "probability": 92.4,
        "risk_level": "Very High",
        "top_positive_features": [
            {
                "feature": "Payment Delay",
                "value": 18,
                "impact": 0.42,
            },
            {
                "feature": "Support Calls",
                "value": 7,
                "impact": 0.31,
            },
            {
                "feature": "Contract Length_Monthly",
                "value": 1,
                "impact": 0.18,
            },
        ],
        "top_negative_features": [
            {
                "feature": "Total Spend",
                "value": 850,
                "impact": -0.11,
            }
        ],
    }


def test_prediction_summary() -> str:
    """
    Generate a summary using sample prediction data.

    Returns:
        str: Generated LLM summary.
    """

    sample_prediction_data = (
        create_sample_prediction_data()
    )

    return generate_prediction_summary(
        prediction_data=sample_prediction_data,
    )


# ==========================================================
# PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    try:
        summary = test_prediction_summary()

        print()
        print("LLM PREDICTION SUMMARY")
        print("=" * 70)
        print(summary)
        print("=" * 70)
        print(f"Model: {OPENROUTER_MODEL}")
        print(f".env file: {ENV_FILE}")

    except Exception as error:
        print()
        print("LLM SUMMARY TEST FAILED")
        print("=" * 70)
        print(str(error))
        print("=" * 70)

        raise