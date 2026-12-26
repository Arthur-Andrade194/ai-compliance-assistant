"""The parts of the page that Streamlit has no element for. Styles are in static/style.css."""

from html import escape
from pathlib import Path

from citations import reference_url
from translations import translate


STATIC_DIR = Path(__file__).resolve().parent / "static"
STYLESHEET = STATIC_DIR / "style.css"
SYMBOL = STATIC_DIR / "symbol.svg"
PORTFOLIO_URL = "https://arthur-website.vercel.app/"

LOGO = '<img class="logo" src="./app/static/logo.svg" alt="Compliance Assistant">'

# The example on the start screen. "before", "marked" and "after" quote the official text.
SAMPLES = {
    "en": {
        "question": "We had a data breach. How fast do we have to report it?",
        "answer": (
            "Without undue delay and, where feasible, within 72 hours of becoming aware "
            "of it, unless a risk to people is unlikely."
        ),
        "reference": "GDPR Article 33",
        "before": "…the controller shall without undue delay and, where feasible, ",
        "marked": "not later than 72 hours after having become aware of it",
        "after": ", notify the personal data breach to the supervisory authority…",
    },
    "es": {
        "question": "Hemos sufrido una brecha de datos. ¿Qué plazo hay para notificarla?",
        "answer": (
            "Sin dilación indebida y, de ser posible, en 72 horas desde que se tiene "
            "constancia de ella, salvo que sea improbable que haya riesgo para las personas."
        ),
        "reference": "RGPD artículo 33",
        "before": "…sin dilación indebida y, de ser posible, ",
        "marked": "a más tardar 72 horas después de que haya tenido constancia de ella",
        "after": ", a menos que sea improbable que dicha violación de la seguridad…",
    },
}


def sample_html(language):
    """Return the picture of the start screen: a question, its answer and the legal text."""
    sample = {name: escape(value) for name, value in SAMPLES[language].items()}
    url = escape(reference_url(SAMPLES[language]["reference"]))
    return f"""
<figure class="sample">
  <figcaption>{escape(translate(language, "sample"))}</figcaption>
  <p class="sample-question">{sample["question"]}</p>
  <div class="sample-answer">
    <p>{sample["answer"]}</p>
    <a href="{url}" target="_blank" rel="noopener">{sample["reference"]}</a>
  </div>
  <blockquote class="sample-law">
    <strong>{sample["reference"]}</strong>
    <p>{sample["before"]}<mark>{sample["marked"]}</mark>{sample["after"]}</p>
  </blockquote>
</figure>"""


def footer_html(language):
    """Return the notice under the question box."""
    return (
        f'<p class="notice">{escape(translate(language, "notice"))} '
        f'<a href="{PORTFOLIO_URL}" target="_blank" rel="noopener">'
        f'{escape(translate(language, "author"))}</a></p>'
    )


def example_html(regulation):
    """Return the heading of an example question."""
    return (
        f'<p class="law"><strong>{escape(regulation.label)}</strong>'
        f"<span>{escape(regulation.topic)}</span></p>"
    )
