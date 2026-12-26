"""The texts of the interface in each language."""

LANGUAGES = {"en": "English", "es": "Español"}
DEFAULT_LANGUAGE = "en"

TEXTS = {
    "en": {
        "title": "AI Compliance Assistant",
        "headline": "Ask the regulation. Get the exact Article.",
        "sample": "Example",
        "new_chat": "New chat",
        "notice": "For information only, not legal advice.",
        "author": "Made by Arthur A. West",
        "introduction": (
            "Ask a question about EU digital regulation. Answers cite the exact Article, "
            "Recital or Annex and link to the official text."
        ),
        "missing_key": (
            "The OpenAI API key is not configured. "
            "Add OPENAI_API_KEY to the environment variables in Render."
        ),
        "preparing": "Preparing the regulations (this happens automatically)...",
        "preparing_failed": "Could not prepare the regulations: {error}",
        "about": "About the regulations",
        "read_official_text": "Read it on EUR-Lex",
        "selector": "Regulations to search",
        "selector_help": "Click a regulation to include it or leave it out.",
        "ask": "Ask a question (up to {maximum} characters)...",
        "nothing_selected": "Select at least one regulation above",
        "examples": "Try one of these:",
        "searched": "Searched: {regulations}",
        "passages": "Source passages",
        "answering": "Finding relevant passages and preparing an answer...",
        "cut_short": "This answer was cut short. Try a narrower question.",
        "answer_failed": "Could not generate a document-based response: {error}",
        "question_too_long": (
            "Your question is {length} characters long. "
            "The maximum is {maximum}. Please shorten it and try again."
        ),
        "session_limit": "You have reached the limit of {maximum} questions for this session.",
        "daily_limit": (
            "The assistant has reached its daily question limit for all visitors. "
            "Please come back after midnight UTC."
        ),
    },
    "es": {
        "title": "Asistente de cumplimiento normativo con IA",
        "headline": "Pregunta a la normativa. Obtén el artículo exacto.",
        "sample": "Ejemplo",
        "new_chat": "Nuevo chat",
        "notice": "Solo a título informativo, no es asesoramiento jurídico.",
        "author": "Creado por Arthur A. West",
        "introduction": (
            "Haz una pregunta sobre la normativa digital de la UE. Las respuestas citan el "
            "artículo, considerando o anexo exacto y enlazan al texto oficial."
        ),
        "missing_key": (
            "La clave de la API de OpenAI no está configurada. "
            "Añade OPENAI_API_KEY a las variables de entorno en Render."
        ),
        "preparing": "Preparando la normativa (es un proceso automático)...",
        "preparing_failed": "No se ha podido preparar la normativa: {error}",
        "about": "Acerca de la normativa",
        "read_official_text": "Leer en EUR-Lex",
        "selector": "Normativa en la que buscar",
        "selector_help": "Haz clic en una norma para incluirla o excluirla.",
        "ask": "Haz una pregunta (máximo {maximum} caracteres)...",
        "nothing_selected": "Selecciona al menos una norma arriba",
        "examples": "Prueba con una de estas:",
        "searched": "Búsqueda en: {regulations}",
        "passages": "Fragmentos consultados",
        "answering": "Buscando los fragmentos relevantes y preparando la respuesta...",
        "cut_short": "Esta respuesta se ha cortado. Prueba con una pregunta más concreta.",
        "answer_failed": (
            "No se ha podido generar una respuesta basada en los documentos: {error}"
        ),
        "question_too_long": (
            "Tu pregunta tiene {length} caracteres. "
            "El máximo es {maximum}. Acórtala e inténtalo de nuevo."
        ),
        "session_limit": "Has alcanzado el límite de {maximum} preguntas para esta sesión.",
        "daily_limit": (
            "El asistente ha alcanzado el límite diario de preguntas de todos los "
            "visitantes. Vuelve después de la medianoche (UTC)."
        ),
    },
}


def browser_language(locale):
    """Return the app language for a browser locale such as "es-MX"."""
    language = (locale or "").replace("_", "-").split("-")[0].lower()
    return language if language in LANGUAGES else DEFAULT_LANGUAGE


def translate(language, name, **values):
    """Return a text of the interface with its values filled in."""
    separator = "." if language == "es" else ","
    values = {
        key: f"{value:,}".replace(",", separator) if isinstance(value, int) else value
        for key, value in values.items()
    }
    return TEXTS[language][name].format(**values)
