"""Build the configured models. Kept apart so that nothing else imports the heavy packages."""

from opo.config import Settings
from opo.models.embedder import Embedder, EmbedderSpec, HashEmbedder
from opo.models.reranker import OverlapReranker, Reranker, RerankerSpec


def make_embedder(settings: Settings, model: str | None = None) -> Embedder:
    name = model or settings.embedder_model
    if name == "hash":
        return HashEmbedder()
    from opo.models.embedder import SentenceEmbedder

    return SentenceEmbedder(
        EmbedderSpec(
            model=name,
            query_template=settings.embedder_query_template,
            document_prefix=settings.embedder_document_prefix,
            max_tokens=settings.embedder_max_tokens,
            batch_size=settings.embedder_batch_size,
            adapter=settings.embedder_adapter or None,
        )
    )


def make_reranker(settings: Settings, model: str | None = None) -> Reranker:
    name = model or settings.reranker_model
    if name == "overlap":
        return OverlapReranker()
    from opo.models.reranker import YesNoReranker

    return YesNoReranker(
        RerankerSpec(
            model=name, max_tokens=settings.reranker_max_tokens, batch_size=settings.reranker_batch_size
        )
    )
