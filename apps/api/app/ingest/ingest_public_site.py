import argparse
import hashlib
import re
import time
from collections import deque
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.core.database import SessionLocal, create_tables
from app.models import ChunkType, Document, DocumentChunk, DocumentType, IngestionError, IngestionRun
from app.ingest.chunking import chunk_text
from app.ingest.structured_products import extract_structured_product, upsert_structured_product
from app.services.embeddings import get_embedding_client

PRIORITY_TERMS = ["signal generator", "pulse", "waveform", "spectrum", "isotope", "radiation", "pulsed power", "power sensor"]
EXTRACTION_VERSION = "v3"
# The site serves a 403/404 to non-browser agents at its WAF; a realistic UA is required. robots.txt
# is crawl-friendly (Allow: /, ai-train=yes, Crawl-delay 2) so honor a polite delay.
USER_AGENT = "Mozilla/5.0 (compatible; AcmeProductAdvisor/0.1; +https://www.acme-instruments.example)"


def fetch_sitemap_urls(sitemap_url: str) -> list[str]:
    """Return the <loc> URLs from a sitemap, product hubs and priority-term pages first."""
    response = requests.get(sitemap_url, timeout=30, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    urls = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", response.text)

    def rank(url: str) -> tuple[int, str]:
        lower = url.lower()
        if lower.endswith("-home.html"):
            return (0, url)  # product hubs first
        if any(term.replace(" ", "-") in lower or term in lower for term in PRIORITY_TERMS):
            return (1, url)
        return (2, url)

    return [u for u in sorted(dict.fromkeys(urls), key=rank)]
REMOVE_SELECTORS = [
    "header",
    "nav",
    "footer",
    "form",
    "script",
    "style",
    "noscript",
    ".breadcrumbs",
    ".elementor-location-header",
    ".elementor-location-footer",
    ".elementor-location-popup",
    ".elementor-widget-video-playlist",
    "[class*='mega-menu']",
]
BOILERPLATE_PHRASES = [
    "Skip to content",
    "You are here:",
    "Powered by Bioz",
    "Quote Contact Datasheet Price List",
]


def extract_main_text(soup: BeautifulSoup) -> str:
    main = soup.find("main") or soup.body
    if not main:
        return ""
    for selector in REMOVE_SELECTORS:
        for element in main.select(selector):
            element.decompose()
    text = " ".join(main.get_text(" ", strip=True).split())
    for phrase in BOILERPLATE_PHRASES:
        text = text.replace(phrase, "")
    return " ".join(text.split())


def ingest(max_pages: int, delay: float, dry_run: bool, sitemap_url: str | None = None) -> None:
    create_tables()
    settings = get_settings()
    if sitemap_url:
        queue = deque(fetch_sitemap_urls(sitemap_url))
    else:
        queue = deque(settings.ingestion_seed_urls.split(","))
    visited: set[str] = set()
    embedding_client = get_embedding_client()
    with SessionLocal() as db:
        run = IngestionRun(status="running")
        db.add(run)
        db.commit()
        while queue and len(visited) < max_pages:
            url = queue.popleft().strip()
            if url in visited:
                continue
            visited.add(url)
            try:
                response = requests.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")
                text = extract_main_text(soup)
                if len(text) < 100:
                    continue
                title = soup.title.get_text(strip=True) if soup.title else url
                content_hash = hashlib.sha256(f"{EXTRACTION_VERSION}:{text}".encode()).hexdigest()
                if not dry_run:
                    product_data = extract_structured_product(url, text)
                    product = upsert_structured_product(db, product_data) if product_data else None
                    doc = db.scalar(select(Document).where(Document.source_url == url))
                    if doc and doc.content_hash == content_hash:
                        if product:
                            doc.product_id = product.id
                            db.execute(
                                DocumentChunk.__table__.update()
                                .where(DocumentChunk.document_id == doc.id)
                                .values(product_id=product.id)
                            )
                        doc = None
                    elif doc:
                        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
                        doc.title = title
                        doc.product_id = product.id if product else None
                        doc.content_hash = content_hash
                        doc.ingested_at = datetime.now(timezone.utc)
                    elif db.scalar(select(Document.id).where(Document.content_hash == content_hash)):
                        # Identical content already ingested at another URL (content_hash is unique);
                        # skip rather than violating the constraint and poisoning the session.
                        doc = None
                    else:
                        doc = Document(product_id=product.id if product else None, title=title, source_url=url, document_type=DocumentType.product_page, content_hash=content_hash)
                        db.add(doc)
                    if doc:
                        db.flush()
                        chunks = chunk_text(text)
                        texts = [c.text for c in chunks]
                        embeddings = embedding_client.embed_batch(texts)
                        for chunk, vector in zip(chunks, embeddings):
                            db.add(DocumentChunk(
                                product_id=product.id if product else None,
                                document_id=doc.id,
                                chunk_text=chunk.text,
                                chunk_type=ChunkType.product_overview,
                                chunk_metadata={
                                    "ingested": True,
                                    "chunk_index": chunk.chunk_index,
                                    "section": chunk.section,
                                    "char_start": chunk.char_start,
                                    "char_end": chunk.char_end,
                                },
                                embedding=vector,
                                embedding_model=embedding_client.model_id,
                                embedding_version=embedding_client.model_id,
                                source_title=title,
                                source_url=url,
                            ))
                for anchor in soup.select("a[href]"):
                    candidate = urljoin(url, anchor["href"]).split("#")[0]
                    if urlparse(candidate).netloc == urlparse(url).netloc and candidate not in visited:
                        label = anchor.get_text(" ", strip=True).lower()
                        if any(term in label or term in candidate.lower() for term in PRIORITY_TERMS):
                            queue.appendleft(candidate)
                        else:
                            queue.append(candidate)
                db.commit()
            except Exception as exc:
                db.rollback()  # recover the session so a bad page doesn't abort the whole crawl
                db.add(IngestionError(run_id=run.id, url=url, error=str(exc)))
                db.commit()
            time.sleep(delay)
        run.status = "completed"
        run.pages_processed = str(len(visited))
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
    print(f"{'Dry-run processed' if dry_run else 'Ingested'} {len(visited)} pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=int, default=get_settings().ingestion_max_pages)
    parser.add_argument("--delay", type=float, default=get_settings().ingestion_request_delay_seconds)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--sitemap",
        nargs="?",
        const=get_settings().ingestion_sitemap_url,
        default=None,
        help="Seed the crawl from a sitemap.xml (defaults to the configured Acme sitemap).",
    )
    args = parser.parse_args()
    ingest(args.max_pages, args.delay, args.dry_run, sitemap_url=args.sitemap)
