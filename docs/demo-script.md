# Five-Minute Demo Script

1. Open `http://localhost:3000` and note the technical starter questions.
2. Ask: “I need a signal generator for radar testing up to 40 GHz. What should I consider?”
3. Show grounded answer, source chips, confidence, recommendation card, and specification gaps.
4. Ask for a pulse/delay generator, then call out the transparent fit reason.
5. Submit the lead form with a company and a timeline within three months.
6. Open `/admin`, show the hot lead and top product interest, then open its detail page.
7. Show the transcript, extracted requirements, missing information, and suggested follow-up.
8. Run `docker compose exec api python -m app.evals.run`.
9. Explain that ingestion starts from configured Acme public URLs, records errors/runs, deduplicates by
   content hash, and stores source-backed chunks with embeddings.
