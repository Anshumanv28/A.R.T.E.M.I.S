# Repo hygiene / discoverability fixes

Source: cold-outreach emails (2026-11-26, "Ruth Herrmann") offering a paid promotion
service — the sales pitch itself is skipped (no portfolio/pricing, generic lead-gen),
but the technical audit points were checked against the repo and are real. Tracked
here so they survive independently of whether that offer is ever answered.

## Manual (GitHub UI, not code — I can't do these, need you)

- [x] **Social preview image.** Done via Chrome automation 2026-11-30: built an
      HTML card (dark/teal, project name + one-line tagline + tech stack strip),
      rendered it in a real browser at 1280x640, cropped with `zoom`, uploaded to
      Settings -> General -> Social preview. Live on the repo now.
- [ ] **About panel website/demo link.** Deferred along with the HTTPS demo link
      below — user chose to leave this blank for now rather than point it at the
      HTTP-only demo. Revisit once the HTTPS link exists.

## Code / docs fixes

- [ ] **Demo is plain HTTP, README warns it may be blocked. DEFERRED — needs infra, not a doc edit.**
      `README.md` points at `http://54.87.62.83:8000` (lines ~221-241). The
      Cloudflare tunnel recipe in memory ([[project_artemis_public_demo]]) gives
      a free HTTPS URL but it's explicitly ephemeral (`*.trycloudflare.com`
      changes every `cloudflared` restart) — fine for a live demo session, not a
      permanent link to publish. A stable HTTPS link needs either a persistent
      `cloudflared` process on the EC2 box (still not guaranteed-stable for
      "quick tunnels" per Cloudflare's own docs) or a proper named tunnel
      (Cloudflare account + domain). Requires SSH access to the EC2 instance,
      which isn't available from this session — user decided 2026-11-30 to
      skip for now rather than do it live/remote.
- [x] **`requirements.txt` was UTF-16-encoded (garbled when viewed as text).**
      Confirmed: file decoded as UTF-16, every char space-separated when read as
      UTF-8/ASCII — a Windows `pip freeze >` encoding artifact. Re-saved as plain
      UTF-8, same content. **Correction to the original note:** the "broken
      install path" half of this item was already fixed in an earlier commit
      (`7a3c82e`) that added `[tool.setuptools.packages.find]` to `pyproject.toml`
      — [[project_artemis_overview]]'s claim that `pip install -e .` fails is
      stale. README already recommends `pip install -e .` first and flags
      `requirements.txt` as the risky fallback right under the Quick Start code
      block (README.md:115) — not actually "buried" as claimed in the email.
      Nothing left to do here besides the encoding fix, which is done.
- [x] **No differentiation section in README.** Added "Why A.R.T.E.M.I.S. over a
      vector-only RAG stack?" right after the architecture diagram (before
      "What's built") — names RAGFlow/AnythingLLM/bare-LangGraph explicitly,
      promotes the Sarah/Team Alpha/Project Apollo multi-hop example out of being
      a side note in the GraphRAG bullet, and points at
      `scripts/demo_graphrag.py` as the runnable proof. Closes the same gap
      flagged in [[project_artemis_review_improvements]] ("give it a stronger
      identity").

## Explicitly not doing

- **Renaming the project** ("Artemis" is a busy/collides-with-NASA name) — fair
  point but a rename is disproportionate to the payoff; skipped.
- **Engaging the paid promotion service** — no portfolio/case studies/pricing
  given; not acted on unless re-raised with more to go on.
