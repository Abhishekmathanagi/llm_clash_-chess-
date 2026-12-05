# LLM vs LLM Chess Match

Pits two API-based models against each other in a real chess game. `python-chess`
enforces legality — models only ever propose moves, never touch board state —
so there's no risk of an illegal or hallucinated move slipping through.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

You only need the SDK(s) for the provider(s) you're actually using
(e.g. skip `google-generativeai` if you're only doing Claude vs GPT).

## 2. Set your API keys

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
export GOOGLE_API_KEY="..."        # if using Gemini
```

## 3. Configure the matchup

Open `llm_chess.py` and edit the bottom section:

```python
white_player = Player(
    name="Claude Sonnet",
    provider="anthropic",
    model="claude-sonnet-5-5",   # use whatever current model id you want
    api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
)

black_player = Player(
    name="GPT",
    provider="openai",
    model="gpt-5.1",
    api_key=os.environ.get("OPENAI_API_KEY", ""),
)
```

Supported `provider` values out of the box: `anthropic`, `openai`, `google`.
Adding another provider (e.g. Mistral, xAI) is just one more `call_*` function
following the same signature `(model, system, user, api_key) -> str`.

## 4. Run it

```bash
python llm_chess.py
```

You'll see each move printed with an ASCII board as the game progresses:

```
 12. [White] Claude Sonnet        -> Nf3
. . . . . . . .
...
```

## How it works

- **Board state & legality**: `python-chess` is the single source of truth.
  Every model is told the current FEN, full move history, and the exact list
  of legal moves in SAN — it just has to pick one.
- **Move parsing**: each model's raw text reply is regex-matched for a SAN
  token (e.g. `Nf3`, `O-O`, `exd5+`) and validated against the board.
- **Illegal/garbled replies**: the model gets up to 3 retries with an error
  note appended to the prompt. If it still can't produce a legal move, it
  forfeits the game.
- **Output**: a full PGN (`match.pgn`) is saved at the end — you can open it
  in any chess GUI (lichess.org, chess.com analysis board, etc.) to review
  or replay the game.

## Notes / things you may want to tweak

- **Model ids drift** — double-check current model names for whichever
  providers you use before running (e.g. the exact Claude/GPT/Gemini id).
- **Cost**: each move is one API call per model. A full game can be
  40–80 moves total (20–40 per side), so budget accordingly, especially
  at higher-cost models.
- **Determinism/strength**: these are general-purpose chat models, not
  dedicated chess engines (like Stockfish) — expect mid-level, sometimes
  erratic play rather than grandmaster-caliber chess. If you want them to
  *analyze* a position instead of just blitzing moves, extend the prompt
  to ask for brief reasoning before the move line, then still parse only
  the final move token.
- **Match length**: `max_moves` caps the game at 150 plies to avoid
  infinite-loop games between weak players; adjust as needed.
- **Rate limits / delay**: the `delay` parameter between moves is a basic
  throttle — raise it if you hit rate limits.