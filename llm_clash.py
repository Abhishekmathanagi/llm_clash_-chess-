
#!/usr/bin/env python3

import os
import re
import sys
import time

from dataclasses import dataclass
from typing import Optional

import chess
import chess.pgn


# ============================================================
# API PROVIDERS
# ============================================================

def call_anthropic(model: str, system: str, user: str, api_key: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)

    response = client.messages.create(
        model=model,
        max_tokens=200,
        system=system,
        messages=[{"role": "user", "content": user}],
    )

    return response.content[0].text


def call_openai(model: str, system: str, user: str, api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        max_completion_tokens=200,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("OpenAI returned an empty response.")

    return content


def call_google(model: str, system: str, user: str, api_key: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=200,
            temperature=0.2,
        ),
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text


PROVIDERS = {
    "anthropic": call_anthropic,
    "openai": call_openai,
    "google": call_google,
}


# ============================================================
# PLAYER DEFINITION
# ============================================================

@dataclass
class Player:
    name: str
    provider: str
    model: str
    api_key: str


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a competitive chess engine.

You will receive:
1. Your playing color.
2. The current board position in FEN notation.
3. The complete move history.
4. A list of all legal moves.

Your task is to choose the strongest legal move.

IMPORTANT RULES:
- Respond with ONLY one move in Standard Algebraic Notation (SAN).
- Never provide explanations.
- Never provide markdown.
- Never invent a move.
- Choose only from the supplied legal moves.
- If you are in check, you must address it.

Example responses:
Nf3
e4
O-O
Qxe7+
"""


# ============================================================
# BUILD USER PROMPT
# ============================================================

def build_user_prompt(
    board: chess.Board,
    history_san: list[str],
    color_name: str,
) -> str:

    history_str = " ".join(
        f"{(i // 2) + 1}. {move}" if i % 2 == 0 else move
        for i, move in enumerate(history_san)
    )

    if not history_str:
        history_str = "(No moves yet)"

    legal_moves = sorted(
        board.san(move) for move in board.legal_moves
    )

    legal_moves_str = ", ".join(legal_moves)

    return f"""
You are playing as {color_name}.

Move history:
{history_str}

Current board (FEN):
{board.fen()}

Legal moves:
{legal_moves_str}

Choose exactly ONE move from the legal moves list.

Your move (SAN only):
"""


# ============================================================
# EXTRACT CHESS MOVE
# ============================================================

def extract_move(raw: str) -> str:
    """
    Extract a possible SAN move from the model response.
    """

    if not raw:
        return ""

    raw = raw.strip()

    # Remove common markdown formatting.
    raw = raw.replace("`", "").replace("*", "")

    # Match castling or standard SAN notation.
    pattern = (
        r"(?<![a-zA-Z0-9])"
        r"(?:O-O-O|O-O|"
        r"[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8]"
        r"(?:=[QRBN])?[+#]?)"
        r"(?![a-zA-Z0-9])"
    )

    match = re.search(pattern, raw)

    if match:
        return match.group(0)

    # Fall back to the first token.
    return raw.split()[0] if raw.split() else ""


# ============================================================
# GET MOVE FROM AI
# ============================================================

def get_move(
    player: Player,
    board: chess.Board,
    history_san: list[str],
    color_name: str,
    max_retries: int = 3,
) -> Optional[chess.Move]:

    provider_function = PROVIDERS[player.provider]

    error_note = ""

    for attempt in range(max_retries):

        user_prompt = build_user_prompt(
            board,
            history_san,
            color_name,
        )

        if error_note:
            user_prompt += (
                f"\nYour previous move '{error_note}' was invalid. "
                "Choose a move from the legal moves list."
            )

        try:
            raw_response = provider_function(
                player.model,
                SYSTEM_PROMPT,
                user_prompt,
                player.api_key,
            )

        except Exception as error:
            print(
                f"\n[API error from {player.name}: {error}]"
            )

            if attempt < max_retries - 1:
                print("Retrying API request...")
                time.sleep(2)

            continue

        candidate = extract_move(raw_response)

        try:
            move = board.parse_san(candidate)

            return move

        except (ValueError, chess.InvalidMoveError,
                chess.IllegalMoveError, chess.AmbiguousMoveError):

            error_note = candidate

            print(
                f"[{player.name} proposed invalid move: "
                f"'{candidate}'. Attempt "
                f"{attempt + 1}/{max_retries}]"
            )

    # API failures and illegal moves are handled differently.
    raise RuntimeError(
        f"{player.name} could not provide a valid move "
        f"after {max_retries} attempts."
    )


# ============================================================
# GAME LOOP
# ============================================================

def play_game(
    white: Player,
    black: Player,
    max_moves: int = 150,
    delay: float = 0.5,
):

    board = chess.Board()

    history_san: list[str] = []

    game = chess.pgn.Game()

    game.headers["White"] = white.name
    game.headers["Black"] = black.name
    game.headers["Event"] = "LLM vs LLM Chess Match"

    node = game

    move_num = 0
    result = "*"

    while not board.is_game_over() and move_num < max_moves:

        current = (
            white if board.turn == chess.WHITE else black
        )

        color_name = (
            "White" if board.turn == chess.WHITE else "Black"
        )

        print(f"\nThinking: {current.name} ({color_name})...")

        try:
            move = get_move(
                current,
                board,
                history_san,
                color_name,
            )

        except RuntimeError as error:

            print(f"\nGame interrupted: {error}")

            # An API failure is not automatically a chess forfeit.
            result = "*"
            break

        if move is None:

            print(f"\n{current.name} forfeits.")

            result = (
                "0-1" if color_name == "White" else "1-0"
            )

            break

        san = board.san(move)

        board.push(move)

        history_san.append(san)

        node = node.add_variation(move)

        move_num += 1

        print(
            f"{move_num:>3}. [{color_name:5}] "
            f"{current.name:15} -> {san}"
        )

        print(board)
        print()

        time.sleep(delay)

    else:

        if board.is_game_over():

            outcome = board.outcome()

            result = board.result()

            print(
                "\nGame over:",
                result,
                "-",
                outcome.termination.name,
            )

        else:

            print(
                f"\nMaximum move limit ({max_moves}) reached."
            )

            result = "*"

    game.headers["Result"] = result

    # Save the complete game.
    pgn_path = "match.pgn"

    with open(pgn_path, "w", encoding="utf-8") as file:
        exporter = chess.pgn.StringExporter(
            headers=True,
            variations=True,
            comments=True,
        )

        file.write(game.accept(exporter))

    print(f"\nResult: {result}")
    print(f"Full game saved to {pgn_path}")

    return board, game


# ============================================================
# CONFIGURATION
# ============================================================

if __name__ == "__main__":

    google_api_key = os.environ.get("GOOGLE_API_KEY", "")
    openai_api_key = os.environ.get("OPENAI_API_KEY", "")

    if not google_api_key or not openai_api_key:

        print("Missing API keys!")

        print("Set GOOGLE_API_KEY and OPENAI_API_KEY first.")

        sys.exit(1)

    white_player = Player(
        name="GPT",
            provider="openai",
            model=os.environ.get(
                "OPENAI_MODEL",
                "gpt-5.1",
            ),
            api_key=openai_api_key,
    )

    black_player = Player(
        name="GPT",
        provider="openai",
        model=os.environ.get(
            "OPENAI_MODEL",
            "gpt-5.1",
        ),
        api_key=openai_api_key,
    )

    print("=" * 50)
    print("        LLM CHESS CLASH")
    print("=" * 50)

    print(f"White : {white_player.name} ({white_player.model})")
    print(f"Black : {black_player.name} ({black_player.model})")

    print("=" * 50)

    play_game(
        white_player,
        black_player,
        max_moves=150,
        delay=0.5,
    )
