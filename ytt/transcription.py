"""Transcription processing: ASR inference, hallucination filtering, and buffering."""

import datetime
import logging
import re
import string
import time
from collections.abc import Callable

import numpy as np
import torch
from torchao.quantization import Int4WeightOnlyConfig, quantize_
from torchao.quantization.quantize_.workflows import Int4PackingFormat
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

logger = logging.getLogger(__name__)

TRANSCRIPTION_INTERVAL: float = 1.0

MODEL_ID: str = "CohereLabs/cohere-transcribe-2.0"
LANGUAGE: str = "en"
PACKING_FORMAT: Int4PackingFormat = Int4PackingFormat.TILE_PACKED_TO_4D

# Leading punctuation and whitespace are stripped from transcriptions. Quotes are
# excluded, since text can legitimately begin with a quote.
LEADING_CHARS_TO_STRIP: str = (
    string.punctuation.replace('"', "").replace("'", "") + string.whitespace
)

# Typographic characters normalized to ASCII equivalents before non-ASCII removal,
# so punctuation like curly quotes survives instead of vanishing.
TYPOGRAPHIC_REPLACEMENTS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
}


def strip_non_ascii(text: str) -> str:
    """Normalize typographic punctuation, drop non-ASCII characters, and strip leading punctuation.

    Typographic forms (curly quotes, dashes, ellipsis, non-breaking space) are
    replaced with ASCII equivalents first, so they survive. Other non-ASCII
    characters are removed, and the leading cleanup removes what is left behind
    by removed characters, so `"<non-ascii>. Hello."` becomes `"Hello."`. Quotes
    at the start are kept, and trailing punctuation is untouched.

    Args:
        text: Raw ASR transcription.

    Returns:
        ASCII-only text with leading punctuation and whitespace removed.

    """
    for typographic, replacement in TYPOGRAPHIC_REPLACEMENTS.items():
        text = text.replace(typographic, replacement)
    ascii_text: str = text.encode("ascii", "ignore").decode("ascii")
    return ascii_text.lstrip(LEADING_CHARS_TO_STRIP)


# Quote characters tracked by normalize_quotes.
QUOTE_CHARS: tuple[str, str] = ("'", '"')


def normalize_quotes(text: str) -> str:
    """Balance quotation marks and normalize them to double quotes.

    The ASR model sometimes opens a quote and omits the closing one, and it tends
    to use single quotes for quoted speech. This appends the missing closing
    quote(s) and rewrites single-quote quotations as double quotes. Apostrophes
    inside words are never touched: contractions (``don't``, ``it's``, ``He's``),
    possessives (``women's``, ``boys'``), and decade forms (``90's``) are treated
    as part of the word. A single quote nested inside an open double quote stays
    single, so nesting like ``"He said 'hi'"`` is preserved.

    Args:
        text: ASCII transcription text.

    Returns:
        Text with balanced, double-quoted quotation marks.

    """
    result: list[str] = []
    # Open quotes as (original character, character to emit).
    open_quotes: list[tuple[str, str]] = []
    for i, char in enumerate(text):
        if char not in QUOTE_CHARS:
            result.append(char)
            continue
        prev: str = text[i - 1] if i > 0 else ""
        nxt: str = text[i + 1] if i + 1 < len(text) else ""
        # An apostrophe between word characters is inside a word, not a quote.
        if prev.isalnum() and nxt.isalnum():
            result.append(char)
            continue
        # A quote matching the innermost open quote closes it.
        if open_quotes and open_quotes[-1][0] == char:
            result.append(open_quotes.pop()[1])
            continue
        # A quote followed by quoted content opens a quotation.
        if nxt.isalnum():
            # A single quote stays single only when nested inside a double quote.
            nested = char == "'" and any(emitted == '"' for _, emitted in open_quotes)
            emitted: str = "'" if nested else '"'
            open_quotes.append((char, emitted))
            result.append(emitted)
            continue
        # Any other quote is stray and kept as-is.
        result.append(char)
    # Close any still-open quotes.
    for _, emitted in reversed(open_quotes):
        result.append(emitted)
    return "".join(result)


class TranscriptionBuffer:
    """Accumulates and manages transcription segments with truncation support.

    Supports both committed (finalized) segments and intermediate (in-progress)
    text, with configurable character limits and inactivity timeouts.
    """

    def __init__(self, max_chars: int = 144, reset_timeout: float = 10.0) -> None:
        """Initialize the transcription buffer.

        Args:
            max_chars: Maximum character count for output. Longer text is truncated.
            reset_timeout: Seconds of inactivity before a new segment starts fresh.

        """
        self.max_chars: int = max_chars
        self.reset_timeout: float = reset_timeout
        self._text: str = ""
        self._last_update: float = 0.0
        self._segments: list[tuple[float, str]] = []
        self.intermediate: str = ""

    def push(self, new_text: str) -> None:
        """Push intermediate text into the buffer without committing."""
        if not new_text:
            return
        now: float = time.time()
        self.intermediate = new_text

        if (now - self._last_update) > self.reset_timeout:
            self._text = ""
            self._segments.clear()

        self._last_update = now

    def commit(self) -> None:
        """Commit intermediate text as a finalized segment."""
        if not self.intermediate:
            return

        new_text: str = self.intermediate.strip()
        if new_text[-1] not in string.punctuation:
            new_text += "."

        if self._text:
            self._text += " " + new_text
        else:
            self._text = new_text

        now: float = time.time()
        self._segments.append((now, new_text))
        self._last_update = now
        self.intermediate = ""

    def get(self, force_typing: bool = False) -> str:
        """Retrieve the current full transcription (possibly truncated).

        Args:
            force_typing: If True and no recent activity, shows ellipsis only.

        Returns:
            Truncated transcription text with an ellipsis if needed.

        """
        if (time.time() - self._last_update) > self.reset_timeout:
            self._text = ""
        text: str = (self._text + " " + self.intermediate).strip()

        if self.intermediate:
            text = text.rstrip(string.punctuation)
            text += "\u22ef"
        elif force_typing:
            text = (text + " \u22ef").strip()

        if len(text) <= self.max_chars:
            return text

        # Truncate to fit within max_chars, preserving word boundaries
        text = text[-self.max_chars + 2 :]
        first_space: int = text.index(" ")
        text = text[first_space + 1 :]
        return "\u2026 " + text

    def get_full(self) -> str:
        """Retrieve the full, untruncated transcription."""
        return (self._text + " " + self.intermediate).strip()

    def last(self) -> str | None:
        """Return the most recently committed segment text, or None."""
        if not self._segments:
            return None
        return self._segments[-1][1]

    def get_segments(self) -> list[tuple[float, str]]:
        """Return a snapshot of all committed segments with timestamps.

        Timestamps are UNIX epoch floats (seconds since epoch).
        """
        return list(self._segments)

    def clear(self) -> None:
        """Clear the buffer and all segments."""
        self._text = ""
        self._last_update = 0.0
        self._segments.clear()
        self.intermediate = ""


def _is_quantizable(module: torch.nn.Module, fqn: str) -> bool:
    """Check whether a module should get int4 weight-only quantization.

    Linear layers are quantized, except inside the alignment head: the model keeps
    that head in fp32, and torchao int4 packing requires bf16 weights. The head only
    powers word timestamps, which transcription does not use.
    """
    return isinstance(module, torch.nn.Linear) and not fqn.startswith("alignment_head.")


class TranscriptionRunner:
    """Processes audio chunks through ASR, filters hallucinations, and updates the buffer.

    Wraps Cohere Transcribe 2 inference through transformers, applies hallucination
    and erase detection, and fires callbacks for commit, intermediate update, and
    erase events.

    The model runs with torchao int4 weight-only quantization and flash attention.
    """

    def __init__(
        self,
        *,
        transcription_buffer: TranscriptionBuffer,
        hallucinations: list[str],
        erase_keyword: str | None,
        replacements: dict[str, str],
        on_commit: Callable[[], None],
        on_intermediate: Callable[[], None],
        on_erase: Callable[[], None],
    ) -> None:
        """Initialize the transcription runner.

        Args:
            transcription_buffer: Shared buffer for accumulating transcriptions.
            hallucinations: Strings to drop as ASR hallucinations.
            erase_keyword: Phrase that triggers a buffer clear when detected.
            replacements: Mapping of phrases to auto-correct (key → value).
            on_commit: Callback fired when a segment is committed
            on_intermediate: Callback fired with intermediate updates
            on_erase: Callback fired when erase keyword is detected.

        """
        self.transcription_buffer = transcription_buffer

        # Load ASR model and processor (heavy — done once at construction)
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        # Hub kernels are disabled: the liger-kernels RMSNorm build requires triton,
        # which has no Windows wheels, and its import failure aborts model loading.
        # The kernels are optional optimizations; attention and quantization below
        # provide the performance instead.
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="flash_attention_2",
            use_kernels=False,
        )
        # Quantization runs after load rather than through TorchAoConfig: the model
        # keeps its alignment head in fp32, which the load-time torchao integration
        # cannot quantize. The filter above excludes it.
        quantize_(
            self.model,
            Int4WeightOnlyConfig(int4_packing_format=PACKING_FORMAT),
            filter_fn=_is_quantizable,
        )

        self.hallucinations: list[str] = hallucinations
        self.erase_keyword: str | None = erase_keyword
        self._replacements: dict[str, str] = replacements
        self._on_commit: Callable[[], None] = on_commit
        self._on_intermediate: Callable[[], None] = on_intermediate
        self._on_erase: Callable[[], None] = on_erase

    def _apply_replacements(self, text: str) -> str:
        """Apply configured phrase replacements (case-insensitive).

        Iterates over each replacement pair and replaces all occurrences of the
        key with the corresponding value.  Matching is case-insensitive so that
        "BIG SAID", "Big Said", and "big said" all get corrected.

        Args:
            text: The original ASR transcription.

        Returns:
            Text with all configured replacements applied.

        """
        for pattern, replacement in self._replacements.items():
            escaped = re.escape(pattern)
            text = re.sub(escaped, replacement, text, flags=re.IGNORECASE)
        return text

    def _transcribe(self, audio_array: np.ndarray) -> str:
        """Run ASR inference on one chunk and return the transcription text.

        The decoder needs the audio_chunk_index from the request because the
        feature extractor auto-chunks audio longer than 35 seconds, which VAD
        segments can exceed.

        Args:
            audio_array: Audio data as a numpy array (mono, 16 kHz).

        Returns:
            Transcription text for the chunk.

        """
        inputs = self.processor.apply_transcription_request(
            audio=audio_array, language=LANGUAGE
        )
        inputs = inputs.to(self.model.device, self.model.dtype)

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs)

        transcription: str = self.processor.decode(
            output_ids,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]
        torch.cuda.empty_cache()
        return transcription.strip()

    def process_chunk(self, audio_array: np.ndarray) -> bool:
        """Process a single audio chunk through the ASR model.

        Args:
            audio_array: Audio data as a numpy array (mono, 16 kHz).

        """
        try:
            raw_text: str = self._transcribe(audio_array)
            logger.debug("Raw transcription: %r", raw_text)
            new_text: str = normalize_quotes(strip_non_ascii(raw_text))

            if not new_text:
                logger.debug(
                    "Dropping transcription with no ASCII text left: %r", raw_text
                )
                return False

            # Apply user-defined replacements after non-ASCII stripping
            new_text = self._apply_replacements(new_text)

            # Filter hallucinations
            if (new_text in self.hallucinations) or (
                len(new_text) == 2 and new_text[1] == "."
            ):
                logger.debug("Dropping hallucinated transcription: %r", new_text)
                return False

            if not new_text:
                return False

            # Check erase keyword before notifying — fires after push so buffer
            # reflects current state; on_erase clears intermediate when detected
            if self.erase_keyword and self._is_erase_keyword(new_text):
                return True

            # Push to buffer
            self.transcription_buffer.push(new_text)
            self._on_intermediate()
        except Exception:
            logger.exception("Error transcribing")
        return False

    def commit_segment(self) -> None:
        """Commit the current intermediate text as a final segment."""
        if not self.transcription_buffer.intermediate:
            self._on_intermediate()
            return

        self.transcription_buffer.commit()

        timestamp: str = datetime.datetime.now().strftime("%H:%M:%S")
        displayed_text: str | None = self.transcription_buffer.last()
        if displayed_text:
            logger.info("[%s] %s", timestamp, displayed_text)

        # Fire commit callback — BroadcastManager reads from its buffer dependency
        # and selects .last() (Twitch), .get() (OSC), or .get_full() (clipboard)
        self._on_commit()

    def _is_erase_keyword(self, text: str) -> bool:
        """Check if the intermediate text matches the configured erase keyword.

        Clears the transcription buffer and fires the ``on_erase`` callback
        when a match is found.

        Returns:
            True if the erase keyword was detected, False otherwise.
        """
        cleaned: str = text.lower().strip(".")
        if cleaned == self.erase_keyword:
            logger.info("Erase keyword detected — clearing buffer.")
            self.transcription_buffer.clear()
            self._on_erase()
            return True
        return False
