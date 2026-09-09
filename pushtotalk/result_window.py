"""
The window you keep talking to, and the one that shows what came before.

Ask mode already puts its answer on the clipboard, so this window is not the
delivery mechanism — it is the conversation. The first answer arrives here, and
because the obvious next thing to do with an answer is to ask about it, the
window stays open and takes follow-ups: typed into the box at the bottom, or
spoken with the same shortcut that started it. Each follow-up carries the
earlier turns back to the model, so "and in Python?" is a question it can
actually answer.

The whole exchange lives in one text view rather than a stack of per-turn
widgets. That is what makes selection work across the entire conversation, keeps
the leading consistent, and means a growing chat scrolls inside a window that
never changes size.

A single answer is archived per recording as before. A *conversation* — anything
that got a follow-up — is a different object: its turns are only meaningful in
order, and a typed follow-up has no recording to hang off. So once a second turn
happens, the exchange is also written as its own document, and the same text the
copy button produces is stored inside it.

The history view is the same window pointed at the archive.

Both are ordinary, focusable windows: unlike the overlay they are meant to be
read and interacted with, so they behave like normal application windows and
close on Escape.

Design contract:
- {P} GTK is initialised; the caller is on the GTK main thread. ``on_ask`` does
  not block — it starts the request and returns.
- {Q} Every method returns immediately. Text from the model, from a transcript,
  or from disk is inserted as literal buffer text and never parsed as markup, so
  no content can alter the window's presentation. At most one request is in
  flight per window: while one is pending the input is disabled, so a second
  cannot be started from the UI.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from collections.abc import Callable

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")

from gi.repository import Gdk, GLib, Gtk, Pango

from . import archive, theme
from .settings import Settings

logger = logging.getLogger(__name__)

# The conversation area grows with the text between these bounds, then scrolls,
# so a long chat does not turn into a window taller than the screen.
_MIN_ANSWER_HEIGHT = 110
_MAX_ANSWER_HEIGHT = 520

# How long an open conversation stays warm. A spoken question inside this window
# continues the chat; after it, the same shortcut starts a fresh one. Without a
# limit, a window left open overnight would silently thread tomorrow's unrelated
# question into yesterday's conversation.
_WARM_SECONDS = 300.0

# Shown in place of the answer while the model is still thinking.
_PENDING_TEXT = "…"

# Fixed width, so the only thing that changes as a chat grows is its height.
_WINDOW_WIDTH = 760
# Never leave less than this much of the work area free, so a long conversation
# cannot produce a window taller than the screen it is on.
_SCREEN_MARGIN = 80

# Speaker labels, used both in the window and in the copied text.
YOU = "You"
THEM = "AI"


@dataclass
class Turn:
    """One exchange. ``answer`` is empty while the reply is still pending."""

    question: str
    answer: str = ""
    # Identifies which request this turn is waiting for. Ask requests are not
    # serialised — a second recording can be finished and sent while the first
    # is still in flight — so "the turn at the end of the list" is not the same
    # thing as "the turn this reply belongs to".
    token: int = 0
    # The recording a spoken question came from; empty for one that was typed.
    # Kept so a conversation in the archive can be traced back to its audio.
    source: str = ""

    @property
    def pending(self) -> bool:
        return not self.answer


class ResultWindow:
    """An Ask conversation: the turns so far, and a box to add another."""

    def __init__(
        self,
        on_copy: Callable[[str], bool],
        on_ask: Callable[[str, list[Turn], int], None] | None = None,
        on_conversation: Callable[[str, list[Turn], datetime], None]
        | None = None,
    ) -> None:
        """
        Args:
            on_copy: Puts text on the clipboard; returns True on success.
            on_ask: Starts a follow-up request and returns immediately —
                answering it must not block the GTK thread. The window passes
                the question, the turns before it, and a token identifying the
                request, and expects a later ``resolve_pending`` or
                ``fail_pending`` carrying that same token. When None, the
                follow-up box is not shown at all.
            on_conversation: Called with ``(conversation_id, turns, started)``
                once an
                exchange has more than one turn, and again after every
                further turn, so the conversation can be persisted. Never called
                for a lone question and answer — that is already archived per
                recording.
        """
        self._on_copy = on_copy
        self._on_ask = on_ask
        self._on_conversation = on_conversation

        self._window: Gtk.Window | None = None
        self._body: Gtk.TextView | None = None
        self._footer: Gtk.Label | None = None
        self._entry: Gtk.Entry | None = None
        self._send_button: Gtk.Button | None = None

        self._turns: list[Turn] = []
        self._next_token = 0
        self._conversation_id = ""
        self._started = datetime.now()
        self._touched = 0.0

    # ── state ────────────────────────────────────────────────────────────

    @property
    def turns(self) -> list[Turn]:
        """The conversation so far, oldest first. A copy — mutate nothing."""
        return list(self._turns)

    def is_warm(self) -> bool:
        """True when a spoken question should continue this conversation.

        Requires a visible window holding a settled conversation that was last
        touched recently. A pending turn makes it False: a question asked while
        the model is still answering the previous one is a new thought, not a
        follow-up to an answer nobody has read yet.
        """
        if self._window is None or not self._window.get_visible():
            return False
        if not self._turns or self._turns[-1].pending:
            return False
        return (time.monotonic() - self._touched) < _WARM_SECONDS

    def conversation_text(self) -> str:
        """The whole conversation as speaker-labelled plain text."""
        return archive.format_conversation(
            [(turn.question, turn.answer) for turn in self._turns
             if not turn.pending],
            you=YOU, them=THEM,
        )

    # ── showing content ──────────────────────────────────────────────────

    def begin_pending(
        self, question: str, *, follow_up: bool, source: str = ""
    ) -> int:
        """Show a question whose answer has not arrived yet.

        Args:
            question: The question being sent.
            follow_up: True to append to the current conversation, False to
                start a new one. A caller that passes True when the window is
                not warm still gets a new conversation, since there is nothing
                to follow up on.
            source: Name of the recording the question was spoken into, if it
                was spoken.

        Returns:
            A token identifying this request. It must be handed back to
            ``resolve_pending`` or ``fail_pending``; a reply carrying any other
            token is ignored.
        """
        self._ensure_built()
        self._next_token += 1
        token = self._next_token
        if follow_up and self._turns and not self._turns[-1].pending:
            self._turns.append(
                Turn(question=question, source=source, token=token)
            )
        else:
            self._reset(
                question=question, answer="", source=source, token=token
            )
        self._render()
        self._set_footer("Thinking…")
        self._set_busy(True)
        self._present()
        return token

    def resolve_pending(
        self, token: int, answer: str, footnote: str = ""
    ) -> None:
        """Fill in the answer to the question identified by ``token``.

        Args:
            token: The value ``begin_pending`` returned for this request.
            answer: The model's reply. Must be non-empty.
            footnote: Model name, timing and token counts.

        A reply whose token does not match the waiting turn is discarded. That
        is what stops a slow answer from being pinned to whatever question came
        after it — the wrong pairing would then be shown, archived, and replayed
        to the model as conversation history.
        """
        if not self._matches(token):
            logger.info(
                "Discarding an answer for request %d; it is no longer the "
                "question on screen", token,
            )
            return
        self._turns[-1].answer = answer
        self._touched = time.monotonic()
        self._render()
        self._set_footer(footnote)
        self._set_busy(False)
        self._persist()

    def fail_pending(self, token: int, message: str) -> None:
        """Drop the question identified by ``token`` and report why.

        Args:
            token: The value ``begin_pending`` returned for this request.
            message: What went wrong, shown in the footer.

        The question is removed rather than left with an empty answer, so a
        failed turn is never sent back to the model as context. A failure whose
        token does not match the waiting turn is ignored, so a late error cannot
        pop somebody else's question.
        """
        if not self._matches(token):
            logger.info(
                "Ignoring a failure for request %d; it is no longer the "
                "question on screen (%s)", token, message,
            )
            return
        dropped = self._turns.pop()
        logger.info("Ask failed, dropped: %.60s", dropped.question)
        self._render()
        self._set_footer(message)
        self._set_busy(False)
        if self._entry is not None:
            self._entry.grab_focus()

    def _matches(self, token: int) -> bool:
        """True when ``token`` identifies the turn currently waiting."""
        return bool(
            self._turns
            and self._turns[-1].pending
            and self._turns[-1].token == token
        )

    def hide(self) -> None:
        """Hide the window without destroying it."""
        if self._window is not None:
            self._window.hide()

    def destroy(self) -> None:
        """Destroy the window."""
        if self._window is not None:
            self._window.destroy()
            self._window = None

    # ── internals ────────────────────────────────────────────────────────

    def _ensure_built(self) -> None:
        """Construct the window on first use. Idempotent."""
        if self._window is None:
            self._build()

    def _reset(
        self, *, question: str, answer: str, source: str = "", token: int = 0
    ) -> None:
        """Begin a new conversation holding one turn."""
        self._started = datetime.now()
        # Second-resolution timestamps collide only if two conversations start
        # in the same second, which needs two answers in the same second; the
        # microseconds make that impossible rather than merely unlikely.
        self._conversation_id = f"chat_{self._started:%Y%m%d_%H%M%S_%f}"
        self._turns = [
            Turn(question=question, answer=answer, source=source, token=token)
        ]
        self._touched = time.monotonic()

    def _persist(self) -> None:
        """Hand a real conversation to the archive. One turn is not one."""
        if self._on_conversation is None or len(self._turns) < 2:
            return
        settled = [turn for turn in self._turns if not turn.pending]
        if len(settled) < 2:
            return
        try:
            self._on_conversation(
                self._conversation_id, settled, self._started
            )
        except Exception as exc:
            # Losing the archive copy must not cost the user the answer that is
            # already on screen and on the clipboard.
            logger.error(
                "Could not hand conversation %s to the archive: %s",
                self._conversation_id, exc, exc_info=True,
            )

    def _set_footer(self, text: str) -> None:
        if self._footer is not None:
            self._footer.set_text(text)

    def _set_busy(self, busy: bool) -> None:
        """Lock or unlock the follow-up input while a request is in flight."""
        if self._entry is not None:
            self._entry.set_sensitive(not busy)
            if not busy:
                self._entry.grab_focus()
        if self._send_button is not None:
            self._send_button.set_sensitive(not busy)
            self._send_button.set_label("Asking…" if busy else "Ask")

    def _present(self) -> None:
        if self._window is None:
            return
        self._window.show_all()
        self._window.present()

    def _render(self) -> None:
        """Rebuild the buffer from the turns and scroll to the newest.

        Everything is inserted as literal buffer text with named tags, so no
        answer can be read as markup however it is spelled.
        """
        if self._body is None:
            return
        buffer = self._body.get_buffer()
        buffer.set_text("")

        for index, turn in enumerate(self._turns):
            if index:
                buffer.insert(buffer.get_end_iter(), "\n")
            self._insert(buffer, f"{YOU}\n", "speaker-you")
            self._insert(buffer, f"{turn.question.strip()}\n\n", "question")
            self._insert(buffer, f"{THEM}\n", "speaker-them")
            if turn.pending:
                self._insert(buffer, f"{_PENDING_TEXT}\n", "pending")
            else:
                self._insert(buffer, f"{turn.answer.strip()}\n", "answer")

        # The height cannot be measured until the new text has been wrapped.
        # Scrolling is not done here at all — see _on_content_resized.
        GLib.idle_add(self._fit)

    @staticmethod
    def _insert(buffer: Gtk.TextBuffer, text: str, tag: str) -> None:
        buffer.insert_with_tags_by_name(buffer.get_end_iter(), text, tag)

    def _fit(self) -> bool:
        """Match the window height to the conversation, within the screen.

        The window is sized once when it is first shown, and a realized window
        does not re-read its default size — so without this an answer arriving
        after the "thinking" placeholder would be laid out inside the height the
        placeholder needed, and most of it would be unreachable.

        Returns:
            False, so this runs once per ``GLib.idle_add``.
        """
        if self._window is None:
            return False
        natural = self._window.get_preferred_height_for_width(_WINDOW_WIDTH)[1]
        self._window.resize(_WINDOW_WIDTH, min(natural, _work_area_height()))
        return False

    def _on_content_resized(self, adjustment: Gtk.Adjustment) -> None:
        """Keep the newest turn in view whenever the layout settles.

        Sizing a text view takes several passes: the buffer changes, then it is
        wrapped, then the window is resized, then the viewport is reallocated. A
        one-shot scroll fires in the middle of that and lands wherever the end
        happened to be at the time — which is how a finished answer ends up
        showing a screen of blank space below it.

        Following the adjustment instead means the bottom is the bottom whenever
        it stops moving. This fires only when the content or the viewport
        changes, never on plain scrolling, so a conversation the user has
        scrolled back through stays where they put it until the next turn.
        """
        adjustment.set_value(
            max(0.0, adjustment.get_upper() - adjustment.get_page_size())
        )

    # ── construction ─────────────────────────────────────────────────────

    def _build(self) -> None:
        window = Gtk.Window(title="Ask")
        window.set_name(theme.RESULT_WINDOW)
        # Height follows the conversation up to a cap: a two-sentence reply
        # should not open a window mostly full of empty panel, and a long chat
        # should scroll rather than grow past the screen.
        window.set_default_size(_WINDOW_WIDTH, -1)
        window.set_position(Gtk.WindowPosition.CENTER)
        window.connect("delete-event", self._on_delete)
        window.connect("key-press-event", self._on_key)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for setter in ("set_margin_top", "set_margin_bottom",
                       "set_margin_start", "set_margin_end"):
            getattr(outer, setter)(24)

        outer.pack_start(self._build_conversation(), True, True, 0)

        self._footer = theme.label("", "hint")
        outer.pack_start(self._footer, False, False, 0)

        if self._on_ask is not None:
            outer.pack_start(self._build_input(), False, False, 0)

        outer.pack_start(self._build_actions(), False, False, 0)
        window.add(outer)
        self._window = window

    def _build_conversation(self) -> Gtk.Widget:
        """The scrolling transcript of the exchange."""
        self._body = Gtk.TextView()
        self._body.set_editable(False)
        self._body.set_cursor_visible(False)
        self._body.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._body.set_left_margin(18)
        self._body.set_right_margin(18)
        self._body.set_top_margin(16)
        self._body.set_bottom_margin(16)
        # GTK3 CSS has no line-height, so the leading is set on the view. Without
        # it, 17px text at single spacing is a wall rather than something you can
        # read at a glance.
        self._body.set_pixels_above_lines(2)
        self._body.set_pixels_below_lines(4)
        self._body.set_pixels_inside_wrap(4)
        theme.style(self._body, "answer")
        self._create_tags(self._body.get_buffer())

        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        # Grow to fit the conversation, up to a point, then scroll. Without
        # propagate_natural_height the box is a fixed slab whatever it contains.
        scroller.set_propagate_natural_height(True)
        scroller.set_min_content_height(_MIN_ANSWER_HEIGHT)
        scroller.set_max_content_height(_MAX_ANSWER_HEIGHT)
        scroller.add(self._body)
        scroller.get_vadjustment().connect("changed", self._on_content_resized)
        theme.style(scroller, "card")
        return scroller

    @staticmethod
    def _create_tags(buffer: Gtk.TextBuffer) -> None:
        """Define the speaker and body styles used by ``_render``.

        Tags rather than CSS because the whole conversation shares one view, and
        a text tag is the only way to style a range inside a GTK text buffer.
        """
        buffer.create_tag(
            "speaker-you", weight=Pango.Weight.BOLD, scale=0.8,
            foreground=theme.hex_of(theme.TEXT_DIM), pixels_below_lines=2,
        )
        buffer.create_tag(
            "speaker-them", weight=Pango.Weight.BOLD, scale=0.8,
            foreground=theme.hex_of(theme.ACCENT), pixels_below_lines=2,
        )
        # Your own words recede a little so the answer is what the eye lands on.
        buffer.create_tag(
            "question", scale=0.92, foreground=theme.hex_of(theme.TEXT_DIM),
        )
        buffer.create_tag("answer", foreground=theme.hex_of(theme.TEXT))
        buffer.create_tag(
            "pending", style=Pango.Style.ITALIC,
            foreground=theme.hex_of(theme.TEXT_FAINT),
        )

    def _build_input(self) -> Gtk.Widget:
        """The follow-up box. Enter sends; the shortcut works too."""
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)

        entry = Gtk.Entry()
        entry.set_placeholder_text("Ask a follow-up — or press the shortcut again")
        entry.set_hexpand(True)
        entry.connect("activate", self._on_send)
        theme.style(entry, "ask")
        row.pack_start(entry, True, True, 0)
        self._entry = entry

        send = Gtk.Button(label="Ask")
        send.connect("clicked", self._on_send)
        theme.style(send, "primary")
        row.pack_start(send, False, False, 0)
        self._send_button = send
        return row

    def _build_actions(self) -> Gtk.Widget:
        """Copy the chat, copy the last answer, close. Close stays rightmost."""
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        actions.set_halign(Gtk.Align.END)

        copy_chat = Gtk.Button(label="Copy chat")
        copy_chat.set_tooltip_text(
            f"The whole conversation as text — {YOU}: … {THEM}: …"
        )
        copy_chat.connect("clicked", self._on_copy_chat)
        actions.pack_start(copy_chat, False, False, 0)

        copy_answer = Gtk.Button(label="Copy answer")
        copy_answer.connect("clicked", self._on_copy_answer)
        actions.pack_start(copy_answer, False, False, 0)

        close_button = Gtk.Button(label="Close")
        close_button.connect("clicked", lambda _b: self.hide())
        actions.pack_start(close_button, False, False, 0)
        return actions

    # ── callbacks ────────────────────────────────────────────────────────

    def _on_send(self, _widget) -> None:
        """Send whatever is typed as the next turn."""
        if self._on_ask is None or self._entry is None:
            return
        question = self._entry.get_text().strip()
        if not question:
            return
        if self._turns and self._turns[-1].pending:
            logger.debug("Ignoring a follow-up while one is already pending")
            return

        history = [turn for turn in self._turns if not turn.pending]
        self._entry.set_text("")
        token = self.begin_pending(question, follow_up=True)
        try:
            self._on_ask(question, history, token)
        except Exception as exc:
            logger.error("Could not start the follow-up: %s", exc, exc_info=True)
            self.fail_pending(token, f"Could not send that: {exc}")

    def _on_copy_answer(self, button: Gtk.Button) -> None:
        """Copy the most recent completed answer."""
        settled = [turn for turn in self._turns if not turn.pending]
        if not settled:
            return
        self._copy_to_clipboard(button, settled[-1].answer, "Copy answer")

    def _on_copy_chat(self, button: Gtk.Button) -> None:
        """Copy the whole conversation as speaker-labelled text."""
        self._copy_to_clipboard(button, self.conversation_text(), "Copy chat")

    def _copy_to_clipboard(
        self, button: Gtk.Button, text: str, restore: str
    ) -> None:
        """Copy ``text`` and confirm on the button that asked for it."""
        if not text.strip():
            return
        try:
            ok = self._on_copy(text)
        except Exception as exc:
            logger.error("Copy from the answer window failed: %s", exc)
            ok = False
        button.set_label("Copied" if ok else "Copy failed")
        GLib.timeout_add(1600, self._restore_label, button, restore)

    @staticmethod
    def _restore_label(button: Gtk.Button, label: str) -> bool:
        button.set_label(label)
        return False

    def _on_delete(self, _window, _event) -> bool:
        """Hide instead of destroying, so the next answer reuses the window."""
        self.hide()
        return True

    def _on_key(self, _window, event) -> bool:
        if event.keyval != Gdk.KEY_Escape:
            return False
        # Escape clears a half-typed follow-up before it closes the window, so
        # one keypress too many does not throw away what you were writing.
        if self._entry is not None and self._entry.get_text():
            self._entry.set_text("")
            return True
        self.hide()
        return True


class HistoryWindow:
    """A readable view of the transcript archive."""

    def __init__(self, on_copy: Callable[[str], bool]) -> None:
        self._on_copy = on_copy
        self._window: Gtk.Window | None = None
        self._list: Gtk.ListBox | None = None
        self._empty: Gtk.Label | None = None

    def show(self, settings: Settings, limit: int = 50) -> None:
        """Display the most recent archive entries, newest first."""
        if self._window is None:
            self._build()

        entries = archive.recent(settings, limit=limit)
        self._populate(entries)

        if self._window is not None:
            self._window.show_all()
            self._window.present()

    def destroy(self) -> None:
        if self._window is not None:
            self._window.destroy()
            self._window = None

    def _build(self) -> None:
        window = Gtk.Window(title="History")
        window.set_name(theme.RESULT_WINDOW)
        window.set_default_size(640, 540)
        window.set_position(Gtk.WindowPosition.CENTER)
        window.connect("delete-event", lambda *_: (window.hide(), True)[1])
        window.connect("key-press-event", self._on_key)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for setter in ("set_margin_top", "set_margin_bottom",
                       "set_margin_start", "set_margin_end"):
            getattr(outer, setter)(20)

        outer.pack_start(theme.label("Recent transcripts", "title"), False, False, 0)
        outer.pack_start(
            theme.label(
                "Everything transcribed, newest first. Click an entry to copy it.",
                "subtitle",
            ),
            False, False, 0,
        )

        self._list = Gtk.ListBox()
        self._list.set_selection_mode(Gtk.SelectionMode.NONE)
        theme.style(self._list, "card")

        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        scroller.add(self._list)
        outer.pack_start(scroller, True, True, 0)

        self._empty = theme.label(
            "Nothing archived yet — transcripts appear here once you dictate.",
            "hint",
        )
        outer.pack_start(self._empty, False, False, 0)

        window.add(outer)
        self._window = window

    def _populate(self, entries: list[dict]) -> None:
        """Rebuild the list from archive entries."""
        if self._list is None:
            return
        for child in self._list.get_children():
            self._list.remove(child)

        if self._empty is not None:
            self._empty.set_visible(not entries)

        for entry in entries:
            self._list.add(self._row(entry))
        self._list.show_all()

    def _row(self, entry: dict) -> Gtk.ListBoxRow:
        """One archive entry as a clickable row."""
        text = str(entry.get("text", "")).strip()
        preview = " ".join(text.split())
        if len(preview) > 150:
            preview = preview[:150].rstrip() + "…"

        row = Gtk.ListBoxRow()
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        for setter in ("set_margin_top", "set_margin_bottom",
                       "set_margin_start", "set_margin_end"):
            getattr(box, setter)(10)

        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        header.pack_start(
            theme.label(_when(entry.get("timestamp")), "value"), False, False, 0
        )
        kind = str(entry.get("kind", "transcript"))
        if kind != "transcript":
            header.pack_start(theme.label(kind, "hint"), False, False, 0)
        header.pack_end(
            theme.label(f"{entry.get('word_count', 0)} words", "hint"),
            False, False, 0,
        )
        box.pack_start(header, False, False, 0)

        # Literal text: an archived transcript must never be read as markup.
        body = theme.label(preview or "(empty)")
        body.set_line_wrap(True)
        box.pack_start(body, False, False, 0)

        button = Gtk.Button()
        button.add(box)
        button.set_relief(Gtk.ReliefStyle.NONE)
        button.connect("clicked", self._on_row_clicked, text)
        row.add(button)
        return row

    def _on_row_clicked(self, button: Gtk.Button, text: str) -> None:
        if not text:
            return
        try:
            self._on_copy(text)
        except Exception as exc:
            logger.error("Copy from history failed: %s", exc)

    def _on_key(self, window, event) -> bool:
        if event.keyval == Gdk.KEY_Escape:
            window.hide()
            return True
        return False


def _work_area_height() -> int:
    """Tallest a window may be on this screen, leaving the panels room.

    Falls back to a conservative constant when the display cannot be queried,
    so an unknown screen still cannot produce a window taller than itself.
    """
    display = Gdk.Display.get_default()
    if display is None:
        return _MAX_ANSWER_HEIGHT
    monitor = display.get_primary_monitor() or display.get_monitor(0)
    if monitor is None:
        return _MAX_ANSWER_HEIGHT
    return max(_MIN_ANSWER_HEIGHT, monitor.get_workarea().height - _SCREEN_MARGIN)


def _when(raw: object) -> str:
    """Format an archive timestamp, falling back to the raw value."""
    if not isinstance(raw, str):
        return "unknown"
    try:
        return datetime.fromisoformat(raw).strftime("%d %b %H:%M")
    except ValueError:
        return raw
