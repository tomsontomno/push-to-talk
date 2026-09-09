"""
One visual language for every window the app puts on screen.

The design rule is narrow on purpose: **the interface is monochrome, and colour
means state.** Chrome is a range of greys; red only ever means recording, amber
only ever means working, green only ever means finished. Nothing is tinted for
decoration, so when colour does appear it carries information. A single
desaturated teal marks the interactive element that currently has focus.

Type is the platform's own — Ubuntu and Cantarell, with the system sans as a
fallback — because a voice tool that lives in the tray should look like part of
the desktop rather than like a web page that wandered in. Spacing follows a
4-pixel grid; borders are one pixel; there are no gradients and no shadows the
compositor did not already draw.

The stylesheet is installed once for the process and every selector is scoped
to a window name, so the settings window cannot restyle the overlay and neither
can leak into a GTK dialog the app did not build.

Design contract:
- {P} GTK has been initialised and a display is available.
- {Q} ``install()`` has registered the stylesheet exactly once. Colour tokens
  are exported as RGB triples for the Cairo-drawn overlay, so the two never
  drift apart.
"""

from __future__ import annotations

import logging

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")

from gi.repository import Gdk, GLib, Gtk

logger = logging.getLogger(__name__)

# ── tokens ───────────────────────────────────────────────────────────────
# Kept as RGB triples so overlay drawing (Cairo) and the stylesheet share one
# source of truth.

BACKGROUND = (0.086, 0.086, 0.102)      # #16161a
SURFACE = (0.118, 0.118, 0.141)         # #1e1e24
SURFACE_RAISED = (0.149, 0.149, 0.180)  # #26262e
BORDER = (0.180, 0.180, 0.220)          # #2e2e38

TEXT = (0.910, 0.910, 0.933)            # #e8e8ee
TEXT_DIM = (0.604, 0.604, 0.659)        # #9a9aa8
TEXT_FAINT = (0.392, 0.392, 0.435)      # #64646f — decorative only
# Explanatory text needs to be readable, not decorative: #64646f on the app
# background is 3.1:1, under the 4.5:1 minimum for small text. This clears it.
TEXT_HINT = (0.541, 0.541, 0.588)       # #8a8a96

RECORDING = (0.890, 0.365, 0.365)       # #e35d5d
WORKING = (0.851, 0.643, 0.255)         # #d9a441
SUCCESS = (0.341, 0.722, 0.486)         # #57b87c
ACCENT = (0.369, 0.620, 0.678)          # #5e9ead

WHITE = (1.0, 1.0, 1.0)


def hex_of(colour: tuple[float, float, float]) -> str:
    """Render an RGB triple as a CSS hex string."""
    return "#{:02x}{:02x}{:02x}".format(
        *(max(0, min(255, round(channel * 255))) for channel in colour)
    )


# GTK3 passes a CSS font-family list to Pango as a single family name rather
# than trying each in turn, so a stack like "Ubuntu, Cantarell, sans-serif"
# resolves to nothing and falls back to monospace. Only ever name ONE family.
#
# Body text therefore sets no family at all and inherits the desktop font
# (org.gnome.desktop.interface font-name), which is what makes the windows look
# like part of the system rather than like a web page.
MONO_FAMILY = "Ubuntu Mono"

# Window names the selectors below are scoped to.
SETTINGS_WINDOW = "ptt-settings"
OVERLAY_WINDOW = "ptt-overlay"
RESULT_WINDOW = "ptt-result"

_installed = False


def _sel(*suffixes: str) -> str:
    """Build a selector list scoped to every app window.

    CSS commas bind *looser* than the descendant combinator, so writing
    ``"window#a, window#b .value"`` does not mean "``.value`` inside either
    window" — it means "``window#a``" **or** "``.value`` inside ``window#b``".
    The first branch then matches the whole window and its properties cascade
    onto every widget inside it, which is how a rule meant for one monospace
    label ends up setting the font for the entire interface.

    So each scope is paired with each suffix explicitly, and no caller ever
    writes a raw comma-joined prefix.

    Args:
        *suffixes: Selector tails, e.g. ``"label"`` or ``".value"``. Pass no
            arguments to target the windows themselves.

    Returns:
        A comma-separated selector list, fully qualified.
    """
    scopes = (SETTINGS_WINDOW, RESULT_WINDOW)
    if not suffixes:
        return ", ".join(f"window#{scope}" for scope in scopes)
    return ", ".join(
        f"window#{scope} {suffix}" for suffix in suffixes for scope in scopes
    )


def _stylesheet() -> str:
    """Build the scoped stylesheet from the tokens above."""
    return f"""
    {_sel()} {{
        background-color: {hex_of(BACKGROUND)};
        color: {hex_of(TEXT)};
    }}
    /* Plain containers must be told to match the window rather than keeping
       GTK's own theme colour. */
    {_sel("box", "notebook", "notebook stack", "scrolledwindow", "viewport")} {{
        background-color: {hex_of(BACKGROUND)};
    }}
    {_sel("label")} {{
        color: {hex_of(TEXT)};
        font-size: 14px;
    }}
    {_sel(".title")} {{
        font-size: 20px;
        font-weight: 700;
    }}
    {_sel(".subtitle")} {{
        color: {hex_of(TEXT_DIM)};
        font-size: 13px;
    }}
    {_sel(".section")} {{
        color: {hex_of(TEXT_DIM)};
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.2px;
    }}
    {_sel(".hint")} {{
        color: {hex_of(TEXT_HINT)};
        font-size: 13px;
    }}
    {_sel(".value")} {{
        font-family: {MONO_FAMILY};
        font-size: 13px;
        color: {hex_of(TEXT_DIM)};
    }}
    /* The answer is the one thing here meant to be *read*, at a glance, from
       normal seating distance — so it is the largest text in the app. */
    {_sel(".answer")} {{
        font-size: 17px;
        /* The generic entry/textview rule adds 6px/8px padding, which a text
           view leaves unpainted — an 8px black stripe down the inside edge on
           X11, where nothing has drawn. The view sets its own margins in
           pixels, so this padding was double spacing anyway. */
        padding: 0;
    }}
    {_sel(".question")} {{
        font-size: 15px;
        color: {hex_of(TEXT_DIM)};
    }}
    {_sel(".card")} {{
        background-color: {hex_of(SURFACE)};
        border: 1px solid {hex_of(BORDER)};
        border-radius: 8px;
    }}
    {_sel(".divider")} {{
        background-color: {hex_of(BORDER)};
        min-height: 1px;
    }}

    {_sel("button")} {{
        background-image: none;
        background-color: {hex_of(SURFACE_RAISED)};
        color: {hex_of(TEXT)};
        border: 1px solid {hex_of(BORDER)};
        border-radius: 6px;
        padding: 8px 16px;
        font-size: 13px;
        text-shadow: none;
    }}
    {_sel("button:hover")} {{
        background-color: {hex_of(BORDER)};
    }}
    {_sel("button:active")} {{
        background-color: {hex_of(ACCENT)};
        color: {hex_of(BACKGROUND)};
    }}
    {_sel("button:disabled")} {{
        color: {hex_of(TEXT_FAINT)};
        background-color: {hex_of(SURFACE)};
    }}
    {_sel("button.danger:hover")} {{
        border-color: {hex_of(RECORDING)};
        color: {hex_of(RECORDING)};
    }}
    /* The main action of a window: outlined until pointed at, filled once it
       is, so it reads as primary without shouting over everything else. */
    {_sel("button.primary")} {{
        border-color: {hex_of(ACCENT)};
        color: {hex_of(ACCENT)};
    }}
    {_sel("button.primary:hover")} {{
        background-color: {hex_of(ACCENT)};
        color: {hex_of(BACKGROUND)};
    }}

    {_sel("entry", "spinbutton", "textview")} {{
        background-color: {hex_of(SURFACE)};
        background-image: none;
        color: {hex_of(TEXT)};
        border: 1px solid {hex_of(BORDER)};
        border-radius: 6px;
        padding: 6px 8px;
        font-size: 13px;
    }}
    {_sel("entry:focus", "spinbutton:focus", "textview:focus")} {{
        border-color: {hex_of(ACCENT)};
    }}
    {_sel("entry.ask")} {{
        font-size: 15px;
        padding: 10px 12px;
    }}
    {_sel("textview text")} {{
        background-color: {hex_of(SURFACE)};
        color: {hex_of(TEXT)};
    }}

    {_sel("combobox button")} {{
        padding: 5px 10px;
    }}
    {_sel("scale trough")} {{
        background-color: {hex_of(SURFACE_RAISED)};
        border: none;
        min-height: 4px;
        border-radius: 2px;
    }}
    {_sel("scale highlight")} {{
        background-color: {hex_of(ACCENT)};
        border-radius: 2px;
    }}
    {_sel("scale slider")} {{
        background-color: {hex_of(TEXT)};
        border: none;
        border-radius: 50%;
        min-width: 14px;
        min-height: 14px;
        margin: -6px;
    }}
    {_sel("switch")} {{
        background-color: {hex_of(SURFACE_RAISED)};
        border: 1px solid {hex_of(BORDER)};
    }}
    {_sel("switch:checked")} {{
        background-color: {hex_of(ACCENT)};
        border-color: {hex_of(ACCENT)};
    }}
    {_sel("notebook header")} {{
        background-color: transparent;
        border-bottom: 1px solid {hex_of(BORDER)};
    }}
    {_sel("notebook tab")} {{
        background-color: transparent;
        border: none;
        padding: 9px 16px;
        color: {hex_of(TEXT_DIM)};
        font-size: 13px;
    }}
    {_sel("notebook tab:hover")} {{
        color: {hex_of(TEXT)};
    }}
    {_sel("notebook tab:checked")} {{
        color: {hex_of(TEXT)};
        box-shadow: inset 0 -2px {hex_of(ACCENT)};
    }}
    {_sel("scrollbar")} {{
        background-color: transparent;
        border: none;
    }}
    {_sel("scrollbar slider")} {{
        background-color: {hex_of(BORDER)};
        border-radius: 6px;
        min-width: 7px;
        min-height: 32px;
    }}
    {_sel("scrollbar slider:hover")} {{
        background-color: {hex_of(TEXT_FAINT)};
    }}

    /* The overlay paints its own background in Cairo; only the label is styled
       here, so nothing can make its window opaque by accident. */
    window#{OVERLAY_WINDOW} label {{
        color: {hex_of(WHITE)};
        font-size: 17px;
        font-weight: 700;
        letter-spacing: 0.4px;
        padding: 11px 20px;
    }}
    """


def install() -> bool:
    """Register the stylesheet for this process. Idempotent.

    Returns:
        True when the stylesheet is active. False when there is no display to
        style, in which case every window still works with GTK's defaults —
        losing the theme must never cost the user their dictation.
    """
    global _installed
    if _installed:
        return True

    screen = Gdk.Screen.get_default()
    if screen is None:
        logger.warning("No display available; using the default GTK theme")
        return False

    provider = Gtk.CssProvider()
    try:
        provider.load_from_data(_stylesheet().encode("utf-8"))
    except GLib.Error as exc:
        # A malformed rule must not cost the user their dictation, so fall back
        # to GTK's defaults and say exactly which rule GTK rejected.
        logger.error("Stylesheet rejected by GTK (%s); using defaults", exc)
        return False

    Gtk.StyleContext.add_provider_for_screen(
        screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )
    _installed = True
    logger.debug("Stylesheet installed")
    return True


def style(widget: Gtk.Widget, *classes: str) -> Gtk.Widget:
    """Add CSS classes to a widget and return it, for use inline.

    Args:
        widget: Any GTK widget.
        *classes: Class names used by the stylesheet, e.g. ``"section"``.

    Returns:
        The same widget, so it can be styled where it is created.
    """
    context = widget.get_style_context()
    for name in classes:
        context.add_class(name)
    return widget


# Explanatory text wraps at this many characters. A label that does not wrap
# reports its full single-line length as its *minimum* width, and a window can
# never be narrower than its widest minimum — so one long unwrapped sentence
# silently stretches the whole settings window. Wrapping is therefore the
# default for prose, not an opt-in.
_PROSE_WRAP_CHARS = 62


def label(text: str, *classes: str, markup: bool = False,
          align_start: bool = True, wrap: bool | None = None,
          wrap_chars: int = _PROSE_WRAP_CHARS) -> Gtk.Label:
    """Create a styled label.

    Args:
        text: Text or Pango markup.
        *classes: CSS classes to apply.
        markup: Interpret ``text`` as Pango markup. Callers passing user or
            model text must escape it first.
        align_start: Left-align rather than centre.
        wrap: Force wrapping on or off. When None, prose classes
            (``hint``/``subtitle``) wrap and short labels do not.
        wrap_chars: Width to wrap at, in characters.
    """
    widget = Gtk.Label()
    if markup:
        widget.set_markup(text)
    else:
        widget.set_text(text)
    if align_start:
        widget.set_halign(Gtk.Align.START)
        widget.set_xalign(0.0)

    should_wrap = wrap
    if should_wrap is None:
        should_wrap = bool({"hint", "subtitle"} & set(classes))
    if should_wrap:
        widget.set_line_wrap(True)
        widget.set_max_width_chars(wrap_chars)

    return style(widget, *classes)


def divider() -> Gtk.Widget:
    """A one-pixel horizontal rule."""
    line = Gtk.Box()
    line.set_size_request(-1, 1)
    return style(line, "divider")
