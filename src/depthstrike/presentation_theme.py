"""Shared colors and review controls for local presentation surfaces."""

INK = "#181419"
PANEL = "#241D25"
PLOT = "#1C171F"
EDGE = "#5A4853"
IVORY = "#F7EFE5"
GOLD = "#DDB984"
MUTED = "#C1B1BA"
WINE = "#452B38"
DIM_GOLD = "#AD8C72"
FLIGHT_LINE = "#75515F"
CONTROL = "#342831"
WRIST = "#9BCFEE"
TARGET = "#F0B47E"
HIT = "#9FDBBD"
DANGER = "#F5A49D"
UI_FONT = "Microsoft YaHei UI"
DISPLAY_FONT = "Georgia"


def bgr(color):
    """Convert a palette entry to the channel order used by OpenCV."""
    return tuple(bytes.fromhex(color[1:])[::-1])


def style_review(window):
    """Install the named styles used by the Tk proof and replay tools."""
    from tkinter import ttk

    window.configure(background=INK)
    style = ttk.Style(window)
    style.theme_use("clam")
    style.configure("Review.Page.TFrame", background=INK)
    style.configure("Review.TFrame", background=PANEL)
    style.configure("Review.Title.TLabel", background=INK, foreground=IVORY, font=(UI_FONT, 21, "bold"))
    style.configure("Review.Note.TLabel", background=INK, foreground=MUTED, font=(UI_FONT, 10))
    style.configure("Review.TLabel", background=PANEL, foreground=IVORY, font=(UI_FONT, 10))
    style.configure("Review.Muted.TLabel", background=PANEL, foreground=MUTED, font=(UI_FONT, 10))

    control = CONTROL
    hover = WINE
    style.configure("Review.TButton", background=control, foreground=IVORY, relief="flat",
                    bordercolor=EDGE, lightcolor=EDGE, darkcolor=EDGE, focuscolor=GOLD,
                    padding=(12, 7), font=(UI_FONT, 10))
    style.map("Review.TButton", background=[("disabled", PANEL), ("pressed", PANEL), ("active", hover)],
              foreground=[("disabled", MUTED)], bordercolor=[("focus", GOLD), ("active", MUTED)])
    style.configure("Review.Primary.TButton", background=GOLD, foreground=INK, focuscolor=INK,
                    bordercolor=GOLD, lightcolor=GOLD, darkcolor=GOLD, font=(UI_FONT, 10, "bold"))
    style.map("Review.Primary.TButton", background=[("disabled", PANEL), ("pressed", "#C9A16F"), ("active", "#F0D0A0")],
              foreground=[("disabled", MUTED)], bordercolor=[("focus", IVORY)])
    style.configure("Review.Horizontal.TScale", background=GOLD, troughcolor=PLOT,
                    bordercolor=EDGE, lightcolor=GOLD, darkcolor=GOLD, sliderlength=20)
    style.map("Review.Horizontal.TScale", background=[("disabled", EDGE), ("active", IVORY)],
              bordercolor=[("focus", GOLD)])
    style.configure("Review.TNotebook", background=INK, bordercolor=EDGE, lightcolor=EDGE, darkcolor=EDGE,
                    tabmargins=(0, 0, 0, 0))
    style.configure("Review.TNotebook.Tab", background=INK, foreground=MUTED, padding=(18, 8),
                    bordercolor=EDGE, lightcolor=EDGE, darkcolor=EDGE, focuscolor=GOLD, font=(UI_FONT, 10, "bold"))
    style.map("Review.TNotebook.Tab", background=[("selected", PANEL), ("active", hover)],
              foreground=[("selected", GOLD), ("active", IVORY)], bordercolor=[("focus", GOLD)])
    style.configure("Review.TCombobox", font=(UI_FONT, 10), foreground=IVORY, fieldbackground=control,
                    background=control, arrowcolor=GOLD, padding=(6, 4), bordercolor=EDGE,
                    lightcolor=EDGE, darkcolor=EDGE, selectbackground=control, selectforeground=IVORY)
    style.map("Review.TCombobox", fieldbackground=[("readonly", control)],
              foreground=[("readonly", IVORY)], bordercolor=[("focus", GOLD), ("active", MUTED)])
