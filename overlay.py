"""Okna nad grą, które nie biorą fokusu ani klików (jak overlay.py w malarzu)."""
import ctypes
import tkinter as tk
from ctypes import wintypes

TRANSPARENT = "#010203"
GWL_EXSTYLE = -20
# LAYERED | TRANSPARENT (clicks pass through) | NOACTIVATE | TOOLWINDOW (not in Alt+Tab)
OVERLAY_STYLE = 0x00080000 | 0x20 | 0x08000000 | 0x80


class Overlay:
    def __init__(self, root):
        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.configure(bg=TRANSPARENT)
        self.window.attributes("-transparentcolor", TRANSPARENT)
        self.window.attributes("-topmost", True)
        self.canvas = tk.Canvas(self.window, bg=TRANSPARENT, highlightthickness=0, takefocus=0)
        self.canvas.pack(fill="both", expand=True)
        self.visible = False

    def show(self, x, y, width, height, clickable=False):
        """clickable: what is drawn takes the mouse (still never the focus); empty spots pass through."""
        self.canvas.configure(width=width, height=height)
        self.window.geometry(f"{width}x{height}{x:+d}{y:+d}")
        self.window.update_idletasks()
        user32 = ctypes.WinDLL("user32")  # own instance: its argtypes touch nobody else
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        hwnd = user32.GetAncestor(self.window.winfo_id(), 2) or self.window.winfo_id()
        user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]

        def click_through():
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= OVERLAY_STYLE
            if clickable:
                style &= ~0x20  # WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)

        click_through()  # before the first visible frame, so it never takes the focus
        if not self.visible:
            self.window.deiconify()
            self.window.update_idletasks()
            self.visible = True
        click_through()
        user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE

    def hide(self):
        if self.visible:
            self.window.withdraw()
            self.visible = False
