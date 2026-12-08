"""Окно чата Igpt-Neuro на Tkinter."""

import os
import sys
import threading
import tkinter as tk
from tkinter import font as tkfont

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import chat as chat_mod

BG = "#0f1219"
PANEL = "#1a1f2c"
ACCENT = "#6d5cff"
TEXT = "#e9ecf5"
MUTED = "#8b93aa"

ICONS = ("icon.png", "icon.ico", "igpt.png", "igpt.ico")


class Window:
    def __init__(self, root):
        self.root = root
        root.title("Igpt-Neuro")
        root.geometry("620x720")
        root.minsize(440, 520)
        root.configure(bg=BG)
        self._icon()
        self._build()
        self.busy = False

    def _icon(self):
        for name in ICONS:
            path = os.path.join(BASE, name)
            if not os.path.exists(path):
                continue
            try:
                if name.endswith(".png"):
                    self._img = tk.PhotoImage(file=path)
                    self.root.iconphoto(True, self._img)
                else:
                    self.root.iconbitmap(path)
                return
            except tk.TclError:
                continue

    def _build(self):
        head = tk.Frame(self.root, bg=PANEL, height=68)
        head.pack(fill="x")
        head.pack_propagate(False)
        tk.Label(head, text="Igpt-Neuro", bg=PANEL, fg=TEXT,
                 font=tkfont.Font(family="Segoe UI", size=18, weight="bold")).pack(side="left", padx=18)
        tk.Label(head, text="нейросеть · обучена с нуля · офлайн", bg=PANEL, fg=MUTED,
                 font=tkfont.Font(family="Segoe UI", size=9)).pack(side="left", pady=(5, 0))

        self.log = tk.Text(self.root, bg=BG, fg=TEXT, bd=0, wrap="word",
                           font=tkfont.Font(family="Segoe UI", size=11),
                           padx=16, pady=14, state="disabled", cursor="arrow")
        self.log.pack(fill="both", expand=True)
        self.log.tag_configure("user", foreground="#ffffff", justify="right",
                               lmargin1=80, lmargin2=80, spacing1=8)
        self.log.tag_configure("bot", foreground=TEXT, lmargin1=8, lmargin2=8,
                               rmargin=80, spacing1=8)
        self.log.tag_configure("who", foreground=MUTED,
                               font=tkfont.Font(family="Segoe UI", size=8, weight="bold"))

        bottom = tk.Frame(self.root, bg=PANEL)
        bottom.pack(fill="x")
        self.entry = tk.Text(bottom, bg="#232a3b", fg=TEXT, bd=0, height=2, wrap="word",
                             font=tkfont.Font(family="Segoe UI", size=11), padx=10, pady=8,
                             insertbackground=TEXT)
        self.entry.pack(side="left", fill="x", expand=True, padx=(12, 8), pady=12)
        self.entry.bind("<Return>", self._enter)
        self.entry.focus_set()
        self.btn = tk.Button(bottom, text="Отправить", command=self.send, bg=ACCENT, fg="white",
                             bd=0, padx=16, pady=8, activebackground="#5849d6",
                             font=tkfont.Font(family="Segoe UI", size=10, weight="bold"),
                             cursor="hand2")
        self.btn.pack(side="right", padx=(0, 12), pady=12)

        self._add("Igpt-Neuro",
                  "Привет! Я настоящая нейросеть, обученная с нуля на этом компьютере. "
                  "Спроси «кто ты», «что ты умеешь» или просто поговори.", "bot")

    def _add(self, who, text, tag):
        self.log.configure(state="normal")
        self.log.insert("end", who + "\n", "who")
        self.log.insert("end", text + "\n", tag)
        self.log.configure(state="disabled")
        self.log.see("end")

    def _enter(self, event):
        if event.state & 0x0001:
            return None
        self.send()
        return "break"

    def send(self):
        if self.busy:
            return
        text = self.entry.get("1.0", "end").strip()
        if not text:
            return
        self.entry.delete("1.0", "end")
        self._add("Ты", text, "user")
        self.busy = True
        self.btn.configure(state="disabled", text="думаю…")
        threading.Thread(target=self._work, args=(text,), daemon=True).start()

    def _work(self, text):
        try:
            answer = chat_mod.reply(text)
        except Exception as exc:
            answer = "Ошибка: %s" % exc
        self.root.after(0, self._done, answer)

    def _done(self, answer):
        self._add("Igpt-Neuro", answer, "bot")
        self.busy = False
        self.btn.configure(state="normal", text="Отправить")


def main():
    root = tk.Tk()
    Window(root)
    root.mainloop()


if __name__ == "__main__":
    main()