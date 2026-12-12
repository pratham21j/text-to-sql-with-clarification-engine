"""Presentation-only screen for the planned custom database feature."""

from tkinter import messagebox

import customtkinter as ctk


class CustomDatabaseView(ctk.CTkFrame):
    """Show the upcoming custom database experience without accessing files."""

    def __init__(self, master: ctk.CTk) -> None:
        super().__init__(master, corner_radius=14)
        self.grid_columnconfigure(0, weight=1)

        title_row = ctk.CTkFrame(self, fg_color="transparent")
        title_row.grid(row=0, column=0, sticky="ew", padx=28, pady=(28, 4))
        title_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            title_row,
            text="Connect Your Own Database",
            font=ctk.CTkFont(size=23, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            title_row,
            text="COMING SOON",
            text_color=("#1D4ED8", "#BFDBFE"),
            fg_color=("#DBEAFE", "#1E3A5F"),
            corner_radius=10,
            font=ctk.CTkFont(size=10, weight="bold"),
            padx=12,
            pady=6,
        ).grid(row=0, column=1, sticky="e", padx=(12, 0))

        ctk.CTkLabel(
            self,
            text="Bring your own database and interact with your data using natural language.",
            text_color=("#64748B", "#A7B3C5"),
            font=ctk.CTkFont(size=13),
            anchor="w",
            wraplength=780,
            justify="left",
        ).grid(row=1, column=0, sticky="ew", padx=28, pady=(0, 22))

        upload_card = ctk.CTkFrame(
            self,
            corner_radius=14,
            border_width=1,
            border_color=("#BFDBFE", "#315A83"),
            fg_color=("#F8FAFC", "#17283B"),
        )
        upload_card.grid(row=2, column=0, sticky="nsew", padx=28, pady=(0, 18))
        upload_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            upload_card,
            text="🗄",
            font=ctk.CTkFont(family="Segoe UI Emoji", size=38),
        ).grid(row=0, column=0, pady=(24, 4))
        ctk.CTkLabel(
            upload_card,
            text="SQLite database support is on the way",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).grid(row=1, column=0, pady=(0, 5))
        ctk.CTkLabel(
            upload_card,
            text="Supported formats",
            text_color=("#64748B", "#A7B3C5"),
            font=ctk.CTkFont(size=11),
        ).grid(row=2, column=0, pady=(0, 8))

        formats = ctk.CTkFrame(upload_card, fg_color="transparent")
        formats.grid(row=3, column=0, pady=(0, 18))
        for column, extension in enumerate((".db", ".sqlite", ".sqlite3")):
            ctk.CTkLabel(
                formats,
                text=f"SQLite ({extension})",
                text_color=("#334155", "#D7E1EF"),
                fg_color=("#E2E8F0", "#263449"),
                corner_radius=8,
                font=ctk.CTkFont(size=11, weight="bold"),
                padx=12,
                pady=7,
            ).grid(row=0, column=column, padx=5)

        actions = ctk.CTkFrame(upload_card, fg_color="transparent")
        actions.grid(row=4, column=0, pady=(0, 24))
        ctk.CTkButton(
            actions,
            text="Browse Database",
            command=self._browse_database,
            width=160,
            height=38,
        ).grid(row=0, column=0, padx=6)
        ctk.CTkButton(
            actions,
            text="Connect Database",
            command=self._connect_database,
            width=160,
            height=38,
            fg_color=("#475569", "#334155"),
            hover_color=("#334155", "#475569"),
        ).grid(row=0, column=1, padx=6)

        info_card = ctk.CTkFrame(
            self,
            corner_radius=12,
            fg_color=("#EFF6FF", "#17283B"),
        )
        info_card.grid(row=3, column=0, sticky="ew", padx=28, pady=(0, 28))
        ctk.CTkLabel(
            info_card,
            text="Planned for a future release",
            text_color=("#1D4ED8", "#93C5FD"),
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 3))
        ctk.CTkLabel(
            info_card,
            text=(
                "Automatic schema detection and dynamic SQL generation are "
                "planned features. This preview does not select, open, or "
                "connect to a database."
            ),
            text_color=("#475569", "#B8C5D6"),
            font=ctk.CTkFont(size=11),
            anchor="w",
            justify="left",
            wraplength=820,
        ).grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

    @staticmethod
    def _browse_database() -> None:
        messagebox.showinfo(
            "Coming soon",
            "Custom database integration is coming soon.",
        )

    @staticmethod
    def _connect_database() -> None:
        messagebox.showinfo(
            "Under development",
            "This feature is currently under development.",
        )
