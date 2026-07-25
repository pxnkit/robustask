"""Built-in and optional benchmark adapters."""

from robustask.tasks.booksafe import generate_booksafe_tasks
from robustask.tasks.toylogic import generate_toylogic_tasks

__all__ = ["generate_booksafe_tasks", "generate_toylogic_tasks"]
