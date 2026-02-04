#controller.py

from model import BookModel
from view import BookView

class BookController:

    def __init__(self):
        self.model = BookModel()
        self.view = BookView()

    def add_book(self, title:str, author:str):
        self.model.add_book(title, author)
        self.view.display_message(f"Book {title} by {author}")

    def show_books(self):
        books = self.model.get_books()
        self.view.display_books(books)

    def remove_book(self, title:self):
        if self.model.delete_book(title):
            self.view.display_message(f"Book {title} removed")
        else:
            self.view.display_message(f'Book {title} not found')