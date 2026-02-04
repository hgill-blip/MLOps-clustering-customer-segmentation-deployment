#view.py

class BookView:

    def display_books(self, books:list[dict]) -> None:
        """Displays the list of books"""
        if not books:
            print("No books available.")
            return
        for book in books:
            print(f"Title: {book['title']}, Authose: {book['author']}")

    
    def display_message(self, message:Str) -> None:
        """Displays message"""
        print(message)