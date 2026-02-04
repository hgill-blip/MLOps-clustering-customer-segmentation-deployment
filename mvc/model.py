# model.py

class BookModel:
    """
    BookModel class stores books
    """

    def __init__(self):
        #list of books
        self.books = []

    def add_book(self, title:str, author:str) -> None:
        """Adds a book"""
        self.book.append({"title": title, "author": author})
 
    def get_books(self) -> list[dict]:
        """Returns the list of books"""
        return self.books
    
    def delete_book(self, title:str) -> bool:
        """Deletes a book"""
        for book in self.books:
            if book["title"] == title:
                self.book.remove(book)
                return True
        return True