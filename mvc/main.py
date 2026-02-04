#main.py

from controller import BookController

def main():
    controller = BookController()

    while True:
        print("\Menu:")
        print("1. Add book")
        print("2. View books")
        print("3. Delete book")
        print("4. Exit")

        choice = input("ENter your choice:")

        if choice == '1':
            title = input("Enter book title: ")
            author = input("Enter author's name: ")
            controller.add_book(title, author)
        elif choice == '2':
            controller.show_books()
        elif choice == '3':
            title = input("Enter book title to delete: ")
            controller.remove_book(title)
        elif choice == '4':
            break
        else:
            print("Invalid choice.")
        

if __name__ == "__main__":
    main()

