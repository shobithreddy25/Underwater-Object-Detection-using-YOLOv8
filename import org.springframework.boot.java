import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.web.bind.annotation.*;
import org.springframework.stereotype.*;

import java.util.*;

@SpringBootApplication
public class BookstoreApp {

    public static void main(String[] args) {
        SpringApplication.run(BookstoreApp.class, args);
    }

    // Model
    static class Book {
        public Long id;
        public String title;
        public String author;
        public double price;
    }

    // Repository (In-memory)
    @Component
    class BookRepository {
        private final List<Book> books = new ArrayList<>();

        public List<Book> findAll() {
            return books;
        }

        public void save(Book book) {
            books.add(book);
        }
    }

    // Service
    @Service
    class BookService {
        private final BookRepository repo;

        public BookService(BookRepository repo) {
            this.repo = repo;
        }

        public List<Book> getBooks() {
            return repo.findAll();
        }

        public void addBook(Book book) {
            repo.save(book);
        }
    }

    // Controller
    @RestController
    @RequestMapping("/books")
    class BookController {
        private final BookService service;

        public BookController(BookService service) {
            this.service = service;
        }

        @GetMapping
        public List<Book> getAllBooks() {
            return service.getBooks();
        }

        @PostMapping
        public String addBook(@RequestBody Book book) {
            service.addBook(book);
            return "Book added!";
        }
    }
}