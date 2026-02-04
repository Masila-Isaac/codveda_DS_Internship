import time
import requests
from bs4 import BeautifulSoup
import pandas as pd

BASE_URL = "http://books.toscrape.com/catalogue/page-{}.html"


def scrape_single_page(page_num):
    """
    Scrapes all book information from a single page of the website.

    Args:
        page_num (int): The page number to scrape (1-indexed).

    Returns:
        list: A list of dictionaries, each containing data for one book.
    """
    # Construct the URL for the specific page
    url = BASE_URL.format(page_num)
    print(f"📄 Scraping: {url}")

    # Send a GET request to the page
    response = requests.get(url)

    # Check if the request was successful
    if response.status_code != 200:
        print(f"❌ Failed to retrieve page {page_num}")
        return []  # Return an empty list if the page fails

    # Parse the HTML content of the page
    soup = BeautifulSoup(response.text, 'html.parser')

    # Find all book containers on the page
    books = soup.find_all('article', class_='product_pod')

    page_data = []  # store books

    for book in books:
        # tittle
        title_tag = book.h3.a
        title = title_tag['title']
        # price
        price_tag = book.find('p', class_='price_color')
        price = price_tag.text  # Get the text like '£51.77'

        # 3. Extract the rating
        rating_tag = book.find('p', class_='star-rating')
        rating_class = rating_tag['class']
        rating = rating_class[1]

        # 4. Extract availability
        availability_tag = book.find('p', class_='instock availability')
        availability = availability_tag.text.strip()  # 'In stock' or similar

        # Store the book's data as a dictionary
        book_info = {
            'Title': title,
            'Price': price,
            'Rating': rating,
            'Availability': availability
        }

        page_data.append(book_info)

    print(f"   ✅ Found {len(page_data)} books on page {page_num}")
    return page_data


def main():
    """
    Main function to orchestrate the scraping process.
    Now scrapes ALL pages.
    """
    all_books_data = []
    total_pages = 50  # We know from the website there are 50 pages

    print("🚀 Starting to scrape Books to Scrape website...")
    print(f"📚 This will scrape all {total_pages} pages. Please wait.\n")

    for page_num in range(1, total_pages + 1):
        # Scrape the current page
        books_from_page = scrape_single_page(page_num)
        all_books_data.extend(books_from_page)

        # not overloading the server
        time.sleep(1)

    #  DataFrame
    df = pd.DataFrame(all_books_data)

    # Use a more descriptive filename
    csv_filename = 'books_Scrapped.csv'
    df.to_csv(csv_filename, index=False, encoding='utf-8')

    # Final report
    print(f"\n{'='*50}")
    print("🎉 SCRAPING COMPLETE!")
    print(f"{'='*50}")
    print(f"📊 Total books scraped: {len(df)}")
    print(f"💾 Data saved to: {csv_filename}")
    print(f"\n📋 Data Sample:")
    print(df.head())


#  the main() function runs when we execute the script
if __name__ == "__main__":
    main()
