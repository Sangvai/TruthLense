import http.client
import ipaddress
import json
import re
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Timer
from time import monotonic
from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit

from .domain import Claim, Passage
from .verification import normalize, valid_date

MAX_BYTES = 768 * 1024
MAX_URLS = 8
MAX_PASSAGES = 24
PAGE_TIMEOUT = 8
DNS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="truthlens-dns")
SSL_CONTEXT = ssl.create_default_context()
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
TOPIC_WORDS = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
WIKIPEDIA_HOST = "en.wikipedia.org"
SEARCH_STOP_WORDS = set(
    "a an and are at by did for from had has have in is it of on or s that the to was were will with"
    " january february march april may june july august september october november december".split()
)
SPORTS_EVENT = re.compile(
    r"\b(?:19|20)\d{2}\s+(?:ICC\s+)?(?:Men[’']s\s+|Women[’']s\s+)?"
    r"(?:T20\s+World\s+Cup|Cricket\s+World\s+Cup|(?:IPL|Indian Premier League))\s+final\b",
    re.IGNORECASE,
)
TERMS = {
    "title": "position job title vacancy careers",
    "deadline": "deadline last date applications close apply by",
    "process": "hiring recruitment selection interview rounds assessment",
    "interview_location": "interview office venue city virtual remote",
    "fee": "fee payment charges deposit free pay",
}


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    published: str | None


def checked_url(url: str) -> tuple[str, str, int]:
    if not url or len(url) > 2048 or any(
        ord(character) < 33 or character == "\\" for character in url
    ):
        raise ValueError("Invalid URL.")
    parts = urlsplit(url)
    if parts.scheme not in {"https", "http"} or not parts.hostname:
        raise ValueError("Only public HTTP(S) pages are supported.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Credentials in URLs are unsupported.")
    default_port = 443 if parts.scheme == "https" else 80
    if parts.port not in {None, default_port}:
        raise ValueError("Only standard HTTP(S) ports are supported.")
    hostname = parts.hostname.encode("idna").decode("ascii").rstrip(".").lower()
    if "%" in hostname:
        raise ValueError("Invalid hostname.")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        if "." not in hostname or not re.fullmatch(r"[a-z0-9.-]+", hostname):
            raise ValueError("A public hostname is required.")
    host = f"[{hostname}]" if ":" in hostname else hostname
    path = quote(parts.path or "/", safe="/:@!$&'()*+,;=-._~%")
    query = quote(parts.query, safe="/?:@!$&'()*+,;=-._~%")
    clean = urlunsplit((parts.scheme, host, path, query, ""))
    return clean, hostname, default_port


def public_address(host: str, port: int, timeout: float) -> str:
    pending = DNS.submit(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    try:
        results = pending.result(timeout=timeout)
    finally:
        pending.cancel()
    addresses = list(dict.fromkeys(result[4][0] for result in results))
    for text in addresses:
        address = ipaddress.ip_address(text)
        mapped = getattr(address, "ipv4_mapped", None)
        checked = mapped or address
        if (
            not checked.is_global or checked.is_multicast or checked.is_reserved
            or getattr(address, "scope_id", None) is not None
            or getattr(address, "sixtofour", None) is not None
            or getattr(address, "teredo", None) is not None
            or (address.version == 6 and address in ipaddress.ip_network("64:ff9b::/96"))
        ):
            raise ValueError("The URL resolves to a non-public address.")
    if not addresses:
        raise ValueError("The URL has no public address.")
    return addresses[0]


def fetch_page(url: str) -> Page:
    deadline = monotonic() + PAGE_TIMEOUT
    for _ in range(4):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("The page timed out.")
        clean, host, port = checked_url(url)
        address = public_address(host, port, remaining)
        parts = urlsplit(clean)
        connection_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        options = {"context": SSL_CONTEXT} if parts.scheme == "https" else {}
        connection = connection_type(host, port, timeout=max(0.01, deadline - monotonic()), **options)

        # Connect to the validated address while retaining the hostname for
        # HTTP Host, TLS SNI and certificate validation.
        connection._create_connection = lambda _target, timeout, source: (
            socket.create_connection((address, port), timeout, source)
        )
        watchdog = None
        try:
            connection.connect()

            def stop_read(sock: socket.socket) -> None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            watchdog = Timer(max(0, deadline - monotonic()), stop_read, [connection.sock])
            watchdog.daemon = True
            watchdog.start()
            target = urlunsplit(("", "", parts.path, parts.query, ""))
            connection.request("GET", target, headers={
                "User-Agent": "TruthLens/1.0",
                "Accept": "text/html, text/plain, application/xhtml+xml",
                "Accept-Encoding": "identity",
                "Connection": "close",
            })
            with connection.getresponse() as response:
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.getheader("Location")
                    if not location:
                        raise ValueError("Redirect has no destination.")
                    url = urljoin(clean, location)
                    continue
                if response.status != 200:
                    raise ValueError(f"Source returned HTTP {response.status}.")
                media = response.headers.get_content_type()
                if media not in {"text/html", "application/xhtml+xml", "text/plain"}:
                    raise ValueError("Source did not return an HTML or text page.")
                encoding = response.getheader("Content-Encoding", "identity")
                if encoding.lower() != "identity":
                    raise ValueError("Source returned an unsupported content encoding.")
                length = response.getheader("Content-Length")
                if length is not None and not 0 <= int(length) <= MAX_BYTES:
                    raise ValueError("Source exceeded the size limit.")
                body = response.read(MAX_BYTES + 1)
                if monotonic() >= deadline:
                    raise TimeoutError("The page timed out.")
                if len(body) > MAX_BYTES:
                    raise ValueError("Source exceeded the size limit.")
                charset = response.headers.get_content_charset() or "utf-8"
                return parse_page(clean, body, media, charset)
        finally:
            if watchdog:
                watchdog.cancel()
            connection.close()
    raise ValueError("Source exceeded the redirect limit.")


def parse_page(url: str, body: bytes, media: str, charset: str) -> Page:
    host = urlsplit(url).hostname or url
    if media == "text/plain":
        return Page(url, host, body.decode(charset, errors="replace").strip(), None)

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(body, "html.parser", from_encoding=charset)
    published = None
    for selector in (
        'meta[property="article:published_time"]', 'meta[itemprop="datePublished"]',
        'meta[name="datePublished"]', 'time[itemprop="datePublished"]',
    ):
        tag = soup.select_one(selector)
        if tag:
            published = valid_date((tag.get("content") or tag.get("datetime") or "")[:10])
        if published:
            break
    title = soup.title.get_text(" ", strip=True)[:200] if soup.title else host
    for tag in soup.select("script, style, template, noscript, nav, footer, aside, [hidden]"):
        tag.decompose()
    content = soup.select_one("main") or soup.body or soup
    return Page(url, title or host, content.get_text("\n", strip=True), published)


def passage_windows(text: str) -> list[str]:
    # Keep adjacent sentences together and preserve contiguous source text.
    windows = []
    start = 0
    while start < len(text):
        end = min(start + 1200, len(text))
        if end < len(text):
            break_at = max(text.rfind("\n", start + 850, end), text.rfind(". ", start + 850, end))
            if break_at > start:
                end = break_at + 1
        windows.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - 240
    return [window for window in windows if window]


def rank_windows(page: Page, claims: list[Claim]) -> list[str]:
    keywords: set[str] = set()
    important: set[str] = set()
    for claim in claims:
        important.update(normalize(f"{claim.scope.company} {claim.scope.role}").split())
        keywords.update(WORDS.findall(normalize(TERMS.get(claim.kind, claim.statement))))
    candidates = passage_windows(page.text)
    def score(passage: str) -> int:
        words = set(WORDS.findall(normalize(passage)))
        return 3 * len(words & important) + len(words & keywords)
    return sorted(candidates, key=score, reverse=True)[:3]


def wikipedia_topic(statement: str) -> str:
    # Omit URLs, email addresses and disputed dates so the search can find
    # an article about the event even when the input has the wrong date.
    clean = re.sub(r"https?://\S+|\S+@\S+|(?<!\w)\+?[\d(). -]{7,}\d", " ", statement)
    event = SPORTS_EVENT.search(clean)
    if event:
        return re.sub(r"\bICC\s+", "", event.group(), flags=re.IGNORECASE).replace("’", "'")
    words = [
        word for word in TOPIC_WORDS.findall(clean[:500])
        if word.casefold() not in SEARCH_STOP_WORDS and any(char.isalpha() for char in word)
    ]
    for word in words:
        if re.search(r"[^\W\d_]-\d+$", word):
            return word[:120]
    return " ".join(words[:7])[:120]


def search_wikipedia(topic: str) -> list[Page]:
    params = urlencode({
        "action": "query", "generator": "search", "gsrsearch": topic,
        "gsrnamespace": 0, "gsrlimit": 2, "prop": "extracts",
        "exintro": 1, "explaintext": 1, "exlimit": 2,
        "format": "json", "formatversion": 2,
    })
    connection = http.client.HTTPSConnection(WIKIPEDIA_HOST, timeout=5, context=SSL_CONTEXT)
    try:
        connection.request("GET", f"/w/api.php?{params}", headers={
            "User-Agent": "TruthLens/1.0 (interactive public-claim verification demo)",
            "Accept": "application/json",
        })
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError("Wikipedia search is unavailable.")
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("Wikipedia response exceeded the size limit.")
        data = json.loads(body)
        if "error" in data:
            raise ValueError("Wikipedia did not complete the search.")
        rows = data.get("query", {}).get("pages", [])
        return [
            Page(f"https://{WIKIPEDIA_HOST}/?curid={row['pageid']}", row["title"],
                 row["extract"].strip(), None)
            for row in sorted(rows, key=lambda row: row.get("index", 0))[:2]
            if isinstance(row.get("pageid"), int) and isinstance(row.get("title"), str)
            and isinstance(row.get("extract"), str) and row["extract"].strip()
        ]
    finally:
        connection.close()


def collect_live(urls: list[str], claims: list[Claim]) -> tuple[list[Passage], list[str]]:
    if not claims:
        return [], []
    candidates = list(dict.fromkeys(urls))
    messages: list[str] = []
    if len(candidates) > MAX_URLS:
        messages.append(f"The first {MAX_URLS} unique source URLs were checked.")

    def try_fetch(url: str) -> tuple[Page | None, str]:
        try:
            return fetch_page(url), ""
        except (OSError, ValueError, LookupError, http.client.HTTPException) as exc:
            detail = str(exc) if type(exc) is ValueError else type(exc).__name__
            try:
                host = urlsplit(url).hostname or "submitted URL"
            except ValueError:
                host = "submitted URL"
            return None, f"Could not retrieve {host[:100]} ({detail[:150]})."

    pages = []
    if candidates:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for page, message in pool.map(try_fetch, candidates[:MAX_URLS]):
                if page:
                    pages.append(page)
                else:
                    messages.append(message)
    else:
        topics = list(dict.fromkeys(
            wikipedia_topic(claim.statement) for claim in claims if claim.kind == "other"
        ))
        topics = [topic for topic in topics if topic][:3]
        if not topics:
            return [], ["Add a public source URL to check these claims against evidence."]
        for topic in topics:
            try:
                pages.extend(search_wikipedia(topic))
            except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException):
                messages.append("Wikipedia lookup was unavailable. You can add a public source URL and retry.")
                break
        if not pages and not messages:
            messages.append("Wikipedia did not return a source. Add a public source URL for a more targeted check.")

    passages = []
    visited = set()
    for page in pages:
        if page.url in visited:
            continue
        visited.add(page.url)
        windows = rank_windows(page, claims)
        if not windows:
            messages.append(f"No readable text was retrieved from {urlsplit(page.url).hostname}.")
        publisher = (urlsplit(page.url).hostname or "").removeprefix("www.")
        for window in windows:
            if len(passages) >= MAX_PASSAGES:
                break
            passages.append(Passage(
                f"P{len(passages) + 1}", page.title, page.url, window, page.published, publisher,
                authority="secondary" if publisher == WIKIPEDIA_HOST else "unclear",
            ))
    if not passages:
        messages.append("No readable source passages were available for this investigation.")
    return passages, messages
